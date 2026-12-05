"""Versioned, request-local GPT-2 residual grids under model-v1 admission."""

import asyncio
from contextlib import ExitStack, contextmanager
import hashlib
import json
import time

import torch

from djinn.core.patch_grid_contract import MAX_RESPONSE_BYTES, SCHEMA, cut_name, donor_name, validate_grid
from djinn.backend.runtime.host_memory import get_host_memory_budget, HostMemoryRejected
from .gpu_reservation import device_allocation_preflight, get_gpu_reservation_controller, GpuReservationRejected
from .gpu_serialization import gpu_execution_guard
from .persistent_state_store import (
    get_persistent_state_store,
    ActivationHandleCapacityError,
    StateNotFound,
    StateOwnershipViolation,
    StateVersionConflict,
)


# The unit of GPU scheduling is one independent intervention. A test-only
# whole-request control changes this constant without changing the wire API.
_BRANCHES_PER_TURN = 1
# The matched two-pass experimental control changes only this switch.
_FUSE_MATCHING_INPUTS = True
# A ready frame traverses several asyncio callbacks (read, admission and reply).
# Bound the opportunities granted to those tasks between scientific interventions.
_READY_IO_TURNS = 8


async def _service_ready_io():
    for _ in range(_READY_IO_TURNS):
        await asyncio.sleep(0)


def validate_call(request):
    spec = request["_patch_grid"]
    validate_grid(spec)
    if (
        request.get("_execution_phase") != "generic"
        or any(
            request.get(k) is not None
            for k in (
                "_continuation",
                "_stage",
                "_stage_options",
                "_session_prompt",
                "_model_step",
                "_capture_attempt",
                "_generation_params",
                "_generation_projection",
                "_logits_reduction",
                "breakpoint_layer_index",
            )
        )
        or any(request.get(k) for k in ("use_generate", "_kv_probe", "_session_finalize", "_generation_response"))
    ):
        raise ValueError("patch grid requires a plain generic session request")
    inputs = request.get("inputs", {})
    keys = {"input_ids", "source_ids"} if spec["op"] == "prepare" else {"input_ids"}
    if set(inputs) != keys or any(
        not torch.is_tensor(ids)
        or ids.device.type != "cpu"
        or ids.dtype != torch.long
        or ids.ndim != 2
        or ids.shape[0] != 1
        or not 1 <= ids.shape[1] <= 1024
        for ids in inputs.values()
    ):
        raise ValueError("expected one unpadded int64 CPU input_ids sequence of at most 1024 positions")
    directives = request.get("_activation_directives")
    if spec["op"] == "capture":
        if not isinstance(directives, dict) or set(directives) != {"capture"}:
            raise ValueError("capture acknowledgement requires stored captures")
        captures = directives["capture"]
        if (
            not isinstance(captures, list)
            or not 1 <= len(captures) <= 64
            or any(
                not isinstance(item, dict) or "expected_version" not in item or item.get("return") for item in captures
            )
        ):
            raise ValueError("capture acknowledgement requires conditional, handle-only captures")
    elif directives is not None:
        raise ValueError("evaluation accepts only the grid donor references")


@contextmanager
def _completed(device, owners):
    try:
        yield
    finally:
        if device.type == "cuda":
            try:
                torch.cuda.current_stream(device).synchronize()
            except BaseException as exc:
                from .completion_safe_launch import mark_gpu_completion_unknown

                mark_gpu_completion_unknown(exc, owners=owners)


def _numerics(device):
    cuda = torch.backends.cuda
    if torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled(device.type):
        raise ValueError("grid requires full FP32 matmul without autocast")
    return dict(
        torch=str(torch.__version__),
        dtype="float32",
        matmul_precision="highest",
        deterministic=torch.are_deterministic_algorithms_enabled(),
        flash=cuda.flash_sdp_enabled(),
        memory_efficient=cuda.mem_efficient_sdp_enabled(),
        math=cuda.math_sdp_enabled(),
        cudnn=cuda.cudnn_sdp_enabled(),
        device=str(device),
    )


def _release_host_lease(lease):
    from .completion_safe_launch import quarantine_if_completion_unknown

    if not quarantine_if_completion_unknown(lease):
        lease.release()


def _layout(model, ids, branches, output):
    import transformers
    from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel, GPT2SdpaAttention
    from torch.nn.modules import module as nn_module

    if (
        transformers.__version__ != "4.44.2"
        or type(model) is not GPT2LMHeadModel
        or model.config._attn_implementation != "sdpa"
        or model.config.add_cross_attention
        or getattr(model, "_djinn_ring_streaming", None) is not None
        or model.model_parallel
        or any(type(block.attn) is not GPT2SdpaAttention for block in model.transformer.h)
    ):
        raise ValueError("grid requires a resident Transformers 4.44.2 GPT-2 SDPA model")
    device = next(model.parameters()).device
    if (
        any(p.device != device or p.dtype != torch.float32 for p in model.parameters())
        or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        or nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
    ):
        raise ValueError("grid requires uniform FP32 evaluation without additional forward hooks")
    targets = {t for _, _, t in branches}
    if (
        max(targets) >= len(model.transformer.h)
        or ids.shape[1] > model.config.n_positions
        or ids.min().item() < 0
        or ids.max().item() >= model.config.vocab_size
    ):
        raise ValueError("input token, sequence or target layer outside the registered model")
    row_bytes = model.config.vocab_size * 4
    result_bytes = {"display": len(branches) * 8, "rows": len(branches) * row_bytes, "full": ids.shape[1] * row_bytes}[
        output
    ]
    if result_bytes > MAX_RESPONSE_BYTES:
        raise ValueError("grid exceeds the response byte limit")
    return device, targets, result_bytes


@torch.inference_mode()
def _capture_recipient(model, ids, targets, *, cut_buffers=None):
    cuts, context = {} if cut_buffers is None else cut_buffers, {}
    with ExitStack() as hooks:
        for i, block in enumerate(model.transformer.h):
            if i > min(targets):

                def save_context(module, args, kwargs, index=i):
                    context[index] = (args[1:], dict(kwargs))

                hooks.callback(block.register_forward_pre_hook(save_context, with_kwargs=True).remove)
            if i in targets:

                def save_cut(module, args, result, index=i):
                    if cut_buffers is None:
                        cuts[index] = result[0].clone()
                    else:
                        cuts[index].copy_(result[0])

                hooks.callback(block.register_forward_hook(save_cut).remove)
        model.transformer(input_ids=ids, use_cache=False)
    return cuts, context


def _origin(fingerprint, placement, numerics, ids, key, layers, output_attentions):
    fields = [SCHEMA, fingerprint, placement, numerics, key, layers, bool(output_attentions)]
    signature = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode())
    signature.update(ids.contiguous().numpy().tobytes())
    return signature.hexdigest()


def _plain_context(model, first_layer):
    kwargs = {"use_cache": False, "output_attentions": bool(model.config.output_attentions)}
    return dict.fromkeys(range(first_layer + 1, len(model.transformer.h)), ((), kwargs))


@torch.inference_mode()
def _joint_captures(model, device, source, target, spec):
    layers, position = spec["targets"], spec["position"] % source.shape[1]
    packed = torch.empty((len(layers), target.shape[1], model.config.n_embd), device=device, dtype=torch.float32)
    buffers = {layer: packed[i : i + 1] for i, layer in enumerate(layers)}
    donors = {}
    fused = _FUSE_MATCHING_INPUTS and torch.equal(source, target)
    with ExitStack() as hooks:
        for layer in spec["sources"]:

            def save_donor(module, args, result, index=layer):
                donors[index] = result[0][:, position : position + 1].clone()

            hooks.callback(model.transformer.h[layer].register_forward_hook(save_donor).remove)
        if fused:
            _, context = _capture_recipient(model, target.to(device), layers, cut_buffers=buffers)
        else:
            model.transformer(input_ids=source.to(device), use_cache=False)
    if not fused:
        _, context = _capture_recipient(model, target.to(device), layers, cut_buffers=buffers)
    # Only reconstruct default scalar block arguments on a later call. Refuse
    # any actual mask, past, or other dependency that would need retained storage.
    plain = _plain_context(model, min(layers))
    for layer, (args, kwargs) in context.items():
        if args or {k: v for k, v in kwargs.items() if v is not None} != plain[layer][1]:
            raise ValueError("unqualified block arguments in prepared recipient")
    return donors, packed, 1 if fused else 2


async def _prepare(request):
    from .model_cache_v23 import get_model_cache_v23

    spec, hold, fingerprint = request["_patch_grid"], request["_v1_hold"], request["fingerprint"]
    source, target = (request["inputs"][k] for k in ("source_ids", "input_ids"))
    owner, key = hold.lease.session_id, spec["key"]
    cache, store = get_model_cache_v23(), get_persistent_state_store()
    started = time.monotonic_ns()
    async with gpu_execution_guard(phase="patch_grid", deadline=hold.deadline_monotonic):
        hold.check()
        model = cache.get_model(fingerprint)
        with cache.placement_lease(fingerprint, expected_model=model) as lease, store.request_scope(hold):
            device, _, _ = _layout(model, target, [(None, 0, t) for t in spec["targets"]], "display")
            if (
                max(spec["sources"]) >= len(model.transformer.h)
                or source.shape[1] > model.config.n_positions
                or source.min().item() < 0
                or source.max().item() >= model.config.vocab_size
                or not -source.shape[1] <= spec["position"] < source.shape[1]
            ):
                raise ValueError("source token, length, layer or donor position outside the registered model")
            placement, numerics = lease.identity, _numerics(device)
            origin = _origin(
                fingerprint, placement, numerics, target, key, spec["targets"], model.config.output_attentions
            )
            cut_id = cut_name(key)
            names = [donor_name(key, layer) for layer in spec["sources"]] + [cut_id]
            store.check_activation_versions(owner, [(name, -1) for name in names])
            row_bytes = 4 * model.config.n_embd
            cut_bytes = row_bytes * target.shape[1] * len(spec["targets"])
            state_bytes = cut_bytes + row_bytes * len(spec["sources"])
            workspace = get_gpu_reservation_controller().workspace_estimate(
                "unknown", max(source.shape[1], target.shape[1]), 0
            )
            # Stage one bank while the store makes its independently owned copy.
            with device_allocation_preflight(
                device, workspace + state_bytes, phase="grid_joint_prepare", persistent_bytes=state_bytes
            ):
                clean_start = time.monotonic_ns()
                with _completed(device, (model, source, target)):
                    donors, cuts, passes = _joint_captures(model, device, source, target, spec)
                clean_ms = (time.monotonic_ns() - clean_start) / 1e6
                captures = [(donor_name(key, layer), None, donors[layer], True) for layer in spec["sources"]]
                captures.append((cut_id, None, cuts, True))
                hold.check()
                store.create_capture_bank(owner, captures, origins={cut_id: origin})
    report = dict(
        schema=SCHEMA,
        output="prepared",
        key=key,
        origin=origin,
        version=0,
        placement=placement,
        numerics=numerics,
        hidden_size=model.config.n_embd,
        clean_forwards=passes,
        clean_block_calls=passes * len(model.transformer.h),
        cut_bytes=cut_bytes,
        donor_bytes=state_bytes - cut_bytes,
        clean_ms=clean_ms,
        prepare_ms=(time.monotonic_ns() - started) / 1e6,
    )
    return dict(status="success", result=None, metrics={"patch_grid": report})


async def _discard(request):
    spec, hold = request["_patch_grid"], request["_v1_hold"]
    store = get_persistent_state_store()
    async with gpu_execution_guard(phase="patch_grid", deadline=hold.deadline_monotonic):
        with store.request_scope(hold):
            store.release(
                state_id=cut_name(spec["key"]), session_id=hold.lease.session_id, expected_origin=spec["origin"]
            )
    return dict(status="success", result=None, metrics={"patch_grid": dict(schema=SCHEMA, output="discarded")})


async def _keep(request):
    """Validate the exact prepared state without releasing or copying it."""
    spec, hold = request["_patch_grid"], request["_v1_hold"]
    store = get_persistent_state_store()
    name = cut_name(spec["key"])
    async with gpu_execution_guard(phase="patch_grid", deadline=hold.deadline_monotonic):
        hold.check()
        with store.request_scope(hold), store.borrow_many_for_execution(
            session_id=hold.lease.session_id, expected_versions={name: 0},
            expected_origins={name: spec["origin"]}, preserve_placement=True,
        ):
            hold.check()
    return dict(status="success", result=None, metrics={"patch_grid": dict(schema=SCHEMA, output="kept")})


@torch.inference_mode()
def _normalized_branch(model, cuts, context, donor, layer):
    hidden = cuts[layer].clone()
    hidden[:, -1:, :].copy_(donor)
    for i in range(layer + 1, len(model.transformer.h)):
        args, kwargs = context[i]
        hidden = model.transformer.h[i](hidden, *args, **kwargs)[0]
    return model.transformer.ln_f(hidden)


@torch.inference_mode()
def _branch(model, cuts, context, donor, layer, output):
    logits = model.lm_head(_normalized_branch(model, cuts, context, donor, layer))
    if output == "full":
        return logits.cpu()
    row = logits[0, -1].cpu()
    if output == "rows":
        return row
    value, index = row.softmax(dim=-1).max(dim=-1)
    return index.item(), value.item()


# These head input geometries reproduced every FP32 vocabulary row against the
# ungrouped forward in two independent probes. Unqualified geometry stays exact
# through the ordinary full-shape projection.
_GROUPED_DISPLAY_TOKENS = {768: {14, 15}, 1024: {28, 46}}


def _grouped_display_supported(model, device, tokens, numerics):
    return (
        device.type == "cuda"
        and torch.cuda.get_device_name(device) == "NVIDIA A40"
        and numerics["torch"] == "2.8.0+cu128"
        and not numerics["deterministic"]
        and all(numerics[name] for name in ("flash", "memory_efficient", "math", "cudnn"))
        and tokens in _GROUPED_DISPLAY_TOKENS.get(model.config.n_embd, ())
        and type(model.lm_head) is torch.nn.Linear
        and model.lm_head.bias is None
        and model.lm_head.weight.shape == (50257, model.config.n_embd)
        and model.lm_head.weight.is_contiguous()
    )


class _GroupedDisplay:
    def __init__(self, head, buffer, width):
        self.head = head
        self.buffer = buffer
        self.width = width
        self.calls = 0

    @torch.inference_mode()
    def write(self, normalized, index, result):
        count = index % self.width + 1
        self.buffer[0, count - 1].copy_(normalized[0, -1])
        if count < self.width and index + 1 < len(result["token_ids"]):
            return
        self.buffer[:, count:].zero_()
        rows = self.head(self.buffer)[0, :count].cpu()
        for at, row in enumerate(rows.unbind(), start=index + 1 - count):
            score, token = row.softmax(dim=-1).max(dim=-1)
            result["token_ids"][at], result["probabilities"][at] = token.item(), score.item()
        self.calls += 1


def _try_grouped_display(model, device, tokens, branches, workspace, budget, owner, temporary):
    width = min(4, tokens, branches)
    # The ordinary display already reserved one row and one softmax result.
    extra_host = (width - 1) * 4 * model.config.vocab_size
    buffer_bytes = 4 * tokens * model.config.n_embd
    try:
        with device_allocation_preflight(device, workspace, phase="grid_display_buffer", persistent_bytes=buffer_bytes):
            lease = budget.reserve(owner, "grid_grouped_readout", extra_host)
            try:
                buffer = torch.empty((1, tokens, model.config.n_embd), device=device, dtype=torch.float32)
            except BaseException:
                _release_host_lease(lease)
                raise
    except (HostMemoryRejected, GpuReservationRejected, torch.cuda.OutOfMemoryError):
        return None
    temporary.callback(_release_host_lease, lease)
    return _GroupedDisplay(model.lm_head, buffer, width)


async def _evaluate(request, *, grouped_display=False, responsive_display=False):
    with ExitStack() as temporary:
        try:
            return await _evaluate_charged(
                request, temporary, grouped_display=grouped_display, responsive_display=responsive_display
            )
        except BaseException:
            lease = request.pop("_compact_host_output", None)
            if lease is not None:
                _release_host_lease(lease)
            raise


async def _evaluate_charged(request, temporary, *, grouped_display=False, responsive_display=False):
    from .model_cache_v23 import get_model_cache_v23

    spec, hold = request["_patch_grid"], request["_v1_hold"]
    ids, fingerprint = request["inputs"]["input_ids"], request["fingerprint"]
    branches, output = spec["branches"], spec["output"]
    cache, store = get_model_cache_v23(), get_persistent_state_store()
    owner = hold.lease.session_id
    guard = dict(phase="patch_grid", deadline=hold.deadline_monotonic)
    start = time.monotonic_ns()
    async with gpu_execution_guard(**guard):
        hold.check()
        model = cache.get_model(fingerprint)
        with cache.placement_lease(fingerprint, expected=spec.get("placement"), expected_model=model) as lease:
            placement = lease.identity
            device, targets, result_bytes = _layout(model, ids, branches, output)
            numerics = _numerics(device)
            if spec.get("numerics", numerics) != numerics:
                raise ValueError("grid numerical execution settings changed")
            budget = get_host_memory_budget()
            if output != "full":
                # CPU row plus softmax scratch. Only one branch is materialized at once.
                workspace_bytes = 4 * model.config.vocab_size * (2 if output == "display" else 1) + 64
                scratch = budget.reserve(owner, "grid_readout_scratch", workspace_bytes)
                temporary.callback(_release_host_lease, scratch)
            host_output = budget.reserve(owner, "grid_result", result_bytes)
            # The existing V1 detachment/retention path adopts these committed CPU
            # storages and releases this producer's lease after that handoff.
            request["_compact_host_output"] = host_output
            versions = {name: version for name, version, _ in branches}
            context_bytes = 4 * model.config.n_embd * (len(targets) * ids.shape[1] + len(versions))
            prepared = spec.get("prepared")
            donor_names = tuple(versions)
            binding = {}
            if prepared is not None:
                cut_id = cut_name(prepared["key"])
                versions[cut_id] = 0
                binding["expected_origins"] = {
                    cut_id: _origin(
                        fingerprint,
                        placement,
                        numerics,
                        ids,
                        prepared["key"],
                        prepared["targets"],
                        model.config.output_attentions,
                    )
                }
            workspace = get_gpu_reservation_controller().workspace_estimate("unknown", ids.shape[1], 0)
            with device_allocation_preflight(device, workspace, phase="grid_prepare", persistent_bytes=context_bytes):
                with (
                    store.request_scope(hold),
                    store.borrow_many_for_execution(
                        session_id=owner, expected_versions=versions, preserve_placement=True, **binding
                    ) as borrowed,
                ):
                    with _completed(device, (model, ids, borrowed, host_output)), torch.inference_mode():
                        if any(
                            borrowed[k].shape != (1, 1, model.config.n_embd) or borrowed[k].dtype != torch.float32
                            for k in donor_names
                        ):
                            raise ValueError("grid donor must be one FP32 residual row of the target width")
                        # Independent snapshots allow a concurrent recapture between branches.
                        donors = {k: borrowed[k].to(device=device, copy=True) for k in donor_names}
                        if prepared is None:
                            cuts, context = _capture_recipient(model, ids.to(device), targets)
                        else:
                            bank, layers = borrowed[cut_id], prepared["targets"]
                            if bank.dtype != torch.float32 or bank.shape != (
                                len(layers),
                                ids.shape[1],
                                model.config.n_embd,
                            ):
                                raise ValueError("prepared recipient cut shape or dtype changed")
                            cuts = {
                                t: bank[i : i + 1].to(device=device, copy=True)
                                for i, t in enumerate(layers)
                                if t in targets
                            }
                            del bank
                            context = _plain_context(model, min(targets))
            grouped = None
            if (
                grouped_display
                and output == "display"
                and len(branches) > 1
                and _grouped_display_supported(model, device, ids.shape[1], numerics)
            ):
                grouped = _try_grouped_display(
                    model, device, ids.shape[1], len(branches), workspace, budget, owner, temporary
                )
    del borrowed
    if output == "rows":
        result = torch.empty((len(branches), model.config.vocab_size), dtype=torch.float32, device="cpu")
    elif output == "display":
        result = {
            "token_ids": torch.empty(len(branches), dtype=torch.int32, device="cpu"),
            "probabilities": torch.empty(len(branches), dtype=torch.float32, device="cpu"),
        }
    else:
        result = None
    block_calls = 0 if prepared is not None else len(model.transformer.h)
    branch_start = time.monotonic_ns()
    service_windows = 0
    for offset in range(0, len(branches), _BRANCHES_PER_TURN):
        async with gpu_execution_guard(**guard):
            hold.check()
            with cache.placement_lease(fingerprint, expected=placement, expected_model=model):
                if _numerics(device) != numerics:
                    raise ValueError("grid numerical execution settings changed between branches")
                with device_allocation_preflight(device, workspace, phase="grid_suffix"):
                    for i in range(offset, min(offset + _BRANCHES_PER_TURN, len(branches))):
                        hold.check()
                        name, _, layer = branches[i]
                        with _completed(device, (model, cuts, context, donors, host_output, grouped)):
                            if grouped is not None:
                                hidden = _normalized_branch(model, cuts, context, donors[name], layer)
                                grouped.write(hidden, i, result)
                                del hidden
                            else:
                                value = _branch(model, cuts, context, donors[name], layer, output)
                                if output == "display":
                                    result["token_ids"][i], result["probabilities"][i] = value
                                elif output == "rows":
                                    result[i].copy_(value)
                                else:
                                    result = value
                                del value
                        block_calls += len(model.transformer.h) - layer - 1
                        # Let independent connections submit even in the whole-grid diagnostic.
                        await asyncio.sleep(0)
        if responsive_display and output == "display" and offset + _BRANCHES_PER_TURN < len(branches):
            # Work here holds no GPU guard, placement lease, or branch workspace.
            # Donor and recipient snapshots remain privately owned by the request.
            await _service_ready_io()
            service_windows += 1
    hold.check()
    host_output.commit(result.values() if isinstance(result, dict) else [result])
    metrics = dict(
        schema=SCHEMA,
        output=output,
        branches=len(branches),
        placement=placement,
        numerics=numerics,
        target_block_calls=block_calls,
        prepared_recipient=prepared is not None,
        head_groups=grouped.calls if grouped is not None else None,
        prepare_start_ns=start,
        branches_start_ns=branch_start,
        finish_ns=time.monotonic_ns(),
    )
    if service_windows:
        metrics["ready_io_windows"] = service_windows
    return dict(status="success", result=result, metrics={"patch_grid": metrics})


async def execute_grid(server, request):
    spec = request["_patch_grid"]
    if spec["op"] == "capture":
        # Existing V1 publication, conditional write and admission paths own the capture.
        from .model_cache_v23 import get_model_cache_v23

        model = get_model_cache_v23().get_model(request["fingerprint"])
        ids = request["inputs"]["input_ids"]
        if model is None or ids.min().item() < 0 or ids.max().item() >= getattr(model.config, "vocab_size", 0):
            return server._v1_error("PATCH_GRID_REFUSED", "unregistered model or invalid source token")
        request["_logits_reduction"] = "last_token"
        response = await server._execute_model_steps(request)
        if response.get("status") == "success":
            response["result"] = None
            response["metrics"]["patch_grid"] = dict(schema=SCHEMA, output="ack")
        return response
    try:
        if spec["op"] == "prepare":
            return await _prepare(request)
        if spec["op"] == "discard":
            return await _discard(request)
        if spec["op"] == "keep":
            return await _keep(request)
        profile = server._route_profile()
        return await _evaluate(
            request, grouped_display=profile.grouped_grid_display, responsive_display=profile.responsive_grid_display
        )
    except StateVersionConflict as exc:
        return server._v1_error(
            "STATE_VERSION_CONFLICT",
            str(exc),
            state_id=exc.state_id,
            expected_version=exc.expected,
            actual_version=exc.actual,
        )
    except (StateNotFound, StateOwnershipViolation, ValueError) as exc:
        return server._v1_error("PATCH_GRID_REFUSED", str(exc))
    except GpuReservationRejected as exc:
        return exc.response()
    except ActivationHandleCapacityError as exc:
        return server._v1_error("STATE_RECEIPT_CAPACITY", str(exc))
    except HostMemoryRejected as exc:
        return server._v1_error("V1_OUTPUT_ADMISSION_REFUSED", str(exc))
    except torch.cuda.OutOfMemoryError:
        return server._v1_error("RESOURCE_EXHAUSTED", "patch grid exceeded device workspace")
