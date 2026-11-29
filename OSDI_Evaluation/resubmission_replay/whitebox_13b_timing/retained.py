"""Independent persistent comparator policies for the bounded FP32 wire pilot.

Only the qualified retained policy owns activations.  The uncached recompute
control exploits this *specific* fixture's equal prefix and final-token,
all-channel intervention.  It is not an arbitrary intervention implementation
or a claim that recomputation is the best known-program application policy.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time
import traceback
import weakref

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.native import RetainedLlama, observed_model, memory


RECOMPUTE_POLICY = "donor_input_equivalent_full_recompute"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _owned_cpu_logits(value):
    """Return one complete independent FP32 CPU image, ready for socket send.

    CUDA output uses an explicitly pinned destination and the current producer
    stream. Both source and destination remain owned until the recorded copy
    completion is joined. This does not cast logits, pool outputs, or add a
    second full output clone. CPU structural controls use one pageable snapshot.
    """
    _require(value.dtype == torch.float32 and value.device.type in ("cpu", "cuda"),
             "baseline output must already be CPU/CUDA FP32")
    cuda_output = value.device.type == "cuda"
    cpu = torch.empty(tuple(value.shape), dtype=torch.float32, device="cpu",
                      pin_memory=cuda_output)
    if cuda_output:
        stream = torch.cuda.current_stream(value.device)
        completed = torch.cuda.Event()
        try:
            with torch.cuda.stream(stream):
                cpu.copy_(value.detach(), non_blocking=True)
                completed.record(stream)
        except BaseException:
            # A failed enqueue may have issued a partial copy. Do not release
            # either backing until that work has quiesced.
            stream.synchronize()
            raise
        completed.synchronize()
    else:
        cpu.copy_(value.detach())
    return cpu


def _integer_vector(value, name):
    if torch.is_tensor(value):
        _require(value.device.type == "cpu" and value.dtype == torch.long
                 and value.ndim == 2 and value.shape[0] == 1,
                 name + " must be one CPU int64 input recipe")
        value = value[0].tolist()
    _require(type(value) in (list, tuple) and value
             and all(type(item) is int for item in value), name + " must contain exact integers")
    return tuple(value)


def validate_recompute_fixture(scope):
    """Reject the shortcut when causal prefix equality does not establish it."""
    inputs = scope["inputs"]
    recipient = _integer_vector(inputs["recipient_ids"], "recipient_ids")
    donor = _integer_vector(inputs["donor_ids"], "donor_ids")
    mask = _integer_vector(inputs["attention_mask"], "attention_mask")
    positions = _integer_vector(inputs["position_ids"], "position_ids")
    _require(len(recipient) == len(donor) and recipient[:-1] == donor[:-1]
             and recipient[-1] != donor[-1],
             "recompute shortcut requires identical prefix and different final token")
    _require(mask == (1,) * len(recipient) and positions == tuple(range(len(recipient))),
             "recompute shortcut requires identical unpadded zero-offset causal inputs")
    _require(scope["execution"]["use_cache"] is False
             and scope["execution"]["parameter_dtype"] == "float16"
             and scope["execution"]["attention"] == "eager",
             "recompute shortcut requires the selected FP16/eager/no-KV execution")
    vocab = scope["model"]["vocab_size"]
    _require(all(0 <= item < vocab for item in recipient + donor), "input recipe exceeds vocabulary")
    return {"recipient": recipient, "donor": donor, "attention_mask": mask, "position_ids": positions}


@dataclass(frozen=True)
class Recipe:
    owner: str
    model_identity: str
    cut: int
    role: str


class RecomputeLlama:
    """Plain full forwards with CPU input recipes, never a hidden/output cache.

    ``park_owner`` and ``restore_owner`` are legal no-ops: no private device
    activation exists to copy.  The predeclared input recipe lives in ordinary
    CPU metadata, not a Djinn-shaped fake checkpoint allocation.
    """
    policy = RECOMPUTE_POLICY

    def __init__(self, model, identity, scope):
        self.model, self.model_identity = model, identity
        self.recipes = validate_recompute_fixture(scope)
        self.device = next(model.parameters()).device
        self.blocks = model.model.layers
        _require(model.config.model_type == "llama" and not model.training
                 and model.config._attn_implementation == "eager",
                 "recompute worker requires eval/eager Llama")
        self.states = {}
        self.next_handle = 0

    def _get(self, owner, handle):
        record = self.states.get(handle)
        if record is None:
            raise KeyError("missing input recipe")
        if record.owner != owner:
            raise PermissionError("foreign input recipe")
        _require(record.model_identity == self.model_identity, "input recipe model identity differs")
        return record

    @torch.no_grad()
    def _forward(self, role):
        # Inputs are tiny compared with the required output and are ephemeral
        # device values; no tensor is stored on this worker after the return.
        ids = torch.tensor([self.recipes[role]], dtype=torch.long, device=self.device)
        mask = torch.tensor([self.recipes["attention_mask"]], dtype=torch.long, device=self.device)
        positions = torch.tensor([self.recipes["position_ids"]], dtype=torch.long, device=self.device)
        return self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                          use_cache=False, return_dict=True).logits

    @torch.no_grad()
    def capture(self, owner, ids, cut, *, role="recipient", **extra):
        _require(type(owner) is str and owner, "explicit recipe owner required")
        _require(role in ("recipient", "donor"), "unknown recipe role")
        _require(type(cut) is int and 0 <= cut < len(self.blocks), "invalid recipe cut")
        _require(_integer_vector(ids, "input_ids") == self.recipes[role], "capture input differs from frozen recipe")
        _require(set(extra) <= {"attention_mask", "position_ids"}, "unsupported replay context")
        for name, value in extra.items():
            _require(_integer_vector(value, name) == self.recipes[name], "capture context differs: " + name)
        output = self._forward(role)
        handle = f"recipe-{self.next_handle}"
        self.next_handle += 1
        self.states[handle] = Recipe(owner, self.model_identity, cut, role)
        return output, handle

    @torch.no_grad()
    def resume(self, owner, handle, *, update="identity", donor=None):
        record = self._get(owner, handle)
        _require(record.role == "recipient", "resume requires recipient recipe")
        _require(update in ("identity", "donor_all_channels"), "unsupported recipe intervention")
        if update == "identity":
            _require(donor is None, "identity must not consume donor")
            role = "recipient"
        else:
            source = self._get(owner, donor)
            _require(source.role == "donor" and source.cut == record.cut,
                     "donor recipe role or cut differs")
            role = "donor"
        return self._forward(role)

    def stats(self, owner):
        records = [record for record in self.states.values() if record.owner == owner]
        return {"checkpoints": len(records), "host_bytes": 0, "device_bytes": 0,
                "recipe_entries": len(records), "activation_cache_entries": 0,
                "output_cache_entries": 0,
                "accounting_scope": "no_activation_tensor_storage; fixed_CPU_input_recipe_metadata_not_tensor_bytes"}

    def park_owner(self, owner):
        return dict(self.stats(owner), operation="park", no_op=True,
                    reason="CPU input recipe owns no device activation")

    def restore_owner(self, owner):
        return dict(self.stats(owner), operation="restore", no_op=True,
                    reason="CPU input recipe owns no device activation")

    def close(self, owner):
        for handle in [handle for handle, record in self.states.items() if record.owner == owner]:
            del self.states[handle]
        return self.stats(owner)


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def configure_tcp_socket(sock):
    """Avoid header/metadata Nagle + delayed-ACK stalls on serialized RPCs."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    observed = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
    _require(observed == 1, "baseline TCP_NODELAY configuration was not applied")
    return observed


def _callable_identity(fn):
    """Actual wrapper source and unwrapped body, read only at diagnostics."""
    function = getattr(fn, "__func__", fn)
    code = function.__code__
    path = Path(code.co_filename).resolve()
    row = {"module": function.__module__, "qualname": function.__qualname__,
           "process_object_id": id(fn), "source_file": str(path),
           "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "first_line": code.co_firstlineno}
    if hasattr(function, "__wrapped__"):
        row["unwrapped_body"] = _callable_identity(function.__wrapped__)
    return row


class Service:
    """One serialized, persistent model worker with switchable observations.

    Timing mode calls the original bound execution method, not a diagnostic
    hook wrapper.  Logical operation clocks include input construction and
    output materialization.  ``model_returned_ns`` is a host-return boundary,
    deliberately not called completed CUDA compute time.
    """
    def __init__(self, model, spec, arm="retained"):
        _require(arm in ("retained", "recompute"), "unknown baseline arm")
        self.spec, self.scope, self.arm = spec, spec["base_scope"], arm
        self.model, self.device = model, next(model.parameters()).device
        self.policy = RetainedLlama(model, _identity(self.scope["model"])) if arm == "retained" else RecomputeLlama(
            model, _identity(self.scope["model"]), self.scope)
        self.events, self.transitions, self.episodes, self.parking = [], [], [], {}
        self._owned_refs, self._output_refs = [], []
        self.active_calls, self.active_hooks, self.episode = 0, 0, None
        self.mode = "timing"
        self.original = self._execute_timing
        self.qualified = self._execute_qualified
        self.execute = self.original

    def actual(self):
        fn = self.execute
        return {"requested_mode": self.mode, "method_is_original": fn is self.original,
                "method_is_qualification": fn is self.qualified,
                "actual_callable": _callable_identity(fn),
                "original_callable": _callable_identity(self.original),
                "qualification_callable": _callable_identity(self.qualified),
                "active_qualification_calls": self.active_calls, "active_diagnostic_hooks": self.active_hooks,
                "qualification_event_count": len(self.events),
                "open_episode": None if self.episode is None else dict(self.episode)}

    def _quiescent(self, *, allow_episode=False):
        expected = self.original if self.mode == "timing" else self.qualified
        _require(self.execute is expected, "baseline callable changed outside its mode controller")
        _require(not self.active_calls and not self.active_hooks, "baseline execution observer still active")
        _require(allow_episode or self.episode is None, "intrusive observation during an open pilot episode")

    def _owner(self, owner):
        _require(type(owner) is str and owner, "explicit owner required")
        if self.episode is not None:
            _require(owner == self.episode["owner"], "request owner differs from open pilot episode")

    def _core(self, owner, ids, request):
        self._owner(owner)
        op = request.get("op")
        if op == "capture":
            _require(set(request) == {"op", "cut", "role"}, "capture fields differ")
            role, cut = request["role"], request["cut"]
            _require(role in ("recipient", "donor"), "explicit capture role required")
            _require(type(cut) is int and cut + 1 in self.spec["selected_cuts"] + self.spec["warmup_cuts"],
                     "capture cut was not predeclared")
            vector = _integer_vector(ids, "input_ids")
            _require(vector == tuple(self.scope["inputs"][role + "_ids"]), "capture input differs from scope")
            if self.arm == "retained":
                inputs = torch.tensor([vector], dtype=torch.long, device=self.device)
                extra = {name: torch.tensor([self.scope["inputs"][name]], dtype=torch.long, device=self.device)
                         for name in ("attention_mask", "position_ids")}
                value, handle = self.policy.capture(owner, inputs, cut, role=role, **extra)
            else:
                value, handle = self.policy.capture(owner, vector, cut, role=role)
            return value, {"session_id": owner, "continuation": {"handle": handle}}
        if op == "resume":
            _require(ids is None and set(request) in ({"op", "handle", "update"},
                {"op", "handle", "update", "donor"}), "resume fields or input differ")
            value = self.policy.resume(owner, request["handle"], update=request["update"], donor=request.get("donor"))
            return value, {"session_id": owner}
        raise ValueError("unsupported baseline execution operation")

    @torch.no_grad()
    def _execute_timing(self, owner, *, ids=None, **request):
        begin = time.monotonic_ns()
        value, metadata = self._core(owner, ids, request)
        returned = time.monotonic_ns()
        # Native Llama logits are already FP32. Never silently cast a wrong
        # result into compliance. All five episode outputs use this same owning
        # allocation and completion boundary for retained and recompute policies.
        _require(torch.is_tensor(value) and value.dtype == torch.float32
                 and list(value.shape) == self.scope["expected_output_shape"],
                 "baseline complete FP32 output shape or precision differs")
        if self.mode == "qualification":
            self._output_refs.append((owner, weakref.ref(value)))
        source_is_cuda = value.device.type == "cuda"
        cpu = _owned_cpu_logits(value)
        del value
        materialized = time.monotonic_ns()
        if self.mode == "qualification":
            self._output_refs.append((owner, weakref.ref(cpu)))
        metadata.update(worker_start_ns=begin, model_returned_ns=returned,
                        cpu_materialized_ns=materialized,
                        model_returned_boundary="host_return_not_kernel_completion",
                        output_d2h_payload_bytes=cpu.numel()*cpu.element_size() if source_is_cuda else 0,
                        raw_output_dtype="torch.float32",
                        output_cpu_is_pinned=bool(cpu.is_pinned()),
                        output_materialization=("fresh_pinned_cpu_fp32_current_stream_event" if source_is_cuda
                                                else "fresh_cpu_fp32_copy"))
        return cpu, metadata

    def _execute_qualified(self, owner, *, ids=None, **request):
        self._quiescent()
        _require(self.mode == "qualification", "qualification callable used in timing mode")
        event = {"index": len(self.events), "owner": owner, "request": dict(request),
                 "start_ns": time.monotonic_ns(), "visits": [], "forward_contexts": [],
                 "mode": "qualification", "success": False, "output_produced": False}
        self.events.append(event)
        self.active_calls += 1
        try:
            with ExitStack() as hooks:
                for index, block in enumerate(self.model.model.layers):
                    def visit(_module, args, kwargs, index=index):
                        hidden = args[0] if args else None
                        event["visits"].append("block:" + str(index))
                        event["forward_contexts"].append({"block": index,
                            "use_cache": kwargs.get("use_cache"), "grad_enabled": torch.is_grad_enabled(),
                            "inference_mode": torch.is_inference_mode_enabled(),
                            "stream": int(torch.cuda.current_stream(hidden.device).cuda_stream)
                                if hidden is not None and hidden.device.type == "cuda" else None,
                            "hidden_shape": list(hidden.shape) if hidden is not None else None})
                    hooks.callback(block.register_forward_pre_hook(visit, with_kwargs=True).remove)
                    self.active_hooks += 1
                for name, module in (("final_norm", self.model.model.norm), ("lm_head", self.model.lm_head)):
                    hooks.callback(module.register_forward_pre_hook(
                        lambda _m, _a, name=name: event["visits"].append(name)).remove)
                    self.active_hooks += 1
                result = self.original(owner, ids=ids, **request)
                event.update(success=True, output_produced=True)
                return result
        except BaseException as exc:
            event.update(exception_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            self.active_calls -= 1
            self.active_hooks = 0
            event["end_ns"] = time.monotonic_ns()

    def phase(self, owner, phase):
        self._owner(owner)
        _require(phase in ("IO_WAIT", "COMPUTE"), "unknown baseline phase")
        parking = None
        if self.mode == "qualification" and self.arm == "retained" and phase == "IO_WAIT":
            gpu_refs = [weakref.ref(value) for value in self.policy.owned_tensors(owner)
                        if value.device.type == "cuda"]
            if self.device.type == "cuda": torch.cuda.current_stream(self.device).synchronize()
            parking = {"prepark_gpu_tensor_refs_observed": len(gpu_refs), "before": memory(self.device)}
        begin = time.monotonic_ns()
        result = self.policy.park_owner(owner) if phase == "IO_WAIT" else self.policy.restore_owner(owner)
        end = time.monotonic_ns()
        if parking is not None:
            if self.device.type == "cuda": torch.cuda.current_stream(self.device).synchronize()
            parking.update(postpark_gpu_tensor_refs_alive=sum(ref() is not None for ref in gpu_refs),
                           after=memory(self.device))
            self.parking[owner] = parking
        return {"status": "success", "session_id": owner, "phase": phase,
                "start_ns": begin, "end_ns": end, "state": result,
                "qualification_parking": parking}

    def close(self, owner):
        self._owner(owner)
        begin = time.monotonic_ns()
        result = self.policy.close(owner)
        return {"status": "success", "session_id": owner, "start_ns": begin,
                "end_ns": time.monotonic_ns(), "state": result}

    def _stats(self, owner, stage):
        self._quiescent()
        if self.arm == "retained":
            # These content copies and weak observations are forbidden inside
            # a measured episode. Normal phase receipts remain cheap stats.
            for value in self.policy.owned_tensors(owner):
                self._owned_refs.append((owner, str(value.device), weakref.ref(value)))
            value = None
            state = self.policy.snapshot(owner)
        else:
            state = {"owner": owner, "records": [dict(vars(record), handle=handle)
                for handle, record in self.policy.states.items() if record.owner == owner],
                "members": [], "authoritative_host_members": [], "current_storage": [],
                "authoritative_host_storage": [], "all_owned_storage": [],
                "current_device_bytes": 0, "current_host_bytes": 0,
                "all_owned_device_bytes": 0, "all_owned_host_bytes": 0,
                "authoritative_host_bytes": 0, "immutable_host_images": 0,
                "parked_handles": [], "recipe": self.policy.stats(owner),
                "representation": "CPU_input_recipes_only_no_activation_or_output_cache"}
        owned = [(device, ref) for ref_owner, device, ref in self._owned_refs if ref_owner == owner]
        outputs = [ref for ref_owner, ref in self._output_refs if ref_owner == owner]
        state.update(stage=stage, actual=self.actual(),
                     observed_owned_tensor_refs=len(owned),
                     live_owned_tensor_refs=sum(ref() is not None for _, ref in owned),
                     observed_device_tensor_refs=sum(device != "cpu" for device, _ in owned),
                     live_device_tensor_refs=sum(device != "cpu" and ref() is not None for device, ref in owned),
                     observed_output_refs=len(outputs), live_output_refs=sum(ref() is not None for ref in outputs),
                     qualification_parking=self.parking.get(owner))
        return state

    def diagnostic(self, command):
        op = command.get("op", command.get("kind"))
        self._quiescent(allow_episode=op == "end_episode")
        if op == "mode":
            mode = {"qualify": "qualification", "pilot": "timing"}.get(command.get("mode"), command.get("mode"))
            _require(mode in ("qualification", "timing"), "unknown observer mode")
            previous = self.mode
            self.mode = mode
            self.execute = self.original if mode == "timing" else self.qualified
            row = {"index": len(self.transitions), "previous_mode": previous,
                   "requested_mode": mode, "at_ns": time.monotonic_ns(), "actual": self.actual()}
            self.transitions.append(row)
            return row
        if op == "begin_episode":
            owner = command["owner"]
            _require(self.mode == "timing" and type(owner) is str and owner, "timed episode requires original method and owner")
            _require(not any(row["owner"] == owner for row in self.episodes), "episode owner reused")
            self.episode = {"owner": owner}
            row = {"owner": owner, "begin_ns": time.monotonic_ns(), "begin_actual": self.actual()}
            self.episodes.append(row)
            return {**row, "actual": self.actual()}
        if op == "end_episode":
            _require(self.episode == {"owner": command["owner"]}, "episode close owner differs")
            _require(not any(record.owner == command["owner"] for record in self.policy.states.values()),
                     "episode ended with owned state")
            row = self.episodes[-1]
            row.update(end_ns=time.monotonic_ns(), end_actual=self.actual())
            self.episode = None
            return {**row, "actual": self.actual()}
        if op == "stats":
            return self._stats(command["owner"], command.get("stage"))
        if op == "events":
            start = command.get("start", 0)
            _require(type(start) is int and 0 <= start <= len(self.events), "invalid event cursor")
            return {"event_count": len(self.events), "events": self.events[start:], "actual": self.actual()}
        if op == "drop_backing":
            owner, handle = command["owner"], command["handle"]
            record = self.policy._get(owner, handle)
            if self.arm == "retained":
                _require("hidden" in record.state, "owned hidden backing already missing")
                del record.state["hidden"]
            else:
                del self.policy.states[handle]
            return {"owner": owner, "handle": handle, "released": True,
                    "representation": "retained_hidden" if self.arm == "retained" else "CPU_input_recipe"}
        if op in ("resources", "stop"):
            from .support import resource_row
            row = {"resources": resource_row(), "actual": self.actual(),
                   "active_state_entries": len(self.policy.states),
                   "live_output_refs": sum(ref() is not None for _, ref in self._output_refs)}
            if op == "stop":
                _require(not self.policy.states, "stop with unclosed baseline owner")
                row.update(events=self.events, transitions=self.transitions, episodes=self.episodes)
            return row
        raise ValueError("unknown diagnostic command")


def serve_connection(sock, service):
    """No output tensor or NumPy view survives into the next socket request."""
    from .wire import recv_packet, send_packet
    while True:
        try:
            envelope, unexpected_tensor = recv_packet(sock)
        except EOFError:
            break
        _require(unexpected_tensor is None and set(envelope) == {"command"}, "requests must contain metadata only")
        command = envelope["command"]
        cpu = None
        stopping = False
        try:
            kind = command["kind"]
            if kind == "execute":
                cpu, result = service.execute(command["owner"], ids=command.get("ids"), **command["request"])
            elif kind == "phase":
                result = service.phase(command["owner"], command["phase"])
            elif kind == "close":
                result = service.close(command["owner"])
            elif kind == "diagnostic":
                result = service.diagnostic(command["request"])
                stopping = command["request"].get("op", command["request"].get("kind")) == "stop"
            else:
                raise ValueError("unknown socket request")
        except Exception as exc:
            response = {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)}}
        else:
            response = {"status": "success", "result": result}
        # A partial serialization/socket failure is terminal. Do not append a
        # second error packet into the middle of an already-started tensor body.
        try:
            send_packet(sock, response, cpu)
        finally:
            # A previous loop-local payload is otherwise live during the next
            # request, including close and its cleanup observer.
            del cpu
        if stopping:
            break


class Transport:
    def __init__(self, sock, spec):
        self.sock, self.spec = sock, spec

    def _rpc(self, command):
        from .wire import recv_packet, send_packet
        send_packet(self.sock, {"command": command})
        response, tensor = recv_packet(self.sock)
        if response.get("status") != "success":
            error = response.get("error", {})
            raise RuntimeError(f"{error.get('type', 'BaselineError')}: {error.get('message', 'missing response')}")
        return response["result"], tensor

    async def execute(self, owner, *, ids=None, **request):
        metadata, tensor = self._rpc({"kind": "execute", "owner": owner, "ids": ids, "request": request})
        _require(torch.is_tensor(tensor) and tensor.device.type == "cpu" and tensor.dtype == torch.float32
                 and list(tensor.shape) == self.spec["base_scope"]["expected_output_shape"],
                 "wire did not deliver a complete FP32 CPU output")
        _require(metadata.get("session_id") == owner, "baseline response owner differs")
        return tensor, metadata

    async def phase(self, owner, phase):
        result, tensor = self._rpc({"kind": "phase", "owner": owner, "phase": phase})
        _require(tensor is None and result.get("status") == "success" and result.get("session_id") == owner,
                 "baseline phase owner/status differs")
        return result

    async def close(self, owner):
        result, tensor = self._rpc({"kind": "close", "owner": owner})
        _require(tensor is None and result.get("status") == "success" and result.get("session_id") == owner,
                 "baseline close owner/status differs")
        return result

    def diagnostic(self, command):
        result, tensor = self._rpc({"kind": "diagnostic", "request": command})
        _require(tensor is None, "diagnostic unexpectedly delivered model output")
        return result

    def disconnect(self):
        self.sock.close()


def worker(spec, out, receipt_path, arm="retained"):
    """Dedicated independent worker; main owns scheduling, source freeze and seal."""
    from .support import validate_child, load_model, write_json, read_json, resource_row, check_resources
    import transformers
    begin = time.monotonic_ns()
    validate_child(spec, receipt_path)
    _require(not any(name == "djinn" or name.startswith("djinn.") for name in sys.modules),
             "independent baseline process inherited Djinn imports")
    model = load_model(spec, receipt_path)
    service = Service(model, spec, arm)
    resources = resource_row()
    check_resources(spec, resources)
    out = Path(out)
    final = {"worker_pid": os.getpid(), "arm": arm, "completed": False,
             "connection_tcp_nodelay": None}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener_nodelay = configure_tcp_socket(listener)
            listener.bind(("127.0.0.1", 15994))
            listener.listen(1)
            listener.settimeout(spec["launch"]["deadline_s"])
            ready = {"scope_sha256": _identity(spec), "arm": arm, "worker_pid": os.getpid(),
                     "address": list(listener.getsockname()), "observed_model": observed_model(model),
                     "resources": resources, "start_ns": begin, "ready_ns": time.monotonic_ns(),
                     "receipt_sha256": _identity(read_json(receipt_path)),
                     "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "cuda_initialized": torch.cuda.is_initialized()},
                     "policy": "qualified_immutable_retained_context" if arm == "retained" else RECOMPUTE_POLICY,
                     "output_transport": "TCP_complete_raw_FP32_bytes_no_shared_memory_tensor_reducer",
                     "listener_tcp_nodelay": listener_nodelay,
                     "instrumentation": service.actual(), "djinn_imported": False}
            write_json(out / "ready.json", ready)
            with listener.accept()[0] as sock:
                final["connection_tcp_nodelay"] = configure_tcp_socket(sock)
                sock.settimeout(spec["launch"]["deadline_s"])
                serve_connection(sock, service)
        _require(not service.policy.states and service.episode is None, "baseline worker ended with owned state")
        check_resources(spec, resource_row())
        final["completed"] = True
    except BaseException as exc:
        final.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        final.update(events=service.events, transitions=service.transitions, episodes=service.episodes,
                     active_state_entries=len(service.policy.states),
                     live_output_refs=sum(ref() is not None for _, ref in service._output_refs),
                     resources=resource_row(), actual=service.actual(), end_ns=time.monotonic_ns())
        write_json(out / "worker_result.json", final)
    return final


async def connect(spec, out, receipt_path, arm="retained"):
    from .support import validate_child, read_json, resource_row, check_resources
    begin = time.monotonic_ns()
    validate_child(spec, receipt_path)
    _require(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), "client must be GPU-free")
    ready = read_json(Path(out) / "ready.json")
    _require(ready["scope_sha256"] == _identity(spec) and ready["arm"] == arm
             and ready["receipt_sha256"] == _identity(read_json(receipt_path)),
             "baseline ready scope, role or validation receipt differs")
    _require(ready["address"] == ["127.0.0.1", 15994], "unscoped baseline listener")
    sock = socket.create_connection(tuple(ready["address"]), timeout=spec["launch"]["deadline_s"])
    try:
        nodelay = configure_tcp_socket(sock)
    except BaseException:
        sock.close()
        raise
    resources = resource_row()
    check_resources(spec, resources, client=True)
    return Transport(sock, spec), {"start_ns": begin, "connected_ns": time.monotonic_ns(),
        "worker": ready, "resources": resources, "client_pid": os.getpid(),
        "client_visible_gpus": 0, "client_cuda_initialized": torch.cuda.is_initialized(),
        "connection_tcp_nodelay": nodelay}
