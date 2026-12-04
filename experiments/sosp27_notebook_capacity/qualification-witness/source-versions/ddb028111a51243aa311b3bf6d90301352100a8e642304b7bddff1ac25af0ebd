"""Exact branch replay, grid admission and version snapshots on the normal V1 contract."""

import asyncio
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.patch_grid_contract import SCHEMA, validate_grid
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.server import patch_grid
from djinn.server.server import DjinnServer


def spec(branches=None, output="rows"):
    return dict(
        schema=SCHEMA,
        op="evaluate",
        branches=branches if branches is not None else [["donor", 2, 0], ["donor", 2, 1]],
        output=output,
    )


@pytest.mark.parametrize("branches", [[], [["x", True, 0]], [["x", 0, -1]], [["x", 0, 0], ["x", 1, 1]]])
def test_invalid_grid(branches):
    with pytest.raises(ValueError):
        validate_grid(spec(branches))


def test_wire_requires_marker_and_bound_shape():
    server = object.__new__(DjinnServer)
    server._route_profile = lambda: SimpleNamespace(patch_grid=True)
    ids = torch.tensor([[1, 2]])
    payload = ModelExecutionSerializer.serialize_execute_request(
        "f", {"input_ids": ids}, extra_metadata={"stage": SCHEMA, "patch_grid": spec()}
    )
    _, inputs, _, extras = ModelExecutionSerializer.deserialize_execute_request(payload)
    req = dict(inputs=inputs, _execution_phase="generic")
    server._attach_stage_metadata(req, extras)
    assert req["_patch_grid"] == spec() and "_stage" not in req
    patch_grid.validate_call(req)
    with pytest.raises(ValueError, match="marker"):
        server._attach_stage_metadata({}, {"patch_grid": spec()})
    with pytest.raises(ValueError, match="generic"):
        patch_grid.validate_call(dict(req, _kv_probe=True))
    with pytest.raises(ValueError, match="unpadded"):
        patch_grid.validate_call(dict(req, inputs=dict(input_ids=ids, attention_mask=torch.ones_like(ids))))
    with pytest.raises(ValueError, match="one intervention"):
        validate_grid(spec(output="full"))


def make_model():
    with torch.random.fork_rng():
        torch.manual_seed(728)
        cfg = GPT2Config(vocab_size=23, n_positions=12, n_layer=3, n_head=2, n_embd=12, attn_implementation="sdpa")
        return GPT2LMHeadModel(cfg).eval()


@torch.inference_mode()
def oracle(model, ids, donor, layer):
    def replace(module, args, result):
        result[0][:, -1:, :].copy_(donor)

    with model.transformer.h[layer].register_forward_hook(replace):
        return model(ids).logits


def test_full_shape_suffix_matches_actual_hook_and_all_readouts():
    model = make_model()
    ids = torch.tensor([[4, 1, 5, 9]])
    donor = torch.arange(12, dtype=torch.float32).reshape(1, 1, 12)
    device, layers, output_bytes = patch_grid._layout(model, ids, spec()["branches"], "rows")
    assert device.type == "cpu"
    assert output_bytes == 2 * model.config.vocab_size * 4
    cuts, context = patch_grid._capture_recipient(model, ids, layers)
    for layer in layers:
        logits = oracle(model, ids, donor, layer)
        assert torch.equal(logits, patch_grid._branch(model, cuts, context, donor, layer, "full"))
        row = logits[0, -1]
        assert torch.equal(row, patch_grid._branch(model, cuts, context, donor, layer, "rows"))
        val, idx = row.softmax(-1).max(0)
        assert patch_grid._branch(model, cuts, context, donor, layer, "display") == (idx.item(), val.item())
    with model.transformer.h[0].register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError, match="hooks"):
            patch_grid._layout(model, ids, spec()["branches"], "rows")


@pytest.mark.asyncio
async def test_snapshot_is_stable_after_other_work_and_stale_read_fails(monkeypatch):
    from djinn.server import model_cache_v23

    model = make_model()
    ids = torch.tensor([[2, 5, 6]])
    donor = torch.ones(1, 1, 12)
    version = [2]
    lease = SimpleNamespace(identity=dict(incarnation=1))

    @contextmanager
    def borrow(session_id, expected_versions, preserve_placement):
        assert session_id == "alice" and preserve_placement
        if expected_versions != {"donor": version[0]}:
            raise ValueError("stale donor")
        yield {"donor": donor}

    @contextmanager
    def placement(fp, expected=None, expected_model=None):
        assert fp == "f" and expected_model is model
        if expected is not None and expected != lease.identity:
            raise ValueError("stale placement")
        yield lease

    lock = asyncio.Lock()
    monkeypatch.setattr(patch_grid, "gpu_execution_guard", lambda **kwargs: lock)
    monkeypatch.setattr(
        model_cache_v23,
        "get_model_cache_v23",
        lambda: SimpleNamespace(get_model=lambda _: model, placement_lease=placement),
    )
    monkeypatch.setattr(
        patch_grid,
        "get_persistent_state_store",
        lambda: SimpleNamespace(request_scope=lambda _: nullcontext(), borrow_many_for_execution=borrow),
    )
    hold = SimpleNamespace(check=lambda: None, deadline_monotonic=1e20, lease=SimpleNamespace(session_id="alice"))
    req = dict(_patch_grid=spec(), _v1_hold=hold, inputs={"input_ids": ids}, fingerprint="f")
    first_executed = asyncio.Event()
    original = patch_grid._branch

    def branch(*args):
        value = original(*args)
        first_executed.set()
        return value

    monkeypatch.setattr(patch_grid, "_branch", branch)

    async def update():
        await first_executed.wait()
        async with lock:
            donor.zero_()
            version[0] += 1

    reference = torch.stack([oracle(model, ids, donor, i)[0, -1] for i in (0, 1)])
    result, _ = await asyncio.gather(patch_grid._evaluate(req), update())
    assert torch.equal(reference, result["result"])
    req.pop("_compact_host_output").release()
    with pytest.raises(ValueError, match="stale donor"):
        await patch_grid._evaluate(req)
    req["_patch_grid"] = dict(spec([["donor", 3, 0]]), placement=dict(incarnation=99))
    with pytest.raises(ValueError, match="stale placement"):
        await patch_grid._evaluate(req)
    req["_patch_grid"] = dict(spec([["donor", 3, 0]]), numerics={"different": True})
    with pytest.raises(ValueError, match="numerical"):
        await patch_grid._evaluate(req)
    from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected

    budget = HostMemoryBudget(12)
    monkeypatch.setattr(patch_grid, "get_host_memory_budget", lambda: budget)
    req["_patch_grid"] = spec([["donor", 3, 0]])
    with pytest.raises(HostMemoryRejected):
        await patch_grid._evaluate(req)
    assert "_compact_host_output" not in req
    # Cancellation between branches releases both the pending CPU result and
    # temporary scratch before another request can use the session.
    budget = HostMemoryBudget(1 << 20)
    monkeypatch.setattr(patch_grid, "get_host_memory_budget", lambda: budget)
    first_executed.clear()
    req["_patch_grid"] = spec([["donor", 3, 0]] * 8)
    task = asyncio.create_task(patch_grid._evaluate(req))
    await first_executed.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not lock.locked() and "_compact_host_output" not in req
    assert budget.snapshot()["pending_bytes"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("same_source,force_two", [(True, False), (True, True), (False, False)])
async def test_joint_bank_is_exact_private_and_releasable(monkeypatch, same_source, force_two):
    from djinn.core.patch_grid_contract import cut_name, donor_name
    from djinn.server import model_cache_v23
    from djinn.server.persistent_state_store import PersistentStateStore, StateVersionConflict, StateOwnershipViolation

    model = make_model()
    store = PersistentStateStore(device="cpu")
    owner = "alice"
    key = "a" * 32
    hold = SimpleNamespace(check=lambda: None, deadline_monotonic=1e20, lease=SimpleNamespace(session_id=owner))
    placement = dict(incarnation=1)

    @contextmanager
    def borrow_model(fingerprint, expected=None, expected_model=None):
        assert fingerprint == "f" and expected_model is model
        if expected is not None and expected != placement:
            raise ValueError("stale placement")
        yield SimpleNamespace(identity=placement)

    monkeypatch.setattr(
        model_cache_v23,
        "get_model_cache_v23",
        lambda: SimpleNamespace(get_model=lambda _: model, placement_lease=borrow_model),
    )
    monkeypatch.setattr(patch_grid, "get_persistent_state_store", lambda: store)
    monkeypatch.setattr(store, "request_scope", lambda _: nullcontext())
    monkeypatch.setattr(patch_grid, "_FUSE_MATCHING_INPUTS", not force_two)
    lock = asyncio.Lock()
    monkeypatch.setattr(patch_grid, "gpu_execution_guard", lambda **kwargs: lock)
    ids = torch.tensor([[4, 1, 5, 9]])
    source = ids.clone() if same_source else torch.tensor([[2, 1, 0]])
    prep = dict(schema=SCHEMA, op="prepare", key=key, sources=[0, 1], targets=[0, 2], position=-2)
    req = dict(
        _patch_grid=prep,
        _v1_hold=hold,
        inputs=dict(input_ids=ids, source_ids=source),
        fingerprint="f",
        _execution_phase="generic",
    )
    patch_grid.validate_call(req)
    calls = []
    original = model.transformer.forward

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model.transformer, "forward", counted)
    report = (await patch_grid._prepare(req))["metrics"]["patch_grid"]
    expected_passes = 1 if same_source and not force_two else 2
    assert len(calls) == report["clean_forwards"] == expected_passes
    assert report["cut_bytes"] == 2 * ids.shape[1] * model.config.n_embd * 4
    assert len(store._entries) == 3
    with pytest.raises(StateVersionConflict):
        await patch_grid._prepare(req)
    assert len(calls) == expected_passes
    # Re-read real source activations independently of the combined capture.
    with torch.inference_mode():
        reference_donors = {}
        with ExitStack() as hooks:
            for i in (0, 1):

                def capture(module, args, out, layer=i):
                    reference_donors[layer] = out[0][:, -2:-1].clone()

                hooks.callback(model.transformer.h[i].register_forward_hook(capture).remove)
            model(source)
    branches = [[donor_name(key, 1), 0, 2], [donor_name(key, 0), 0, 0], [donor_name(key, 1), 0, 2]]
    fixed = dict(
        spec(branches), prepared=dict(key=key, targets=[0, 2]), placement=placement, numerics=report["numerics"]
    )
    read = dict(req, inputs=dict(input_ids=ids), _patch_grid=fixed)
    patch_grid.validate_call(read)
    before = len(calls)
    got = await patch_grid._evaluate(read)
    assert len(calls) == before and got["metrics"]["patch_grid"]["prepared_recipient"]
    assert torch.equal(
        got["result"],
        torch.stack([oracle(model, ids, reference_donors[s], t)[0, -1] for s, t in [(1, 2), (0, 0), (1, 2)]]),
    )
    read.pop("_compact_host_output").release()
    with pytest.raises(ValueError, match="derivation"):
        await patch_grid._evaluate(dict(read, inputs=dict(input_ids=ids.flip(1))))
    foreign_hold = SimpleNamespace(check=lambda: None, deadline_monotonic=1e20, lease=SimpleNamespace(session_id="bob"))
    with pytest.raises(StateOwnershipViolation):
        await patch_grid._evaluate(dict(read, _v1_hold=foreign_hold))
    with pytest.raises(ValueError, match="stale placement"):
        await patch_grid._evaluate(dict(read, _patch_grid=dict(fixed, placement=dict(incarnation=4))))
    discard = dict(read, _patch_grid=dict(schema=SCHEMA, op="discard", key=key, origin=report["origin"]))
    keep = dict(read, _patch_grid=dict(discard["_patch_grid"], op="keep"))
    patch_grid.validate_call(keep)
    assert (await patch_grid._keep(keep))["metrics"]["patch_grid"]["output"] == "kept"
    assert cut_name(key) in store._entries
    with pytest.raises(StateOwnershipViolation):
        await patch_grid._keep(dict(keep, _v1_hold=foreign_hold))
    with pytest.raises(ValueError, match="derivation"):
        await patch_grid._keep(dict(keep, _patch_grid=dict(keep["_patch_grid"], origin="0" * 64)))
    await patch_grid._discard(discard)
    await patch_grid._discard(discard)
    assert cut_name(key) not in store._entries and len(store._entries) == 2
    from djinn.server.persistent_state_store import StateNotFound
    with pytest.raises(StateNotFound):
        await patch_grid._keep(keep)
    # Recycling a cut name at version zero via the generic state API must not
    # turn an unrelated tensor into a certified clean recipient.
    store.persist(state_id=cut_name(key), session_id=owner, tensor=torch.zeros((2, 4, model.config.n_embd)))
    with pytest.raises(ValueError, match="derivation"):
        await patch_grid._evaluate(read)
    with pytest.raises(ValueError, match="derivation"):
        await patch_grid._discard(discard)
    assert store.release_session(owner) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "condition", ["enabled", "unsupported", "host_pressure", "device_pressure", "cancel", "flush_error", "peer_window", "cancel_window"]
)
async def test_grouped_display_preserves_order_lifetime_and_fallback(monkeypatch, condition):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import model_cache_v23
    from djinn.server.gpu_reservation import GpuReservationRejected

    model = make_model()
    ids = torch.tensor([[4, 1, 5, 9]])
    branches = [["a", 0, 0], ["b", 0, 2], ["a", 0, 1], ["b", 0, 0], ["a", 0, 2]]
    bank = {"a": torch.ones(1, 1, 12), "b": torch.arange(12.0).view(1, 1, 12)}
    placement = SimpleNamespace(identity={"incarnation": 1})
    cache = SimpleNamespace(get_model=lambda _: model, placement_lease=lambda *args, **kwargs: nullcontext(placement))
    store = SimpleNamespace(
        request_scope=lambda _: nullcontext(), borrow_many_for_execution=lambda **kw: nullcontext(bank)
    )
    monkeypatch.setattr(model_cache_v23, "get_model_cache_v23", lambda: cache)
    monkeypatch.setattr(patch_grid, "get_persistent_state_store", lambda: store)
    lock = asyncio.Lock()
    monkeypatch.setattr(patch_grid, "gpu_execution_guard", lambda **kwargs: lock)
    # The baseline scratch (248 B) and result (40 B) fit, the extra 276 B do not.
    budget = HostMemoryBudget(limit_bytes=300 if condition == "host_pressure" else 10_000)
    monkeypatch.setattr(patch_grid, "get_host_memory_budget", lambda: budget)
    if condition != "unsupported":
        monkeypatch.setattr(patch_grid, "_grouped_display_supported", lambda *args: True)
    original_preflight = patch_grid.device_allocation_preflight

    @contextmanager
    def preflight(device, nbytes, *, phase, persistent_bytes=0):
        if condition == "device_pressure" and phase == "grid_display_buffer":
            raise GpuReservationRejected(
                phase=phase, required_bytes=persistent_bytes, free_bytes=0, safety_margin_bytes=0
            )
        with original_preflight(device, nbytes, phase=phase, persistent_bytes=persistent_bytes):
            yield

    monkeypatch.setattr(patch_grid, "device_allocation_preflight", preflight)
    pending = asyncio.Event()
    write = patch_grid._GroupedDisplay.write

    def observed(self, normalized, index, result):
        if index == 3 and condition == "flush_error":
            raise RuntimeError("interrupted grouped flush")
        write(self, normalized, index, result)
        if index == 0:
            assert self.calls == 0
            pending.set()

    monkeypatch.setattr(patch_grid._GroupedDisplay, "write", observed)
    hold = SimpleNamespace(check=lambda: None, deadline_monotonic=1e20, lease=SimpleNamespace(session_id="alice"))
    req = dict(_patch_grid=spec(branches, "display"), _v1_hold=hold, inputs=dict(input_ids=ids), fingerprint="f")
    windows = []
    original_window = patch_grid._service_ready_io

    async def observe_window():
        assert not lock.locked()
        windows.append(len(windows))
        if condition == "cancel_window":
            asyncio.current_task().cancel()
        await original_window()

    monkeypatch.setattr(patch_grid, "_service_ready_io", observe_window)
    responsive = condition in ("peer_window", "cancel_window")
    task = asyncio.create_task(patch_grid._evaluate(req, grouped_display=True, responsive_display=responsive))
    if condition == "cancel_window":
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(windows) == 1
    elif condition == "cancel":
        await asyncio.wait_for(pending.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif condition == "flush_error":
        with pytest.raises(RuntimeError, match="interrupted grouped flush"):
            await task
    else:
        response = await task
        value, stats = response["result"], response["metrics"]["patch_grid"]
        assert stats["head_groups"] == (2 if condition in ("enabled", "peer_window") else None)
        assert len(windows) == stats.get("ready_io_windows", 0) == (len(branches) - 1 if responsive else 0)
        ref = [oracle(model, ids, bank[name], layer)[0, -1].softmax(-1).max(0) for name, _, layer in branches]
        assert torch.equal(value["token_ids"], torch.stack([idx for _, idx in ref]).int())
        assert torch.equal(value["probabilities"], torch.stack([score for score, _ in ref]))
        req.pop("_compact_host_output").release()
    assert not lock.locked() and "_compact_host_output" not in req
    assert budget.snapshot()["reserved_bytes"] == 0


def test_responsive_display_requires_frozen_named_grid_profile():
    from djinn.core.deployment_profile import configured_profile, ProfileConfigurationChanged

    env = dict(DJINN_DEPLOYMENT_PROFILE="model-v1", DJINN_REQUEST_LIFETIME_V1="1",
               DJINN_V1_ACTIVATION_DIRECTIVES="1", DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_PATCH_GRID="1")
    before = configured_profile(env)
    assert not before.manifest()["patch_grid"]["responsive_display"]
    env["DJINN_PATCH_GRID_RESPONSIVE"] = "1"
    with pytest.raises(ProfileConfigurationChanged):
        before.check_configuration(env)
    assert configured_profile(env).manifest()["patch_grid"]["responsive_display"]
    del env["DJINN_PATCH_GRID"]
    assert not configured_profile(env).responsive_grid_display
