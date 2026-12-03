"""Exact branch replay, grid admission and version snapshots on the normal V1 contract."""

import asyncio
from contextlib import contextmanager, nullcontext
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
