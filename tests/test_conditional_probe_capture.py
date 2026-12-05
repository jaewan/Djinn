"""Versioned activation probes used by the factual intervention workload."""
import pytest
import torch

from djinn.server.activation_hooks import ActivationDirectiveError, ActivationSession
from djinn.server.persistent_state_store import PersistentStateStore, StateVersionConflict
from tests.test_v1_probe_step import _handler, _logits, _server, model


def captures(version):
    return {"capture": [{"module": str(i), "session_id": "s", "state_id": f"row{i}",
                         "expected_version": version} for i in range(2)]}


def test_delayed_create_after_replacement_and_park():
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024)
    a, b = torch.zeros(1, 2, 4), torch.ones(1, 2, 4)
    bank = captures(-1)
    with ActivationSession(model, bank, store=store) as session:
        model(a)
    assert [c["version"] for c in session.captures] == [0, 0]
    assert store.park_session("s")["moved_states"] == 2
    one = {"capture": [dict(bank["capture"][1], expected_version=0)]}
    with ActivationSession(model, one, store=store) as session:
        model(b)
    assert session.captures[0]["version"] == 1
    with pytest.raises(StateVersionConflict), ActivationSession(model, bank, store=store):
        model(a)
    assert torch.equal(store.read(state_id="row0", session_id="s"), a)
    patch = {"patch": [dict(one["capture"][0], expected_version=1)]}
    with ActivationSession(model, patch, store=store):
        assert torch.equal(model(a), b)
    patch["patch"][0]["expected_version"] = 0
    with pytest.raises(StateVersionConflict), ActivationSession(model, patch, store=store):
        model(a)


def test_create_bank_storage_failure_publishes_no_names(monkeypatch):
    store = PersistentStateStore(device="cpu", host_capacity_bytes=1024)
    copy = store._copy_to_device
    def injected(tensor):
        if tensor.sum() > 0:
            raise RuntimeError("injected storage failure")
        return copy(tensor)
    monkeypatch.setattr(store, "_copy_to_device", injected)
    with pytest.raises(RuntimeError, match="injected"):
        store.create_capture_bank("s", [("a", None, torch.zeros(1), False),
                                        ("b", None, torch.ones(1), False)])
    assert not store.has_session_entries("s")


def test_wire_conditions_reject_ambiguous_writes(monkeypatch):
    server = _server(monkeypatch)
    check = lambda d: server._v1_activation_directive_error({"_execution_phase": "prefill", "_kv_probe": True}, d, "s")
    assert check(captures(-1)) is None
    assert check(captures(0))
    assert check(captures(False))
    assert check({"patch": [{"session_id": "s", "module": "0", "value": "v", "expected_version": 0}]})


class SkipsSecondLayer(torch.nn.Sequential):
    def forward(self, value):
        return self[0](value)


def test_conditional_bank_refuses_a_layer_that_never_ran():
    store = PersistentStateStore(device="cpu")
    model = SkipsSecondLayer(torch.nn.Identity(), torch.nn.Identity())
    with pytest.raises(ActivationDirectiveError, match="did not run"):
        with ActivationSession(model, captures(-1), store=store):
            model(torch.zeros(1, 2, 4))
    assert not store.has_session_entries("s")


def test_whole_value_uses_snapshot_at_the_hook():
    store = PersistentStateStore(device="cpu")
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.ReLU(inplace=True))
    with ActivationSession(model, captures(-1), store=store):
        model(torch.tensor([[[-1.]]]))
    assert store.read(state_id="row0", session_id="s").item() == -1
    assert store.read(state_id="row1", session_id="s").item() == 0


def test_bank_releases_registered_refs_on_late_rejection(monkeypatch):
    import time
    from tests.request_lifetime_harness import build_harness
    from djinn.server.persistent_state_store import StateOwnershipViolation

    harness = build_harness(monkeypatch)
    store = PersistentStateStore(device="cpu", session_manager=harness.manager)
    hold = harness.manager.admit_request("s", 1, "capture", time.monotonic() + 30)
    hold.grant_started()
    original = harness.manager.register_ref

    def reject_second(sid, key, *args, **kwargs):
        return False if key == "row1" else original(sid, key, *args, **kwargs)

    monkeypatch.setattr(harness.manager, "register_ref", reject_second)
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    try:
        with pytest.raises(StateOwnershipViolation), store.request_scope(hold):
            with ActivationSession(model, captures(-1), store=store):
                model(torch.zeros(1, 2, 4))
        assert not store.has_session_entries("s")
        assert not hold.lease.refs and not hold.lease.reference_count
    finally:
        hold.release()
        harness.shutdown()


def test_public_epoch_patch_leaves_notebook_kv_unchanged(monkeypatch, model):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import djinn
    from djinn.core.enhanced_model_manager import EnhancedModelManager
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as codec
    from djinn.frontend.core.model_loader_interceptor import DjinnModelWrapper

    harness, caches, _ = _handler(monkeypatch, model)
    store = PersistentStateStore(device="cpu", session_manager=harness.manager)
    monkeypatch.setattr("djinn.server.persistent_state_store.get_persistent_state_store", lambda: store)
    monkeypatch.setattr("djinn.core.persistent_state._require_coordinator", Mock())
    monkeypatch.setattr("djinn.core.session_lease.get_session_lease_renewer", Mock())
    phases = []

    async def execute_remote_model(*, fingerprint, inputs, semantic_hints, **_kwargs):
        frame = codec.serialize_execute_request(fingerprint, inputs, extra_metadata=semantic_hints)
        fp, inputs, _, extras = codec.deserialize_execute_request(frame)
        body = {"fingerprint": fp, "inputs": inputs, "_binary_protocol": True}
        harness.server._normalize_qos_metadata(body, extras)
        harness.server._attach_stage_metadata(body, extras)
        phases.append(body.get("_execution_phase"))
        response = await harness.server._handle_execute_model(body)
        assert response["status"] == "success", response
        return _logits(response), response["metrics"]

    manager = EnhancedModelManager(coordinator=SimpleNamespace(execute_remote_model=execute_remote_model))
    fingerprint, _ = manager._compute_fingerprint(model, model_id="notebook")
    manager.registered_models[fingerprint] = {}
    monkeypatch.setattr("djinn.core.enhanced_model_manager.get_model_manager", lambda: manager)
    notebook = DjinnModelWrapper(model, "notebook")
    try:
        with djinn.session(session_id="s", epoch=1):
            notebook(torch.tensor([[1, 2, 3]]))
            session = caches._sessions["s"]
            old_cache, old_tokens, version = session.kv_cache, session.token_ids.clone(), session.content_version
            source, target = torch.tensor([[7, 5]]), torch.tensor([[4, 5]])
            with torch.no_grad():
                baseline = model(input_ids=target).logits
            with djinn.capture_activation(notebook, "transformer.h.0") as donor:
                clean = notebook(source).logits
            with djinn.patch_activation(notebook, "transformer.h.0", donor):
                patched = notebook(target).logits
            torch.testing.assert_close(patched, clean, rtol=0, atol=0)
            assert not torch.equal(patched, baseline)
            assert session.kv_cache is old_cache and session.content_version == version
            assert torch.equal(session.token_ids, old_tokens)
            assert phases == ["prefill", None, None]
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_stale_capture_preserves_newer_logits_through_v1(monkeypatch, model):
    import djinn.server.persistent_state_store as stores
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as codec

    harness, caches, request = _handler(monkeypatch, model)
    store = PersistentStateStore(device="cpu", session_manager=harness.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)

    def encoded(ids, directives):
        return codec.serialize_execute_request("fp", {"input_ids": torch.tensor([ids])}, extra_metadata={
            "session_id": "s", "epoch": 1, "execution_phase": "prefill", "kv_probe": True,
            "activation_directives": directives})

    async def submit(body):
        _, inputs, _, extras = codec.deserialize_execute_request(body)
        return await request("s", inputs["input_ids"][0].tolist(), probe=extras["kv_probe"],
                             _activation_directives=extras["activation_directives"])

    bank = captures(-1)
    for i, item in enumerate(bank["capture"]):
        item.update(module=f"transformer.h.{i}", positions=[0])
    a = encoded([4, 5], bank)
    patch = lambda version: encoded([6, 5], {"patch": [dict(bank["capture"][0], expected_version=version)]})
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        before = caches._sessions["s"].content_version
        created = await submit(a)
        assert [row["version"] for row in created["metrics"]["activation_captures"]] == [0, 0]
        logits_a = _logits(await submit(patch(0)))
        assert store.park_session("s")["moved_states"] == 2
        b = encoded([7, 5], {"capture": [dict(bank["capture"][0], expected_version=0)]})
        assert (await submit(b))["metrics"]["activation_captures"][0]["version"] == 1
        patched = await submit(patch(1))
        assert patched["metrics"]["activation_reads"] == [{"state_id": "row0", "version": 1}]
        logits_b = _logits(patched)
        assert not torch.equal(logits_b, logits_a)
        assert (await submit(patch(0)))["code"] == "STATE_VERSION_CONFLICT"
        result = await submit(a)
        assert result["status"] == "error" and result["code"] == "STATE_VERSION_CONFLICT"
        assert result["metrics"]["expected_version"] == -1
        assert result["metrics"]["actual_version"] == 1
        assert torch.equal(_logits(await submit(patch(1))), logits_b)
        assert caches._sessions["s"].content_version == before
    finally:
        harness.shutdown()
