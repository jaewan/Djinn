"""CPU-only service control, ownership-ledger and raw-frame controls."""
import asyncio
import copy
import json
from threading import Lock
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from . import protocol as p, service as s
from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.test_protocol import scope_fixture as old_scope


def scope_fixture(tmp_path, mode="copy_back"):
    control = old_scope(tmp_path)
    links = {}
    for stage, count in (("control12", 42), ("full200pilot", 418)):
        expected = {**p.switching.fixed_fields(stage), **{key: control[key] for key in
            ("models", "asset_receipt_sha256", "accepted_qualification")}}
        links[stage] = dict(directory=str(tmp_path / stage), stage=stage,
            manifest_sha256="c" * 64, reduction_sha256="d" * 64,
            scope_sha256=p.fingerprint(expected), qualified_checks=count)
    return p.make_scope(control, links, mode)


def tensor_row(name="w", storage=10, size=16):
    return dict(name=name, storage_id=storage, storage_bytes=size, logical_bytes=size,
        device="cpu", pinned=True, shape=[size // 2], dtype="torch.float16", stride=[1],
        storage_offset=0, alias_group=0, object_alias_group=0, parameter_identity=100)


def inventory_fixture():
    return dict(schema="r9ak-retirement-images/1", mode="copy_back", provider_identity="test-provider",
        released=False, poisoned=False, images=[dict(fingerprint="a", tensors=[tensor_row()],
        logical_parameter_bytes=16, unique_storage_bytes=16)], logical_parameter_bytes=16,
        unique_storage_bytes=16, image_view_count=1)


def observation_fixture(*, active=False, forward_count=0):
    row = tensor_row()
    model_row = dict(name="w", storage=row["storage_id"], storage_bytes=16,
        device="cuda:0" if active else "cpu", pinned=False if active else True)
    reg = dict(streamed_bytes=0, streaming_slot_count=0, host_weights=[], block_host_buffers=[])
    return dict(forward_count=forward_count, registrations={"a": reg} if active else {},
        cached_fingerprints=["a"] if active else [], retired_fingerprints=[] if active else ["a"],
        models={"a": dict(parameters=[model_row], buffers=[dict(name="b", storage=20,
            storage_bytes=8, device="cpu", pinned=False)])})


@pytest.mark.parametrize("active", [False, True])
def test_union_includes_hidden_active_image_without_double_counting_retired_alias(active):
    result = s.owner_union(observation_fixture(active=active), inventory_fixture())
    assert result["unique_storage_bytes"] == 24
    assert result["image_unique_storage_bytes"] == result["known_pinned_storage_bytes"] == 16
    assert result["all_process_cuda_pinned_bytes"] is None
    image = next(row for row in result["storages"] if row["storage_id"] == 10)
    assert len(image["owners"]) == (1 if active else 2)


@pytest.mark.parametrize("fault", ["unpinned", "gpu_alias", "unknown_pinning", "alias_size", "streamed", "hidden_backing"])
def test_union_refuses_invalid_or_unsupported_storage(fault):
    snapshot, inventory = observation_fixture(active=fault in {"streamed", "hidden_backing"}), inventory_fixture()
    if fault == "unpinned": inventory["images"][0]["tensors"][0]["pinned"] = False
    elif fault == "gpu_alias": inventory["images"][0]["tensors"][0]["device"] = "cuda:0"
    elif fault == "unknown_pinning": inventory["images"][0]["tensors"][0]["pinned"] = None
    elif fault == "alias_size": snapshot["models"]["a"]["parameters"][0]["storage_bytes"] += 2
    elif fault == "streamed": snapshot["registrations"]["a"]["streamed_bytes"] = 2
    elif fault == "hidden_backing": snapshot["registrations"]["a"]["host_weights"] = [dict(device="cpu")]
    with pytest.raises(ValueError):
        s.owner_union(snapshot, inventory)


class FakeImages:
    """Small metadata fixture, never presented as physical pinning evidence."""
    def __init__(self):
        self.calls = []
        self.provider = None
    def capture_retired_image(self, cache, fp, **kwargs):
        assert not cache.lock.locked(), "capture API must acquire the non-reentrant cache lock itself"
        assert fp not in cache.models and fp in cache._retired_ring_models
        self.calls.append(("capture", fp, kwargs))
        row = dict(fingerprint=fp, model_identity=id(cache._retired_ring_models[fp]),
            revision=kwargs["revision"], generation=kwargs["generation"],
            tensors=[tensor_row(storage=10 + len(self.calls) * 100)],
            logical_parameter_bytes=16, unique_storage_bytes=16)
        return SimpleNamespace(inventory=lambda: copy.deepcopy(row))
    def install_provider(self, cache, images, *, mode):
        assert not cache.lock.locked(), "install API must acquire the non-reentrant cache lock itself"
        assert not cache.models and len(images) == 3
        self.calls.append(("install", mode))
        api = self
        class Provider:
            identity = "test-provider"
            released = False
            events = []
            phase = 0
            def inventory(self):
                rows = [] if self.released else [image.inventory() for image in images]
                return dict(schema="r9ak-retirement-images/1", mode=self.mode,
                    provider_identity=self.identity, released=self.released, poisoned=False,
                    images=rows, logical_parameter_bytes=16 * len(rows), unique_storage_bytes=16 * len(rows),
                    image_view_count=len(rows))
            def assert_integrity(self):
                self.phase += 1
                api.calls.append(("integrity", self.phase))
                return dict(verified=True, phase="initial" if self.phase == 1 else "verification")
            def release(self):
                assert self.phase == 2 and not cache.models
                self.released = True
                api.calls.append(("release",))
                return dict(released=True, owned_views_before=3, weakref_views_alive_after=0,
                    remaining_image_storage_bytes=0)
        self.provider = Provider()
        self.provider.mode = mode
        return self.provider


def probe_fixture(mode="copy_back"):
    spec = dict(retirement_mode=mode, trace=["a", "b", "a"],
        models={key: dict(model_id=key, revision=key * 40) for key in "abc"})
    cache = SimpleNamespace(models={}, _retired_ring_models={}, lock=Lock())
    api, calls = FakeImages(), []
    probe = s.RetirementProbe(spec, api)
    def retire(cache, fp):
        calls.append(("retire", fp, probe.provider is None))
        cache._retired_ring_models[fp] = cache.models.pop(fp)
        return dict(retired=True)
    for key in "abc":
        cache.models[key] = SimpleNamespace(config=SimpleNamespace(_name_or_path=key, _commit_hash=key * 40))
        probe.lifecycle(retire, "retire", cache, key)
    return spec, cache, api, probe, calls


@pytest.mark.parametrize("mode", ["copy_back", "reuse_image"])
def test_three_unmodified_setup_retirements_then_one_mode_install_and_integrity(mode):
    spec, cache, api, probe, calls = probe_fixture(mode)
    assert calls == [("retire", key, True) for key in "abc"]
    assert [row[0] for row in api.calls] == ["capture", "capture", "capture", "install", "integrity"]
    assert api.calls[-2] == ("install", mode)
    assert all(row["success"] and row["phase"] == "setup" for row in probe.events)
    for row in probe.events:
        assert row["start_ns"] <= row["operation_end_ns"] <= row["image_capture_start_ns"] <= row["image_capture_end_ns"] <= row["end_ns"]
    assert probe.initial_integrity["verified"]


def test_initial_failure_preserves_event_and_never_installs_provider():
    spec = dict(retirement_mode="copy_back", trace=["a"], models={"a": dict(model_id="a", revision="a" * 40)})
    cache = SimpleNamespace(models={"a": SimpleNamespace(config=SimpleNamespace(_name_or_path="a", _commit_hash="a" * 40))},
        _retired_ring_models={})
    api, calls = FakeImages(), []
    probe = s.RetirementProbe(spec, api)
    def fail(cache, fp):
        calls.append(fp)
        raise RuntimeError("preparation failed")
    with pytest.raises(RuntimeError, match="preparation"):
        probe.lifecycle(fail, "retire", cache, "a")
    assert calls == ["a"] and not api.calls and not probe.images and probe.provider is None
    assert probe.events[0]["success"] is False and "preparation" in probe.events[0]["error"]


def test_forward_refuses_wrong_owner_or_unselected_sequence_and_counts_real_calls():
    spec, cache, api, probe, calls = probe_fixture()
    executed = []
    async def method(executor, model, inputs, **kwargs):
        executed.append(kwargs["session_id"])
        return "output"
    model = cache._retired_ring_models["a"]
    with pytest.raises(RuntimeError, match="owner"):
        asyncio.run(probe.executed(method, None, model, {}, session_id="wrong"))
    assert not executed and probe.forward_count == 0
    assert asyncio.run(probe.executed(method, None, model, {}, session_id="r9ab-000-a")) == "output"
    assert probe.forward_count == 1 and executed == ["r9ab-000-a"]
    with pytest.raises(RuntimeError, match="model"):
        asyncio.run(probe.executed(method, None, model, {}, session_id="r9ab-001-b"))


def test_terminal_integrity_once_outside_request_then_image_refs_release():
    spec, cache, api, probe, calls = probe_fixture()
    probe.forward_count = len(spec["trace"])
    snapshot = dict(forward_count=3, registrations={}, cached_fingerprints=[], models={})
    row = probe.observe(snapshot)["retirement_images"]
    assert api.calls[-2:] == [("integrity", 2), ("release",)]
    assert row["inventory"]["released"] and row["inventory"]["unique_storage_bytes"] == 0
    assert row["owner_union"]["image_unique_storage_bytes"] == 48
    assert row["release"]["weakref_views_alive_after"] == 0
    assert row["ownership_before_final_release"]["unique_storage_bytes"] == 48
    probe.observe(snapshot)
    assert api.calls[-2:] == [("integrity", 2), ("release",)]
    assert probe.artifact(restored=True, failure=None)["completed"]
    assert not probe.artifact(restored=False, failure=None)["completed"]


def test_missing_forward_or_live_model_blocks_release():
    spec, cache, api, probe, calls = probe_fixture()
    with pytest.raises(RuntimeError, match="counts"):
        probe.observe(dict(forward_count=1, registrations={}, cached_fingerprints=[]))
    probe.forward_count = len(spec["trace"])
    with pytest.raises(RuntimeError, match="detachment"):
        probe.observe(dict(forward_count=3, registrations={}, cached_fingerprints=["a"]))
    assert probe.release is None


def test_failed_forward_is_not_counted_as_completed():
    spec, cache, api, probe, calls = probe_fixture()
    async def failure(*args, **kwargs):
        raise RuntimeError("forward failed")
    with pytest.raises(RuntimeError, match="forward failed"):
        asyncio.run(probe.executed(failure, None, cache._retired_ring_models["a"], {}, session_id="r9ab-000-a"))
    assert probe.forward_count == 0
    assert not probe.artifact(restored=True, failure=None)["completed"]


def test_owner_or_revision_change_refuses_before_calling_retirement():
    spec, cache, api, probe, calls = probe_fixture()
    invoked = []
    method = lambda *args: invoked.append(args)
    cache._retired_ring_models["a"].config._commit_hash = "d" * 40
    with pytest.raises(RuntimeError, match="outside"):
        probe.lifecycle(method, "reactivate", cache, "a")
    foreign = SimpleNamespace(models={}, _retired_ring_models=cache._retired_ring_models)
    with pytest.raises(RuntimeError, match="owner"):
        probe.lifecycle(method, "reactivate", foreign, "a")
    assert not invoked


def test_observer_adds_metadata_without_mutating_copy_prefix_or_failed_frames():
    sent = []
    raw = SimpleNamespace(send=sent.append)
    probe = SimpleNamespace(observe=lambda row: {**row, "retirement_images": {"mode": "copy_back"}})
    wrapper = s.ObservingConnection(raw, probe)
    prefix = {"schema": "delta", "count": 2}
    original = dict(ok=True, result=dict(copy_events=prefix, models={}))
    wrapper.send(original)
    assert "retirement_images" not in original["result"]
    assert sent[0]["result"]["copy_events"] is prefix
    error = dict(ok=False, error="refused")
    wrapper.send(error)
    assert sent[1] is error


def test_real_original_wire_saved_only_at_postclose_encode_and_wrappers_restore(tmp_path, monkeypatch):
    import torch
    from djinn.core import enhanced_model_manager as managers
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    from djinn.wire.transport.protocol import MessageType
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    tensor = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32)
    payload = Codec.serialize_execute_response(tensor, {"session_id": "owner"})
    async def sender(*args, **kwargs):
        return MessageType.EXECUTE_MODEL, payload
    coordinator = SimpleNamespace(_send_tcp_request=sender)
    monkeypatch.setattr(managers, "get_model_manager", lambda: SimpleNamespace(coordinator=coordinator))
    before = managers.get_model_manager, public._encode_complete
    with s.raw_responses(tmp_path):
        manager = managers.get_model_manager()
        kind, raw = asyncio.run(manager.coordinator._send_tcp_request(None, MessageType.EXECUTE_MODEL, b"request"))
        assert not list(tmp_path.glob("*.wire")), "wire capture must remain outside the measured send call"
        value, metrics, status, message = Codec.deserialize_execute_response(raw)
        encoded = public._encode_complete(dict(message_type=int(kind), result=value,
            metrics=metrics, status=status, message=message), tmp_path, "wire_000")
        receipt = encoded["raw_wire_receipt"]
        assert (tmp_path / receipt["file"]).read_bytes() == payload
        assert torch.equal(torch.load(tmp_path / encoded["result"]["tensor_file"], weights_only=True), tensor)
        decoded = Codec.deserialize_execute_response((tmp_path / receipt["file"]).read_bytes())[0]
        assert torch.equal(decoded, tensor)
    assert before == (managers.get_model_manager, public._encode_complete)
    assert coordinator._send_tcp_request is sender
    report = p.read(tmp_path / "raw_response_capture.json")
    assert report["pending_responses"] == 0 and report["adapters_restored"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "serialization"])
def test_raw_capture_failure_restores_coordinator_and_preserves_failure(tmp_path, monkeypatch, fault):
    from djinn.core import enhanced_model_manager as managers
    from djinn.wire.transport.protocol import MessageType
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    async def sender(*args, **kwargs):
        return MessageType.EXECUTE_MODEL, b"complete"
    coordinator = SimpleNamespace(_send_tcp_request=sender)
    monkeypatch.setattr(managers, "get_model_manager", lambda: SimpleNamespace(coordinator=coordinator))
    before = public._encode_complete
    with pytest.raises((RuntimeError, TypeError)):
        with s.raw_responses(tmp_path):
            manager = managers.get_model_manager()
            if fault != "missing":
                asyncio.run(manager.coordinator._send_tcp_request(None, MessageType.EXECUTE_MODEL, b"request"))
            if fault == "duplicate":
                asyncio.run(manager.coordinator._send_tcp_request(None, MessageType.EXECUTE_MODEL, b"request"))
            else:
                public._encode_complete(dict(message_type=int(MessageType.EXECUTE_MODEL),
                    result=object() if fault == "serialization" else None), tmp_path, "wire_000")
    assert coordinator._send_tcp_request is sender and public._encode_complete is before
    assert p.read(tmp_path / "raw_response_capture.json")["failure"]


def test_source_closure_includes_provider_and_runtime_but_not_reader():
    files = {str(path.relative_to(s.REPO)) for path in s.source_files()}
    prefix = "OSDI_Evaluation/resubmission_replay/campaign_readiness/"
    assert {prefix + path for path in ("guard.py", "retirement/protocol.py", "retirement/service.py",
        "retirement/images.py", "RETIREMENT_WORK_ORDER_R9AK_20260910.md")} <= files
    assert "djinn/backend/runtime/weight_hooks.py" in files
    assert not any(name.endswith("retirement/reduce.py") or name.endswith("retirement/test_reduce.py") for name in files)


def test_run_restores_all_selection_bindings_even_when_inherited_acquisition_fails(tmp_path, monkeypatch):
    original = s.previous.p, s.previous.MODULE, s.previous.source_files
    def fail(*args):
        assert s.previous.p is p and s.previous.MODULE == s.MODULE
        assert s.previous.source_files is s.source_files
        raise RuntimeError("inherited failed")
    monkeypatch.setattr(s.previous, "run", fail)
    with pytest.raises(RuntimeError, match="inherited failed"):
        s.run("baseline", tmp_path, tmp_path / "scope")
    assert original == (s.previous.p, s.previous.MODULE, s.previous.source_files)


def test_guard_refusal_before_capture(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p, "load_scope", lambda *args, **kwargs: spec)
    monkeypatch.delenv("R9AI_GUARD", raising=False)
    with patch.object(s.previous.inherited, "capture_sources") as capture:
        with pytest.raises(RuntimeError, match="guard"):
            s.run("reference", tmp_path / "capture", tmp_path / "scope")
    capture.assert_not_called()


def test_outer_worker_adapters_restore_even_on_startup_failure(tmp_path, monkeypatch):
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import ModelCacheV23
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    spec = scope_fixture(tmp_path)
    (tmp_path / "protocol.json").write_text(json.dumps(spec))
    originals = (ModelCacheV23.retire_ring_model, ModelCacheV23.reactivate_ring_model,
        HybridExecutor.execute_with_lazy_outputs, public.Listener)
    async def failed(role, out):
        assert role == "worker"
        assert ModelCacheV23.retire_ring_model is not originals[0]
        # Emulate an inherited startup path that failed before its own finally.
        ModelCacheV23.retire_ring_model = lambda *args: "leaked wrapper"
        public.Listener = lambda *args: None
        raise RuntimeError("startup failure")
    monkeypatch.setattr(s.previous.inherited, "assert_guard", lambda spec: None)
    monkeypatch.setattr(s.previous, "child", failed)
    with pytest.raises(RuntimeError, match="startup failure"):
        asyncio.run(s.child("worker", tmp_path))
    assert originals == (ModelCacheV23.retire_ring_model, ModelCacheV23.reactivate_ring_model,
        HybridExecutor.execute_with_lazy_outputs, public.Listener)
    record = p.read(tmp_path / "retirement_images.json")
    assert record["adapters_restored"] is True and record["completed"] is False
    assert "startup failure" in record["failure"]


def test_dry_run_explicitly_never_runs_gpu(tmp_path, capsys):
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(scope_fixture(tmp_path, "reuse_image")))
    assert s.main(["dry-run", "--scope", str(path), "--out", str(tmp_path / "capture")]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["gpu_executed"] is False and row["mode"] == "reuse_image" and row["requests"] == 12
    assert not (tmp_path / "capture").exists()
