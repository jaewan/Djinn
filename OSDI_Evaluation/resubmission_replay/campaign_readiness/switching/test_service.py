"""Control-flow and restoration tests; no GPU or checkpoint loads."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from . import protocol as p, service as s
from .test_protocol import scope_fixture


def test_guard_required_before_source_capture(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p, "load_scope", lambda *args, **kwargs: spec)
    monkeypatch.delenv("R9AI_GUARD", raising=False)
    with patch.object(s.inherited, "capture_sources") as capture:
        with pytest.raises(RuntimeError, match="guard"):
            s.run("reference", tmp_path / "out", tmp_path / "scope")
    capture.assert_not_called()


@pytest.mark.parametrize("failure", [False, True])
def test_profile_restores_and_rejects_changed_scope(tmp_path, failure):
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    from OSDI_Evaluation.resubmission_replay.switching_pilot import pilot
    spec = scope_fixture(tmp_path)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(spec))
    original = (public.PORTS, public.load_protocol, pilot.scope.load_protocol, pilot.scope.protocol, pilot.scope.SCHEMA)
    boundary = None
    try:
        with s.configured(spec) as boundary:
            assert public.load_protocol(path) == spec
            assert pilot.scope.protocol() == spec and pilot.scope.SCHEMA == p.SCHEMA
            path.write_text("{}")
            with pytest.raises(ValueError, match="changed"):
                public.load_protocol(path)
            if failure:
                raise RuntimeError("injected")
    except RuntimeError:
        assert failure
    assert original == (public.PORTS, public.load_protocol, pilot.scope.load_protocol, pilot.scope.protocol, pilot.scope.SCHEMA)
    assert boundary == {"restored": True, "checked_bindings": 5}


def test_runtime_wrappers_restore_after_worker_startup_error():
    import torch
    from djinn.server.server import DjinnServer
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import ModelCacheV23
    objects = [(torch.Tensor, "copy_"), (torch.Tensor, "to"), (DjinnServer, "_load_registration_model_sync"),
               (HybridExecutor, "execute_with_lazy_outputs"), (ModelCacheV23, "retire_ring_model"),
               (ModelCacheV23, "reactivate_ring_model")]
    saved = [getattr(obj, name) for obj, name in objects]
    with pytest.raises(RuntimeError, match="startup"):
        with s.runtime_restoration("worker") as boundary:
            for obj, name in objects:
                setattr(obj, name, lambda: None)
            raise RuntimeError("startup")
    assert saved == [getattr(obj, name) for obj, name in objects]
    assert boundary == {"restored": True, "checked_bindings": 6}


def test_client_send_restored_after_serialization_failure(monkeypatch):
    from djinn.core import enhanced_model_manager as managers
    old = lambda: None
    coordinator = SimpleNamespace(_send_tcp_request=old)
    monkeypatch.setattr(managers, "get_model_manager", lambda: SimpleNamespace(coordinator=coordinator))
    saved = managers.get_model_manager
    with pytest.raises(OSError):
        with s.runtime_restoration("client") as boundary:
            assert managers.get_model_manager().coordinator is coordinator
            coordinator._send_tcp_request = lambda: "intercepted"
            raise OSError("disk full")
    assert managers.get_model_manager is saved and coordinator._send_tcp_request is old
    assert boundary["restored"] is True and boundary["checked_bindings"] == 2


def test_baseline_image_wrapper_restores_and_records_failed_release(tmp_path, monkeypatch):
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    original_activate = baseline.HostImage.activate
    def failed(image):
        raise RuntimeError("release failed")
    monkeypatch.setattr(baseline.HostImage, "retire", failed)
    fake = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_name_or_path="model", _commit_hash="a" * 40)),
                           resident=True, weight_bytes=32, buffer_bytes=4)
    with pytest.raises(RuntimeError):
        with s.baseline_lifecycle(tmp_path):
            baseline.HostImage.retire(fake)
    assert baseline.HostImage.activate is original_activate and baseline.HostImage.retire is failed
    record = p.read(tmp_path / "baseline_lifecycle.json")
    assert record["adapters_restored"] is True
    assert record["events"][0]["success"] is False and record["events"][0]["action"] == "retire"


def test_execution_closure_includes_new_lane_and_guard_excludes_other_lane():
    files = {str(path.relative_to(s.REPO)) for path in s.source_files()}
    base = "OSDI_Evaluation/resubmission_replay/campaign_readiness/"
    assert {base + name for name in ("__init__.py", "guard.py", "switching/protocol.py", "switching/service.py")} <= files
    assert not any(name.startswith(base + "forward/") or name.endswith("switching/reduce.py") for name in files)
    assert s.REPO == Path(__file__).resolve().parents[4]


def test_run_adapters_restore_after_inherited_error(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p, "load_scope", lambda *args, **kwargs: spec)
    monkeypatch.setenv("R9AI_GUARD", p.fingerprint(spec))
    monkeypatch.setenv("HF_HUB_CACHE", p.cache_root(spec))
    monkeypatch.setattr(s.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * p.GIB))
    original = (s.inherited.p, s.inherited.MODULE, s.inherited.source_files, s.inherited._public_children)
    def failed(*args):
        assert s.inherited.p is p and s.inherited.MODULE == s.MODULE
        raise RuntimeError("inherited error")
    monkeypatch.setattr(s.inherited, "run", failed)
    with pytest.raises(RuntimeError, match="inherited error"):
        s.run("reference", tmp_path / "out", tmp_path / "scope")
    assert original == (s.inherited.p, s.inherited.MODULE, s.inherited.source_files, s.inherited._public_children)


def test_declared_disk_floor_refuses_before_capture(tmp_path, monkeypatch):
    spec = scope_fixture(tmp_path)
    monkeypatch.setattr(p, "load_scope", lambda *args, **kwargs: spec)
    monkeypatch.setenv("R9AI_GUARD", p.fingerprint(spec))
    monkeypatch.setenv("HF_HUB_CACHE", p.cache_root(spec))
    monkeypatch.setattr(s.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="disk"):
        s.run("reference", tmp_path / "out", tmp_path / "scope")
    assert not (tmp_path / "out").exists()


def test_dry_run_never_requires_cuda(tmp_path, capsys):
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(scope_fixture(tmp_path, "full200pilot")))
    assert s.main(["dry-run", "--scope", str(path), "--out", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["requests"] == 200
    assert not (tmp_path / "out").exists()


def test_client_manager_without_coordinator_is_not_changed(monkeypatch):
    from djinn.core import enhanced_model_manager as managers
    monkeypatch.setattr(managers, "get_model_manager", lambda: SimpleNamespace(coordinator=None))
    with s.runtime_restoration("client") as boundary:
        assert managers.get_model_manager().coordinator is None
    assert boundary == {"restored": True, "checked_bindings": 1}


@pytest.mark.parametrize("fault", [None, "client_timeout", "worker_startup"])
def test_public_children_use_finite_budgets_and_preserve_failures(tmp_path, monkeypatch, fault):
    spec = scope_fixture(tmp_path)
    calls, terminated = [], []
    worker = SimpleNamespace(pid=77, returncode=None)
    def wait(timeout):
        calls.append(("wait", timeout))
        worker.returncode = 0
        return 0
    worker.wait = wait
    worker.poll = lambda: worker.returncode
    worker.terminate = lambda: terminated.append(77)
    worker.kill = lambda: terminated.append(77)
    class Socket:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def bind(self, address): pass
    monkeypatch.setattr(s.socket, "socket", Socket)
    def spawn(command, **kwargs):
        calls.append(("worker", command, kwargs))
        if fault == "worker_startup":
            worker.returncode = 2
        else:
            (tmp_path / "ready.json").write_text("{}")
        return worker
    def client(command, **kwargs):
        calls.append(("client", command, kwargs))
        assert kwargs["timeout"] == spec["public_client_timeout_s"]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        if fault == "client_timeout":
            raise s.subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(s.subprocess, "Popen", spawn)
    monkeypatch.setattr(s.subprocess, "run", client)
    if fault:
        with pytest.raises((RuntimeError, s.subprocess.TimeoutExpired)):
            s.public_children(spec, tmp_path)
    else:
        s.public_children(spec, tmp_path)
    row = p.read(tmp_path / "child_lifecycle.json")
    assert row["completed"] is (fault is None)
    assert row["budgets"]["worker_exit_timeout_s"] == 60
    if fault == "client_timeout":
        assert terminated == [77]
    if fault is None:
        assert ("wait", 60) in calls
