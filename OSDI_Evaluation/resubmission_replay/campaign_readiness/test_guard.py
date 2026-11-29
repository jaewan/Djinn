"""Lane/command-binding tests; no GPU, child process or checkpoint loading."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from . import guard as g
from OSDI_Evaluation.resubmission_replay.actual_roster import protocol as old


def fake_lane(tmp_path, monkeypatch, lane="switching", role="reference"):
    spec = {"schema": "test-lane", "profile": "test_a40", "models": {}}
    path = tmp_path / "scope.json"
    path.write_text(json.dumps(spec))
    protocol = SimpleNamespace(load_scope=lambda path: spec, fingerprint=old.fingerprint,
                               file_sha=old.file_sha, cache_root=lambda spec: str(tmp_path))
    imports = []
    def load(name):
        imports.append(name)
        assert name == g.LANES[lane][0] + ".protocol"
        return protocol
    monkeypatch.setattr(g.importlib, "import_module", load)
    command = [sys.executable, "-B", "-m", g.LANES[lane][0] + ".service", role,
               "--scope", str(path), "--out", str(tmp_path / "out"), "--i-have-gpu-approval"]
    return spec, path, command, protocol, imports


@pytest.mark.parametrize("lane,role", [
    ("switching", "reference"), ("switching", "baseline"), ("switching", "public"),
    ("forward", "reference"), ("forward", "native"), ("forward", "public"),
    ("retirement", "reference"), ("retirement", "baseline"), ("retirement", "public"),
])
def test_known_routes_only(tmp_path, monkeypatch, lane, role):
    spec, path, command, protocol, imports = fake_lane(tmp_path, monkeypatch, lane, role)
    previous = (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES)
    actual, binding = g.validate_launch(lane, path, command)
    assert actual == spec and binding["role"] == role and binding["lane"] == lane
    assert binding["guard_adapter"] == g.BASE + ".guard"
    assert imports == [g.LANES[lane][0] + ".protocol"]
    assert (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES) == previous


@pytest.mark.parametrize("index,value", [
    (0, "/bin/sh"), (1, "-c"), (3, g.BASE + ".forward.service"),
    (4, "worker"), (4, "native"), (5, "--other"), (6, "/unrelated/scope.json"),
    (7, "--elsewhere"), (8, "relative-out"), (9, "--unchecked"),
])
def test_mutated_command_refuses_and_restores(tmp_path, monkeypatch, index, value):
    _, path, command, _, _ = fake_lane(tmp_path, monkeypatch)
    command[index] = value
    previous = (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES)
    with pytest.raises(ValueError):
        g.validate_launch("switching", path, command)
    assert (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES) == previous


def test_unknown_lane_never_imports(monkeypatch):
    monkeypatch.setattr(g.importlib, "import_module", lambda name: pytest.fail("unexpected import"))
    with pytest.raises(ValueError, match="unknown"):
        with g.configured("arbitrary.module"):
            pytest.fail("unexpected context")


def test_existing_output_and_extra_flags_refused(tmp_path, monkeypatch):
    _, path, command, _, _ = fake_lane(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        g.validate_launch("switching", path, command + ["--extra"])
    Path(command[8]).mkdir()
    with pytest.raises(ValueError):
        g.validate_launch("switching", path, command)


@pytest.mark.parametrize("failure", [False, True])
def test_execution_uses_original_algorithm_and_restores(tmp_path, monkeypatch, failure):
    spec, path, command, protocol, _ = fake_lane(tmp_path, monkeypatch)
    _, binding = g.validate_launch("switching", path, command)
    previous = (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES)
    seen = []
    def execute(actual, frozen, argv, log_path):
        assert g.inherited.p is protocol
        assert actual == spec and frozen == binding and argv == command
        seen.append(log_path)
        if failure:
            raise RuntimeError("sentinel launch failure")
        return {"returncode": 0, "failure": None}
    monkeypatch.setattr(g.inherited, "execute", execute)
    if failure:
        with pytest.raises(RuntimeError, match="sentinel"):
            g.execute("switching", spec, binding, command, tmp_path / "run.log")
    else:
        assert g.execute("switching", spec, binding, command, tmp_path / "run.log")["returncode"] == 0
    assert seen == [tmp_path / "run.log"]
    assert (g.inherited.p, g.inherited.MODULE, g.inherited.ROLES) == previous


@pytest.mark.parametrize("field", ["scope_sha256", "role", "lane", "guard_adapter", "profile"])
def test_changed_binding_never_executes(tmp_path, monkeypatch, field):
    spec, path, command, _, _ = fake_lane(tmp_path, monkeypatch)
    _, binding = g.validate_launch("switching", path, command)
    binding[field] = "mutated"
    monkeypatch.setattr(g.inherited, "execute", lambda *a: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="binding changed"):
        g.execute("switching", spec, binding, command, tmp_path / "run.log")


@pytest.mark.parametrize("returncode,failure,expected", [(0, None, 0), (3, None, 2), (0, "foreign process", 2)])
def test_main_keeps_all_three_exclusive_locks_and_failure_verdict(
        tmp_path, monkeypatch, returncode, failure, expected):
    _, path, command, _, _ = fake_lane(tmp_path, monkeypatch)
    locked = []
    monkeypatch.setattr(g.fcntl, "flock", lambda file, flags: locked.append((Path(file.name).name, flags)))
    monkeypatch.setattr(g, "execute", lambda *a: {
        "returncode": returncode, "failure": failure, "elapsed_s": 1, "final_own": []})
    assert g.main(["--lane", "switching", "--scope", str(path), "--log", str(tmp_path / "run.log"),
                   "--lock-dir", str(tmp_path / "locks"), "--", *command]) == expected
    assert locked == [(name, g.fcntl.LOCK_EX | g.fcntl.LOCK_NB) for name in
                      ("host-performance.lock", "gpu0.lock", "gpu0-a40.lock")]
