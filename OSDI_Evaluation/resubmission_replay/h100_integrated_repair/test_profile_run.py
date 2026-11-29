"""Preparation/launch refusal tests with no model/network/GPU admission."""
from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path
import pytest

from . import profile_run as run, profile_audit as audit
from .test_profile_audit import baseline_fixture


def test_receipts_enabled_refuses_before_source_or_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("DJINN_TRAFFIC_RECEIPTS_PATH", "/fixture/receipts")
    monkeypatch.setattr(run.subprocess, "run", lambda *a,**k: pytest.fail("must refuse before subprocess"))
    with pytest.raises(RuntimeError, match="receipts disabled"):
        run.acquire({}, tmp_path/"unused")
    assert not (tmp_path/"unused").exists()


def test_dirty_source_refuses_before_admission_or_capture(tmp_path, monkeypatch):
    monkeypatch.delenv("DJINN_TRAFFIC_RECEIPTS_PATH", raising=False)
    calls = []
    def git(*args, **kwargs):
        calls.append(args[0])
        return SimpleNamespace(stdout=" M djinn/core/coordinator.py\n")
    monkeypatch.setattr(run.subprocess, "run", git)
    monkeypatch.setattr(run, "admission", lambda *a: pytest.fail("dirty source reached admission"))
    with pytest.raises(RuntimeError, match="clean committed"):
        run.acquire({}, tmp_path/"unused")
    assert calls == [["git", "status", "--porcelain", "--untracked-files=all"]]
    assert not (tmp_path/"unused").exists()


def test_acquisition_validator_refuses_small_synthetic_fixture():
    with pytest.raises(ValueError, match="actual13B"):
        run.validate(baseline_fixture()[0]["diagnostic_spec"])


@pytest.mark.parametrize("change", [None, "wrong_module", "foreign", "missing_worker", "cleanup", "mig", "wrong_group"])
def test_new_guard_complete_custody_and_refusals(tmp_path, change):
    report = baseline_fixture()[0]
    scope = tmp_path/"prospective.json"
    scope.write_text(json.dumps(report["diagnostic_spec"]))
    root = tmp_path/"capture"; root.mkdir()
    copied = root/"scope-copy.json"; copied.write_bytes(scope.read_bytes())
    command = ["/fixture/python", "-B", "-m", audit.MODULE, "--spec", str(scope), "--out", str(root), "--i-have-gpu-approval"]
    gpu = dict(uuid="GPU-fixture", name="NVIDIA H100", driver="fixture", memory_total_mib=81920, mig="Disabled")
    status = dict(command=command, exclusive_host=True, returncode=0, failure=None, final_gpu_census=[], elapsed_s=10,
                  initial_device=gpu, final_device=deepcopy(gpu), group_cleanup=dict(created_pgid=100, cleanup_complete=True,
                  active_remaining=[]), peer_termination_attempts=0, lock_dir="/fixture/locks", hf_hub_cache="/fixture/cache",
                  lock_names=["host-performance.lock", "gpu0.lock", "GPU-fixture.lock"], timeout_s=300)
    census = dict(elapsed_s=5, processes=[dict(pid=123)], foreign=[])
    source = dict(environment=dict(python_executable=command[0]), invocation=["module.py",*command[4:]],
                  files=[dict(original=str(scope), file=copied.name)])
    if change == "wrong_module": command[3] = "old.unqualified.run"
    elif change == "foreign": census["foreign"] = [dict(pid=999)]
    elif change == "missing_worker": census["processes"] = []
    elif change == "cleanup": status["group_cleanup"]["active_remaining"] = [100]
    elif change == "mig": status["final_device"]["mig"] = "Enabled"
    elif change == "wrong_group": status["group_cleanup"]["created_pgid"] = 999
    path = tmp_path/"guard.status.json"
    path.write_text(json.dumps(status))
    path.with_name("guard.census.jsonl").write_text(json.dumps(census)+"\n")
    operation = lambda: audit.guard_custody(path,root,report,source,dict(capture=str(root),parent_pid=100),123)
    if change is None:
        assert operation()["samples"] == 1
    else:
        with pytest.raises(ValueError): operation()


def test_prelaunch_diagnostic_reference_must_equal_ag_identity(monkeypatch):
    # Isolate the cross-layer binding: normal AG validation has separate
    # existing controls; this fixture does not grant model/GPU admission.
    spec=deepcopy(baseline_fixture()[0]["diagnostic_spec"])
    spec["ag_spec"]["base_scope"]["profile"]="actual13b"
    monkeypatch.setattr(run.ag_protocol,"validate",lambda value:value)
    assert run.validate(spec) is spec
    spec["reference_manifest_sha256"]="f"*64
    with pytest.raises(ValueError,match="reference identities differ"):
        run.validate(spec)


def test_prelaunch_requires_independently_accepted_native_audit(tmp_path,monkeypatch):
    spec=deepcopy(baseline_fixture()[0]["diagnostic_spec"])
    qualify=tmp_path/"qualify";accepted=tmp_path/"accepted";native=tmp_path/"native"
    for path in (qualify,accepted,native):
        path.mkdir();(path/"manifest.json").write_text("{}")
    spec.update(qualification_capture=str(qualify),qualification_audit=str(accepted),reference_capture=str(native))
    for key,path in (("qualification_manifest_sha256",qualify),("qualification_audit_manifest_sha256",accepted),
                     ("reference_manifest_sha256",native)):
        spec[key]=run.ag_protocol.digest(path/"manifest.json")
    qualifying=deepcopy(spec["ag_spec"]);qualifying.update(mode="qualify",warmup_cuts=[])
    (qualify/"report.json").write_text(json.dumps(dict(completed=True,arm=spec["arm"],spec=qualifying)))
    (accepted/"completion.json").write_text(json.dumps(dict(accepted=True,arm=spec["arm"],mode="qualify",
        capture=str(qualify),capture_manifest_sha256=spec["qualification_manifest_sha256"])))
    (accepted/"reduction.json").write_text(json.dumps(dict(accepted=True,capture_custody_qualified=True,checks=[dict(passed=True)])))
    monkeypatch.setattr(run,"validate",lambda value:value)
    monkeypatch.setattr(run.evidence,"verify",lambda path:{})
    calls=[]
    def reject(value):
        calls.append(value)
        raise ValueError("native full matrix not qualified")
    monkeypatch.setattr(audit,"reference_binding",reject)
    with pytest.raises(ValueError,match="native full matrix not qualified"):
        run.admission(spec)
    assert calls == [spec["ag_spec"]]
    assert not (qualify/"source_manifest.json").exists()  # refused before source/launch work
