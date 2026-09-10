import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from OSDI_Evaluation.resubmission_fleet.merged_replay.audit import identity_checks, source_bound
from OSDI_Evaluation.resubmission_fleet.merged_replay.audit import canonical_command, HERE


@pytest.mark.parametrize("fault", [None, "entry", "role", "output", "extra"])
def test_selected_command(fault):
    scope = dict(native="/native", oracle="/oracle")
    command = ["/venv/bin/python", "-B", str(HERE / "small.py"), "run", "--out",
        "/capture/acquisition", "--reference", "/native", "--oracle", "/oracle"]
    if fault == "entry": command[2] = "/different.py"
    elif fault == "role": command[3] = "worker"
    elif fault == "output": command[5] = "/other"
    elif fault == "extra": command.append("--skip")
    assert canonical_command(command, Path("/capture"), scope) == (fault is None)


@pytest.mark.parametrize("fault", [None, "native", "oracle", "path", "command", "bounds", "hash", "schema"])
def test_identity_mutations(fault):
    scope = dict(native="/native", oracle="/oracle", native_manifest_sha256="a"*64,
        oracle_manifest_sha256="b"*64, observer_schema="merged-fleet-owned-decoded/1",
        receive_hashing=True, performance_comparison=False)
    inputs = dict(reference="/native", oracle="/oracle", reference_manifest_sha256="a"*64,
        oracle_manifest_sha256="b"*64)
    status = dict(command=["python", "small.py"], bounds=dict(timeout=1500, host_rss_gib=96, min_available_gib=8))
    if fault == "native": inputs["reference_manifest_sha256"] = "c"*64
    elif fault == "oracle": inputs["oracle_manifest_sha256"] = "c"*64
    elif fault == "path": inputs["reference"] = "/other"
    elif fault == "command": status["command"] = ["other"]
    elif fault == "bounds": status["bounds"]["host_rss_gib"] = 200
    elif fault == "hash": scope["receive_hashing"] = False
    elif fault == "schema": scope["observer_schema"] = "legacy"
    assert all(identity_checks(scope, inputs, ["python", "small.py"], status).values()) == (fault is None)


@pytest.mark.parametrize("fault", [None, "live", "copy", "missing", "duplicate", "escape"])
def test_source_mutations(tmp_path, fault):
    root = tmp_path / "capture"; root.mkdir()
    rows = []
    for name in ("observer.py", "small.py", "acquire.py", "audit.py", "owned_capture.py"):
        original = tmp_path / name; original.write_bytes(b"source")
        copied = root / name; copied.write_bytes(b"source")
        rows.append(dict(original=str(original), file=name, sha256=hashlib.sha256(b"source").hexdigest()))
    if fault == "live": (tmp_path / "observer.py").write_bytes(b"drift")
    elif fault == "copy": (root / "observer.py").write_bytes(b"drift")
    elif fault == "missing": rows.pop()
    elif fault == "duplicate": rows.append(rows[0])
    elif fault == "escape": rows[0]["file"] = "../observer.py"
    (root / "source_manifest.json").write_text(json.dumps({"files": rows}))
    assert source_bound(root) == (fault is None)
