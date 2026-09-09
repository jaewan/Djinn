"""CPU orchestration controls, including post-acquisition checkpoint mutation."""
import json

import pytest

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import native, protocol, run
from OSDI_Evaluation.resubmission_continuation import evidence


@pytest.mark.parametrize("mutation", [None, "checkpoint", "source", "evidence", "exception"])
def test_native_final_boundary_controls(tmp_path, monkeypatch, mutation):
    checkpoint=tmp_path/"checkpoint"
    checkpoint.mkdir()
    (checkpoint/"config.json").write_text("{}")
    payload=checkpoint/"model.safetensors"
    payload.write_bytes(b"CPU metadata fixture; not model execution")
    scope=protocol.small_scope(checkpoint)
    scope["checkpoint_manifest"]=protocol.checkpoint_inventory(checkpoint)
    path=tmp_path/"scope.json"
    path.write_text(json.dumps(scope))
    out=tmp_path/"capture"
    monkeypatch.setattr(run.support,"snapshot",lambda dest,extra: dest.mkdir())
    monkeypatch.setattr(run.support,"source_boundary",lambda dest:{"unchanged":mutation!="source"})
    sealed=[]
    monkeypatch.setattr(evidence,"seal",lambda dest:sealed.append(dest))
    def acquire(selected,dest,device):
        assert device=="cuda:0"  # Wrapper selected device; this mock never imports CUDA.
        if mutation=="checkpoint": payload.write_bytes(b"changed during acquisition")
        if mutation=="evidence": selected["resources"]["evidence_limit_bytes"]=1
        if mutation=="exception": raise RuntimeError("CPU acquisition failure control")
        return {"completed":True}
    monkeypatch.setattr(native,"run",acquire)
    assert run.native(path,out)==(0 if mutation is None else 2)
    summary=json.loads((out/"summary.json").read_text())
    assert summary["acquisition_completed"] is (mutation is None)
    assert summary["accepted"] is False  # Independent reduction still required.
    assert len(sealed)==1 and sealed[0]==out
    if mutation=="checkpoint":
        assert json.loads((out/"checkpoint_boundary.json").read_text())["unchanged"] is False
    if mutation=="exception":
        assert "CPU acquisition failure control" in summary["failure"]["error"]
