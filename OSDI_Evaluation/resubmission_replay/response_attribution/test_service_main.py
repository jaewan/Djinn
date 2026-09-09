"""Small focused controls for the actual-cut diagnostic adapter."""
import asyncio
from copy import deepcopy

import pytest

from OSDI_Evaluation.resubmission_replay.response_attribution import service_run as run


def test_five_original_endpoint_calls_are_not_replaced_or_reordered():
    class Endpoint:
        def __init__(self): self.calls = []
        async def execute(self, owner, **kwargs):
            self.calls.append((owner, kwargs))
            return kwargs
    endpoint, recorder = Endpoint(), run.Recorder("client")
    calls = run.Calls(endpoint, recorder)
    async def exercise():
        for number in range(5):
            value = await calls.execute("owner", step=number)
            assert value == {"step": number}
        with pytest.raises(RuntimeError, match="five selected"):
            await calls.execute("owner", step=5)
    asyncio.run(exercise())
    assert [r["stage"] for r in recorder.events] == run.ag_protocol.STAGES
    assert [r["ordinal"] for r in recorder.events] == list(range(5))
    assert endpoint.calls == [("owner", {"step": number}) for number in range(5)]


def spec():
    root = run.support.REPO / "artifacts/resubmission"
    ag = run.support.read_json(root / "20260909_r9ag_actual_scope_v1/pilot.json")
    qualification = root / "20260909_r9ag_actual_djinn_qualify_v1"
    reference = root / "20260909_r9af_native13b_allcuts_v1"
    return {"schema": "r9ah-service/1", "variant": "legacy", "ag_spec": ag,
        "selected_cuts": [39], "warmup_cuts": [39], "qualification_capture": str(qualification),
        "qualification_manifest_sha256": run.ag_protocol.digest(qualification / "manifest.json"),
        "reference_capture": str(reference),
        "reference_manifest_sha256": run.ag_protocol.digest(reference / "manifest.json")}


def test_actual_scope_is_bounded_and_admission_keeps_all_runtime_sources(monkeypatch):
    value = spec()
    # Exercise declared source-difference classes against fixed observations,
    # not the changing current checkout (legacy and candidate both run here).
    frozen = run.support.read_json(run.Path(value["qualification_capture"]) / "source_manifest.json")
    observed = {row["original"]: row["sha256"] for row in frozen["files"]
                if row["file"].startswith("executed_source/djinn/")}
    original_digest = run.ag_protocol.digest
    monkeypatch.setattr(run.ag_protocol, "digest", lambda path:
        observed[str(path)] if str(path) in observed else original_digest(path))
    result = run.admission(value)
    assert result["qualified_runtime_files"] == 287
    assert result["runtime_changed_files"] == []
    assert result["clean_R9AG_pilot_admission"] is False
    changed = deepcopy(value)
    changed["selected_cuts"] = [1, 39]
    with pytest.raises(ValueError): run.validate(changed)
    changed = deepcopy(value)
    changed["variant"] = "single_join"
    with pytest.raises(ValueError, match="runtime changes"): run.admission(changed)
    serializer = str(run.support.REPO / "djinn/core/model_execution_serializer.py")
    observed[serializer] = "0" * 64
    assert run.admission(changed)["runtime_changed_files"] == [serializer]
    with pytest.raises(ValueError, match="runtime changes"): run.admission(value)
    other = next(path for path in observed if path != serializer)
    observed[other] = "0" * 64
    with pytest.raises(ValueError, match="runtime changes"): run.admission(changed)


def test_environment_refused_before_importing_runtime(monkeypatch, tmp_path):
    value = spec()
    monkeypatch.setattr(run.support, "validate_child", lambda *_: None)
    first = next(iter(value["ag_spec"]["base_scope"]["launch"]["worker_env"]))
    monkeypatch.setenv(first, "wrong")
    with pytest.raises(RuntimeError, match="VMU policy"):
        asyncio.run(run.child(value, tmp_path, None, "worker"))
