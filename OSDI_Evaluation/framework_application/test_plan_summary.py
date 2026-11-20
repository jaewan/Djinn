"""Corrupted-record controls for the retained application campaign audit."""
import json
from pathlib import Path

import pytest
from OSDI_Evaluation.framework_application.summarize_plan import reduce

ROOT = Path(__file__).resolve().parents[2] / "artifacts/framework_plan_20260921/campaign"
pytestmark = pytest.mark.skipif(not (ROOT / "manifest.json").exists(), reason="requires retained acquisition packet")


def test_real_packet_remains_exact_and_fails_cost_gate():
    result = reduce(ROOT)
    assert result["measured_episodes"] == 192 and result["exact"]
    assert not result["plan_cost_gate"]


@pytest.mark.parametrize("corruption", ["wrong_arm", "missing_episode", "wrong_output", "empty_ownership", "leaked_bytes", "missing_acquisition", "duplicate_native_check", "nonfinite_time"])
def test_auditor_rejects_corrupted_records(monkeypatch, corruption):
    read = Path.read_text
    def corrupted(path, *args, **kwargs):
        text = read(path, *args, **kwargs)
        if path == ROOT / "plan1/report.json":
            value = json.loads(text)
            client = value["clients"][0]
            if corruption == "wrong_arm": value["execution"] = "group"
            if corruption == "missing_episode": client["episodes"].pop()
            if corruption == "wrong_output": client["episodes"][0]["output_equal"] = False
            if corruption == "empty_ownership": client["retained_inputs_unchanged"] = {}
            if corruption == "leaked_bytes": value["cleanup_stats"]["unique_tensor_bytes"] = 4
            if corruption == "nonfinite_time": client["episodes"][0]["complete_episode_ms"] = float("nan")
            return json.dumps(value)
        if path == ROOT / "acquisitions.json" and corruption == "missing_acquisition":
            return json.dumps(json.loads(text)[:-1])
        if path == ROOT / "native1/result.json" and corruption == "duplicate_native_check":
            value = json.loads(text)
            value["equivalence"]["checks"][1] = value["equivalence"]["checks"][0]
            return json.dumps(value)
        return text
    monkeypatch.setattr(Path, "read_text", corrupted)
    with pytest.raises(AssertionError):
        reduce(ROOT)
