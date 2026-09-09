import importlib.util
import json
import math
from pathlib import Path

import pytest


_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_six_natural_gate.py"
_SPEC = importlib.util.spec_from_file_location("natural_reducer", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_REDUCER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REDUCER)


def _receipt(workload, *, structural=False, oracle="passed_deterministic_replay_only"):
    return {
        "workload": workload,
        "schema": _REDUCER.SCHEMA,
        "protocol_commit": _REDUCER.PROTOCOL_COMMIT,
        "adapter_sha256": _REDUCER.ADAPTER_SHA256,
        "study_seed": _REDUCER.STUDY_SEED,
        **_REDUCER.EXPECTED_ENVIRONMENT,
        "source": dict(zip(("directory", "commit", "git_tree_listing_sha256"), _REDUCER.SOURCE_PROVENANCE[workload])),
        "status": "unsupported_contract",
        "native_oracle_status": oracle,
        "contract_status": "unsupported_contract",
        "boundaries": 10,
        "transition_ms": list(range(10)),
        "structural_opportunity": structural,
        "inventory": {"device_unique_storage_bytes": 1024 if structural else 1},
    }


def test_reducer_keeps_structure_oracle_and_contract_axes_separate(tmp_path):
    for index, workload in enumerate(_REDUCER.WORKLOADS):
        value = _receipt(
            workload,
            structural=index < 2,
            oracle="passed_pause_serialize_restore" if index == 0 else "passed_deterministic_replay_only",
        )
        (tmp_path / f"{workload}.json").write_text(json.dumps(value))
    result = _REDUCER.reduce_gate(tmp_path)
    assert result["executed_ten_boundaries_count"] == 6
    assert result["full_pause_restore_oracle_count"] == 1
    assert result["structural_opportunity_count"] == 2
    assert result["current_contract_admitted_count"] == 0
    assert not result["comparative_campaign_authorized"]


def test_reducer_rejects_missing_workload(tmp_path):
    with pytest.raises(ValueError, match="missing receipt"):
        _REDUCER.reduce_gate(tmp_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update(adapter_sha256="stale"), "adapter mismatch"),
        (lambda value: value.update(torch="stale"), "environment mismatch"),
        (lambda value: value["source"].update(commit="stale"), "source provenance mismatch"),
        (lambda value: value["transition_ms"].__setitem__(0, math.nan), "non-finite value"),
    ],
)
def test_reducer_rejects_stale_or_nonfinite_receipt(tmp_path, mutation, message):
    for workload in _REDUCER.WORKLOADS:
        value = _receipt(workload)
        if workload == _REDUCER.WORKLOADS[0]:
            mutation(value)
        (tmp_path / f"{workload}.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match=message):
        _REDUCER.reduce_gate(tmp_path)


def test_reducer_rejects_unexpected_duplicate_receipt(tmp_path):
    for workload in _REDUCER.WORKLOADS:
        (tmp_path / f"{workload}.json").write_text(json.dumps(_receipt(workload)))
    (tmp_path / "rnn_word_lm_copy.json").write_text(json.dumps(_receipt("rnn_word_lm")))
    with pytest.raises(ValueError, match="unexpected JSON receipt"):
        _REDUCER.reduce_gate(tmp_path)
