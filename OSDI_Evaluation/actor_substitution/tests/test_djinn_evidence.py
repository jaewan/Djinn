"""Malformed outcome and wrong-checkout evidence cannot become conformance."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from OSDI_Evaluation.actor_substitution.adapters.djinn import DjinnAdapter
from OSDI_Evaluation.actor_substitution.contract import BackendFailure
from OSDI_Evaluation.actor_substitution.managed_hooks import process_evidence


def refused():
    return dict(status="error", request_consumed=True, commit_state="uncommitted",
                completion_state="completed", placement_state="unchanged", worker_health="usable",
                error="known backend refusal", error_type="ValueError")


@pytest.mark.parametrize("field,value", [
    ("completion_state", None), ("completion_state", "probably_done"),
    ("completion_state", "unknown"), ("placement_state", None),
    ("placement_state", "probably_resident"), ("placement_state", "unknown"),
    ("request_consumed", False), ("request_consumed", 1), ("status", None),
    ("status", "success"), ("worker_health", "restart_required"),
])
def test_malformed_or_uncertain_refusal_stays_unknown(field, value):
    raw = refused()
    raw[field] = value
    assert DjinnAdapter._category(raw) == "unknown"
    del raw[field]
    assert DjinnAdapter._category(raw) == "unknown"


@pytest.mark.parametrize("completion", ["not_launched", "completed"])
@pytest.mark.parametrize("placement", ["unchanged", "completed", "partial"])
def test_valid_known_refusal_is_preserved(completion, placement):
    raw = dict(refused(), completion_state=completion, placement_state=placement)
    assert DjinnAdapter._category(raw) == "known_uncommitted"
    raw["error"] = "request_revoked"
    assert DjinnAdapter._category(raw) == "revoked_known_uncommitted"


def test_frontend_ambiguous_ack_cannot_be_repaired_by_worker_observation():
    adapter = DjinnAdapter.__new__(DjinnAdapter)
    adapter.sessions = {"A": SimpleNamespace(_sequence=1, session_id="s", _ambiguous=True)}
    adapter._raw_outcome = lambda *_: refused()

    def malformed_ack():
        raise ValueError("missing remote outcome acknowledgement")

    with pytest.raises(BackendFailure) as failure:
        adapter._invoke("A", malformed_ack)
    assert failure.value.category == "unknown"
    assert failure.value.detail == "missing remote outcome acknowledgement"


def test_actual_module_origins_flag_wrong_checkout(monkeypatch):
    fake = ModuleType("djinn.unexpected_checkout_probe")
    fake.__file__ = "/tmp/not-the-qualified-checkout/djinn/unexpected_checkout_probe.py"
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    checkout = Path(__file__).resolve().parents[3]
    result = process_evidence("driver", checkout)
    assert any(row["module"] == fake.__name__ for row in result["wrong_checkout"])
    assert result["module_origins"][fake.__name__] == fake.__file__
    assert result["python_version"] == sys.version
