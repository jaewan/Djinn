"""Fault-driven tests for the single physical SAM predictor slot."""

from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture
def slot(monkeypatch):
    exp = Path(__file__).resolve().parents[1] / "experiments" / "sam2_edit_recovery"
    monkeypatch.syspath_prepend(str(exp))
    from predictor_generations import PredictorGenerations

    # Exercise the production orchestration with controlled fences and upload
    # calls. The separate A40 qualification covers actual CUDA completion.
    registry = PredictorGenerations(object(), None, "cpu")
    old = replace(registry.current, weights=("old",))
    new = replace(old, scope="new", weights=("new",))
    registry.current = old
    registry._slot_targets = {}
    registry._resident = old.scope
    registry._pins["alice"] = old
    return registry, old, new


def test_unguarded_pin_and_get_cannot_use_even_resident_slot(slot):
    from predictor_generations import GenerationError

    registry, old, _ = slot
    with pytest.raises(GenerationError, match="execution guard"):
        registry.pin_open("bob")
    with pytest.raises(GenerationError, match="execution guard"):
        registry.get("alice", old.scope)
    assert registry.status()["session_generations"] == {"alice": old.scope}
    with registry.execution():
        assert registry.get("alice", old.scope) is old
        assert registry.pin_open("bob", required_scope=old.scope) is old


def test_failed_initial_fence_quarantines_even_the_old_resident(slot, monkeypatch):
    from predictor_generations import GenerationError

    registry, old, new = slot
    monkeypatch.setattr(registry, "_upload_weights", lambda _: pytest.fail("unsafe upload"))

    def fail():
        raise RuntimeError("unknown previous work")

    monkeypatch.setattr(registry, "_fence", fail)
    with registry.execution(), pytest.raises(RuntimeError, match="unknown previous work"):
        registry._activate(new)
    assert registry._quarantined and registry._resident is None
    with registry.execution(), pytest.raises(GenerationError, match="completion is unknown"):
        registry.get("alice", old.scope)


def test_failed_final_fence_retains_upload_source_and_blocks_staging(slot, monkeypatch):
    from predictor_generations import GenerationError

    registry, old, new = slot
    registry._prepared = new
    fences = 0
    uploads = []

    def fence():
        nonlocal fences
        fences += 1
        if fences == 2:
            raise RuntimeError("completion could not be established")

    monkeypatch.setattr(registry, "_fence", fence)
    monkeypatch.setattr(registry, "_upload_weights", uploads.append)
    with registry.execution(), pytest.raises(RuntimeError, match="completion could not be established"):
        registry._activate(new)
    assert uploads == [new.weights]
    assert registry._quarantined and registry._resident is None
    assert registry._quarantine_image is new.weights
    with pytest.raises(GenerationError):
        registry.finish_preparation(new.scope, publish=True)
    registry.finish_preparation(new.scope, publish=False)
    assert registry._quarantine_image is new.weights
    with pytest.raises(GenerationError):
        registry.stage_slot_weights({})
    with registry.execution(), pytest.raises(GenerationError, match="completion is unknown"):
        registry.get("alice", old.scope)
    registry.release("alice")
    assert not registry.status()["session_generations"]


def test_known_partial_upload_requires_full_restore_of_previous_generation(slot, monkeypatch):
    registry, old, new = slot
    uploads = []

    def upload(weights):
        uploads.append(weights)
        if weights is new.weights:
            raise RuntimeError("copy failed after submitting an earlier slice")

    monkeypatch.setattr(registry, "_upload_weights", upload)
    with registry.execution(), pytest.raises(RuntimeError, match="copy failed"):
        registry._activate(new)
    assert registry._resident is None and not registry._quarantined
    with registry.execution():
        assert registry.get("alice", old.scope) is old
    assert uploads == [new.weights, old.weights] and registry._resident == old.scope
