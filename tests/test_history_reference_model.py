"""Section 9 blockers 6 and 7: recorded histories, checked by an executable model.

The model is declared independently of the store and consumes only the recorded
history, so it can disagree with the implementation. Tests come in two kinds:
real histories produced by the actual code must be accepted, and deliberately
corrupted histories must be rejected — a checker that accepts everything is not
a checker.
"""

from __future__ import annotations

import threading

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.core.history import (
    Event, HistoryRecorder, ReferenceModel, check_history,
)
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.persistent_state_store import (
    PersistentStateStore, StateVersionConflict,
)
from djinn.server.registered_transition import (
    execute_registered_transition, seed_continuation,
)

SESSION = "sess-h"
IN, OUT = {"delta": "float"}, {"applied": "float"}


def bump(*, tensors, metadata, inputs):
    delta = float(inputs["delta"])
    for value in tensors.values():
        value.add_(delta)
    meta = dict(metadata or {})
    meta["step"] = int(meta.get("step", 0)) + 1
    return {"tensors": tensors, "metadata": meta, "outputs": {"applied": delta}}


@pytest.fixture
def wired():
    store = PersistentStateStore(device=torch.device("cpu"))
    store.history = HistoryRecorder()
    registry = TransitionRegistry()
    spec = registry.register(name="bump", implementation=bump,
                             input_schema=IN, output_schema=OUT)
    base = torch.zeros(8, dtype=torch.float32)
    bundle = build_continuation(session_id=SESSION, continuation_id="c",
                                tensors={"l": base[:4], "r": base[4:]},
                                metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id=SESSION, bundle=bundle)
    return store, registry, spec, ids, versions


def _request(spec, ids, versions, tid="op-1", delta=1.0):
    return {"session_id": SESSION, "continuation_id": "c", "transition_id": tid,
            "transition_digest": spec.digest, "schema_version": spec.schema_version,
            "continuation_states": ids, "expected_versions": versions,
            "inputs": {"delta": delta}}


# ------------------------------------------------ real histories are accepted


def test_recorder_is_off_by_default():
    """The observer must not be attached unless someone asks for it."""
    assert PersistentStateStore(device=torch.device("cpu")).history is None


def test_a_real_transition_history_refines_the_model(wired):
    store, registry, spec, ids, versions = wired
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, ids, versions))
    versions = receipt["versions"]
    execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, ids, {k: versions[k] for k in ids.values()}, tid="op-2"))

    ops = {event.op for event in store.history.events}
    assert {"persist", "borrow_begin", "borrow_end", "publish"} <= ops
    assert check_history(store.history) == []


def test_a_conflicting_writer_history_refines_the_model(wired):
    """A refused publication must appear in the history and change nothing."""
    store, registry, spec, ids, versions = wired
    execute_registered_transition(
        store=store, registry=registry, request=_request(spec, ids, versions))
    with pytest.raises(StateVersionConflict):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, ids, versions, tid="stale"))
    # The conflict is caught at borrow time, before CAS is reached; that is the
    # event the history must carry.
    assert any(e.op in ("borrow_conflict", "cas_conflict") for e in store.history.events)
    assert check_history(store.history) == []


def test_a_replay_history_refines_the_model(wired):
    store, registry, spec, ids, versions = wired
    request = _request(spec, ids, versions)
    execute_registered_transition(store=store, registry=registry, request=request)
    execute_registered_transition(store=store, registry=registry, request=request)
    assert any(e.op == "replay" for e in store.history.events)
    assert check_history(store.history) == []


def test_a_concurrent_two_writer_history_refines_the_model(wired):
    store, registry, spec, ids, versions = wired
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def writer(tag, delta):
        try:
            barrier.wait()
            execute_registered_transition(
                store=store, registry=registry,
                request=_request(spec, ids, versions, tid=f"op-{tag}", delta=delta))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=t) for t in (("a", 1.0), ("b", 2.0))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(errors) == 1, "exactly one writer must lose"
    assert check_history(store.history) == []


# ------------------------------------------- corrupted histories are rejected


def _history(*events: tuple) -> HistoryRecorder:
    recorder = HistoryRecorder()
    for op, kwargs in events:
        recorder.record(op, SESSION, **kwargs)
    return recorder


def test_model_rejects_a_version_that_skips():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("publish", {"state_id": "s", "version": 5, "transition_id": "t",
                              "digest": "d"}))
    assert any(v.rule == "version-monotonicity" for v in check_history(h))


def test_model_rejects_publication_after_release():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("release", {"state_id": "s"}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "d"}))
    assert any(v.rule == "no-publish-after-release" for v in check_history(h))


def test_model_rejects_one_operation_id_publishing_two_digests():
    """The blocker-1 failure mode, caught from the history alone."""
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "REQUEST-A"}),
                 ("publish", {"state_id": "s", "version": 2, "transition_id": "t",
                              "digest": "REQUEST-B"}))
    assert any(v.rule == "operation-identity" for v in check_history(h))


def test_model_rejects_a_replay_that_was_never_published():
    h = _history(("replay", {"transition_id": "ghost", "digest": "d"}))
    assert any(v.rule == "replay-requires-publication" for v in check_history(h))


def test_model_rejects_a_replay_under_a_different_digest():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "A"}),
                 ("replay", {"transition_id": "t", "digest": "B"}))
    assert any(v.rule == "replay-identity" for v in check_history(h))


def test_model_rejects_release_with_outstanding_borrows():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("borrow_begin", {"state_id": "s"}),
                 ("release", {"state_id": "s"}))
    assert any(v.rule == "drain-before-release" for v in check_history(h))


def test_model_rejects_an_unbalanced_borrow():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("borrow_end", {"state_id": "s"}))
    assert any(v.rule == "balanced-borrows" for v in check_history(h))


def test_model_reports_a_leaked_borrow_at_end_of_history():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("borrow_begin", {"state_id": "s"}))
    assert any(v.rule == "balanced-borrows" and v.seq == -1 for v in check_history(h))


def test_model_declares_its_coverage_its_limits_and_its_version():
    """Coverage and limits must be declared, so the model is not cited beyond
    its reach, and the model must be versioned so a rule change is visible."""
    assert ReferenceModel.MODEL_VERSION == 1
    for covered in ("epoch accept/reject", "lease renewal and expiry",
                    "export prepare/commit/abort", "session close",
                    "CUDA completion barrier"):
        assert covered in ReferenceModel.COVERAGE, covered
    assert "does not prove a barrier was *required*" in ReferenceModel.LIMITS
    assert "Cross-worker durability is out of scope" in ReferenceModel.LIMITS


# ---------------- blocker 6: fence, close, lease, migration, CUDA completion


def test_model_rejects_a_non_monotonic_epoch():
    h = _history(("epoch_accept", {"epoch": 5}), ("epoch_accept", {"epoch": 2}))
    assert any(v.rule == "epoch-monotonicity" for v in check_history(h))


def test_model_rejects_an_unjustified_epoch_rejection():
    """Refusing an epoch that is not actually stale is itself a divergence."""
    h = _history(("epoch_accept", {"epoch": 3}), ("epoch_reject", {"epoch": 9}))
    assert any(v.rule == "epoch-rejection-is-justified" for v in check_history(h))


def test_model_rejects_publication_after_a_refused_fence():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("fence_reject", {"epoch": 1}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert any(v.rule == "stale-epoch-never-publishes" for v in check_history(h))


def test_a_held_fence_permits_publication():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("fence_reject", {"epoch": 1}),
                 ("fence_hold", {"epoch": 2}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert check_history(h) == []


def test_model_rejects_publication_after_close():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("close_session", {"released": 1}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert any(v.rule == "no-publish-after-close" for v in check_history(h))


def test_model_rejects_publication_after_lease_expiry():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("lease_expired", {}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert any(v.rule == "no-publish-after-lease-expiry" for v in check_history(h))


def test_a_renewed_lease_permits_publication():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("lease_expired", {}), ("lease_renew", {}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert check_history(h) == []


def test_model_rejects_publication_while_an_export_is_prepared():
    """Migration: a prepared export freezes the source until commit or abort."""
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("export_prepare", {"digest": "X", "epoch": 1}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert any(v.rule == "export-freezes-state" for v in check_history(h))


def test_an_aborted_export_unfreezes_the_source():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("export_prepare", {"digest": "X", "epoch": 1}),
                 ("export_abort", {"digest": "X"}),
                 ("publish", {"state_id": "s", "version": 1,
                              "transition_id": "t", "digest": "d"}))
    assert check_history(h) == []


def test_model_rejects_a_second_commit_that_is_not_a_replay():
    h = _history(("export_prepare", {"digest": "X", "epoch": 1}),
                 ("export_commit", {"digest": "X"}),
                 ("export_commit", {"digest": "X"}))
    assert any(v.rule == "commit-is-idempotent" for v in check_history(h))


def test_an_idempotent_second_commit_is_accepted():
    h = _history(("export_prepare", {"digest": "X", "epoch": 1}),
                 ("export_commit", {"digest": "X"}),
                 ("export_commit", {"digest": "X", "replayed": True}))
    assert check_history(h) == []


def test_model_rejects_publication_before_its_completion_barrier():
    """CUDA completion: a recorded barrier must precede what it guards."""
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "d", "device": "cuda"}),
                 ("cuda_sync", {"transition_id": "t"}))
    assert any(v.rule == "cuda-completion-precedes-publication"
               for v in check_history(h))


def test_a_barrier_before_publication_is_accepted():
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("cuda_sync", {"transition_id": "t"}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "d", "device": "cuda"}))
    assert check_history(h) == []


def test_a_publication_with_no_barrier_recorded_is_accepted():
    """A CPU-sourced staging path is already synchronous; absence is not a fault."""
    h = _history(("persist", {"state_id": "s", "version": 0}),
                 ("publish", {"state_id": "s", "version": 1, "transition_id": "t",
                              "digest": "d", "device": "cuda"}))
    assert check_history(h) == []


def test_a_real_close_and_lease_history_refines_the_model(wired):
    """Exercise the instrumented lifecycle end to end, not only synthetically."""
    store, registry, spec, ids, versions = wired
    execute_registered_transition(
        store=store, registry=registry, request=_request(spec, ids, versions))
    store.park_session(SESSION)
    store.restore_session(SESSION)
    store.release_session(SESSION)
    ops = {event.op for event in store.history.events}
    assert {"park_session", "restore_session", "close_session"} <= ops
    assert check_history(store.history) == []
