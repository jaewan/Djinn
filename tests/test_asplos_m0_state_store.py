"""Unit oracle for the worker-side persistent-state store.

The client half of the contract is covered by
`tests/test_asplos_m0_persistent_state.py`; the end-to-end run against the
production worker lives in the real-worker harness. These CPU-only tests pin the
two rules the worker must enforce itself, because a client-side check is only
advice: ownership, and never inventing data for state it does not hold.
"""

import threading
from contextlib import contextmanager

import pytest
import torch

from djinn.server.persistent_state_store import (
    PersistentStateStore,
    StateNotFound,
    StateOwnershipViolation,
    StateTransitionCollision,
    StateVersionConflict,
)


@pytest.fixture()
def store():
    return PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=1024 * 1024,
    )


def test_persist_read_write_release_roundtrip(store):
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    store.persist(state_id="s1", session_id="tenant-a", tensor=value, name="steering")

    assert store.read(state_id="s1", session_id="tenant-a").tolist() == value.tolist()

    store.write(state_id="s1", session_id="tenant-a", tensor=torch.tensor([[9.0]]))
    assert store.read(state_id="s1", session_id="tenant-a").tolist() == [[9.0]]

    assert store.release(state_id="s1", session_id="tenant-a") is True
    # Release is idempotent so a retried close cannot fail.
    assert store.release(state_id="s1", session_id="tenant-a") is False
    with pytest.raises(StateNotFound):
        store.read(state_id="s1", session_id="tenant-a")


def test_resident_state_does_not_alias_the_callers_tensor(store):
    """Mutating the submitted tensor must not change what the worker holds."""
    value = torch.tensor([1.0, 2.0])
    store.persist(state_id="s1", session_id="tenant-a", tensor=value)

    value.mul_(1000.0)

    assert store.read(state_id="s1", session_id="tenant-a").tolist() == [1.0, 2.0]


def test_another_session_cannot_touch_state_it_does_not_own(store):
    """Isolation is enforced here, not trusted from the client."""
    store.persist(state_id="s1", session_id="tenant-a", tensor=torch.tensor([7.0]))

    for operation in (
        lambda: store.read(state_id="s1", session_id="tenant-b"),
        lambda: store.write(
            state_id="s1", session_id="tenant-b", tensor=torch.tensor([0.0])
        ),
        lambda: store.release(state_id="s1", session_id="tenant-b"),
        lambda: store.persist(
            state_id="s1", session_id="tenant-b", tensor=torch.tensor([0.0])
        ),
    ):
        with pytest.raises(StateOwnershipViolation):
            operation()

    # The owner's value is untouched by any of those attempts.
    assert store.read(state_id="s1", session_id="tenant-a").tolist() == [7.0]


def test_missing_state_raises_rather_than_returning_zeros(store):
    """A zero-filled restore is indistinguishable from real data."""
    with pytest.raises(StateNotFound):
        store.read(state_id="never-existed", session_id="tenant-a")


def test_release_session_drops_only_that_sessions_state(store):
    """The hook bounded cleanup after client death will need."""
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.persist(state_id="a2", session_id="tenant-a", tensor=torch.tensor([2.0]))
    store.persist(state_id="b1", session_id="tenant-b", tensor=torch.tensor([3.0]))

    assert store.release_session("tenant-a") == 2

    with pytest.raises(StateNotFound):
        store.read(state_id="a1", session_id="tenant-a")
    assert store.read(state_id="b1", session_id="tenant-b").tolist() == [3.0]
    assert store.stats()["entries"] == 1


def test_park_and_restore_one_session_without_touching_another(store):
    """Parking changes physical residency, never ownership or tensor value."""
    value_a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    value_b = torch.tensor([90.0, 91.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value_a)
    store.persist(state_id="b1", session_id="tenant-b", tensor=value_b)

    before = store.stats()
    parked = store.park_session("tenant-a")
    during = store.stats()

    assert parked["failed_states"] == 0
    assert parked["moved_states"] == 1
    assert parked["moved_bytes"] == value_a.numel() * value_a.element_size()
    assert during["resident_bytes"] == value_b.numel() * value_b.element_size()
    assert during["parked_bytes"] == value_a.numel() * value_a.element_size()
    # CPU-only tests use pageable backing; the real-worker artifact separately
    # requires every parked byte to be pinned.
    assert during["pinned_parked_bytes"] == 0
    assert during["host_reserved_bytes"] == during["parked_bytes"]
    assert before["resident_bytes"] == during["resident_bytes"] + during["parked_bytes"]

    # A client read does not needlessly restore a CPU-backed value to the GPU.
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == value_a.tolist()
    assert store.stats()["parked_bytes"] == during["parked_bytes"]
    assert store.read(state_id="b1", session_id="tenant-b").tolist() == value_b.tolist()

    restored = store.restore_session("tenant-a")
    after = store.stats()

    assert restored["failed_states"] == 0
    assert restored["moved_states"] == 1
    assert restored["moved_bytes"] == parked["moved_bytes"]
    assert after["parked_bytes"] == 0
    assert after["host_reserved_bytes"] == 0
    assert after["resident_bytes"] == before["resident_bytes"]
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == value_a.tolist()


def test_write_while_parked_preserves_placement_and_updates_value(store):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.park_session("tenant-a")

    store.write(
        state_id="a1",
        session_id="tenant-a",
        tensor=torch.tensor([7.0, 8.0]),
    )

    stats = store.stats()
    assert stats["resident_bytes"] == 0
    assert stats["parked_bytes"] == 2 * torch.tensor([], dtype=torch.float32).element_size()
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [7.0, 8.0]


def test_failed_park_is_lossless_and_does_not_claim_reclaimed_bytes():
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=4,
    )
    value = torch.tensor([1.0, 2.0])  # 8 bytes, larger than the backing budget.
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)

    result = store.park_session("tenant-a")
    stats = store.stats()

    assert result["moved_states"] == 0
    assert result["moved_bytes"] == 0
    assert result["failed_states"] == 1
    assert stats["resident_bytes"] == value.numel() * value.element_size()
    assert stats["parked_bytes"] == 0
    assert stats["host_reserved_bytes"] == 0
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == value.tolist()


def test_release_parked_state_returns_host_capacity(store):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0, 2.0]))
    store.park_session("tenant-a")
    assert store.stats()["host_reserved_bytes"] == 8

    assert store.release(state_id="a1", session_id="tenant-a") is True

    assert store.stats()["host_reserved_bytes"] == 0
    assert store.stats()["parked_bytes"] == 0


def test_failed_parked_write_retains_old_value_and_accounting():
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=8,
    )
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.park_session("tenant-a")
    assert store.stats()["host_reserved_bytes"] == 4

    # Replacing a parked value temporarily needs both old and new host buffers.
    with pytest.raises(MemoryError):
        store.write(
            state_id="a1",
            session_id="tenant-a",
            tensor=torch.tensor([7.0, 8.0]),
        )

    assert store.stats()["host_reserved_bytes"] == 4
    assert store.stats()["parked_bytes"] == 4
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [1.0]


def test_failed_restore_keeps_the_host_value_authoritative(monkeypatch, store):
    value = torch.tensor([3.0, 4.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)
    store.park_session("tenant-a")

    def fail_restore(tensor):
        raise RuntimeError("injected restore failure")

    monkeypatch.setattr(store, "_copy_to_device", fail_restore)
    result = store.restore_session("tenant-a")

    assert result["moved_states"] == 0
    assert result["failed_states"] == 1
    assert store.stats()["resident_bytes"] == 0
    assert store.stats()["parked_bytes"] == 8
    assert store.stats()["host_reserved_bytes"] == 8
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == value.tolist()


def test_parked_size_is_exact_and_returns_to_zero_after_restore(store):
    first = torch.tensor([1.0, 2.0])
    second = torch.tensor([3.0, 4.0, 5.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=first)
    store.persist(state_id="a2", session_id="tenant-a", tensor=second)
    store.park_session("tenant-a")

    expected = sum(t.numel() * t.element_size() for t in (first, second))
    assert store.get_parked_size_bytes("tenant-a") == expected

    restored = store.restore_session("tenant-a")
    assert restored["moved_bytes"] == expected
    assert store.get_parked_size_bytes("tenant-a") == 0


def test_one_sessions_copy_does_not_hold_the_process_wide_store_lock(monkeypatch, store):
    """A slow D2H copy must not block an unrelated tenant's state access."""
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.persist(state_id="b1", session_id="tenant-b", tensor=torch.tensor([9.0]))

    copy_started = threading.Event()
    allow_copy = threading.Event()
    original_copy = store._copy_to_host

    def blocked_copy(tensor):
        copy_started.set()
        assert allow_copy.wait(timeout=10), "test did not release the injected copy"
        return original_copy(tensor)

    monkeypatch.setattr(store, "_copy_to_host", blocked_copy)
    worker = threading.Thread(target=store.park_session, args=("tenant-a",))
    worker.start()
    assert copy_started.wait(timeout=10), "park did not reach its copy"

    # This would hang if park_session held the store-wide lock across the copy.
    assert store.read(state_id="b1", session_id="tenant-b").tolist() == [9.0]

    allow_copy.set()
    worker.join(timeout=10)
    assert not worker.is_alive()


def test_borrow_returns_resident_state_without_copying_to_the_client(store):
    """The execution-facing borrow hands back the live tensor, not a snapshot."""
    value = torch.tensor([2.0, 4.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)

    with store.borrow_for_execution(state_id="a1", session_id="tenant-a") as borrowed:
        assert borrowed.tolist() == value.tolist()
        # read() must still return an independent snapshot, so a caller mutating a
        # read cannot reach into resident state.
        snapshot = store.read(state_id="a1", session_id="tenant-a")
        assert snapshot is not borrowed


def test_borrow_restores_a_parked_state_so_parking_stays_invisible(store):
    """Computation must see the value regardless of where parking put it."""
    value = torch.tensor([1.0, 2.0, 3.0, 4.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)
    store.park_session("tenant-a")
    assert store.stats()["parked_bytes"] > 0

    with store.borrow_for_execution(state_id="a1", session_id="tenant-a") as borrowed:
        assert borrowed.tolist() == value.tolist()
    stats = store.stats()
    # Restored in place: host capacity is handed back rather than double-counted.
    assert stats["parked_bytes"] == 0
    assert stats["host_reserved_bytes"] == 0
    assert stats["resident_bytes"] == value.numel() * value.element_size()


def test_borrow_enforces_ownership_and_existence(store):
    """Borrowing is subject to exactly the same rules as reading."""
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))

    with pytest.raises(StateOwnershipViolation):
        with store.borrow_for_execution(state_id="a1", session_id="tenant-b"):
            pass
    with pytest.raises(StateNotFound):
        with store.borrow_for_execution(state_id="nope", session_id="tenant-a"):
            pass


def test_release_waits_until_an_active_execution_borrow_finishes(store):
    """A close acknowledgement is a barrier, not early bookkeeping."""
    store.persist(
        state_id="a1", session_id="tenant-a", tensor=torch.tensor([3.0, 5.0])
    )
    close_result = []

    def close_state():
        close_result.append(store.release(state_id="a1", session_id="tenant-a"))

    with store.borrow_for_execution(state_id="a1", session_id="tenant-a") as borrowed:
        closer = threading.Thread(target=close_state)
        closer.start()
        closer.join(timeout=0.1)
        assert closer.is_alive(), "release acknowledged while a borrow was still active"
        assert borrowed.tolist() == [3.0, 5.0]

    closer.join(timeout=10)
    assert not closer.is_alive()
    assert close_result == [True]
    with pytest.raises(StateNotFound):
        store.read(state_id="a1", session_id="tenant-a")


def test_versioned_multi_state_publication_is_atomic_and_rejects_stale_writer(store):
    first = store.persist(
        state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0])
    )
    second = store.persist(
        state_id="a2", session_id="tenant-a", tensor=torch.tensor([2.0])
    )
    assert first.version == second.version == 0

    receipt = store.compare_and_swap_many(
        session_id="tenant-a",
        updates={
            "a1": (0, torch.tensor([10.0])),
            "a2": (0, torch.tensor([20.0])),
        },
    )

    assert receipt["versions"] == {"a1": 1, "a2": 1}
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [10.0]
    assert store.read(state_id="a2", session_id="tenant-a").tolist() == [20.0]

    with pytest.raises(StateVersionConflict, match="a1 is at version 1"):
        store.compare_and_swap_many(
            session_id="tenant-a",
            updates={
                "a1": (0, torch.tensor([11.0])),
                "a2": (1, torch.tensor([21.0])),
            },
        )
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [10.0]
    assert store.read(state_id="a2", session_id="tenant-a").tolist() == [20.0]


def test_versioned_publication_staging_failure_changes_no_state(store, monkeypatch):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.persist(state_id="a2", session_id="tenant-a", tensor=torch.tensor([2.0]))
    original_copy = store._copy_to_device
    copies = 0

    def fail_second_copy(tensor):
        nonlocal copies
        copies += 1
        if copies == 2:
            raise RuntimeError("injected staging failure")
        return original_copy(tensor)

    monkeypatch.setattr(store, "_copy_to_device", fail_second_copy)
    with pytest.raises(RuntimeError, match="injected staging failure"):
        store.compare_and_swap_many(
            session_id="tenant-a",
            updates={
                "a1": (0, torch.tensor([10.0])),
                "a2": (0, torch.tensor([20.0])),
            },
        )

    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [1.0]
    assert store.read(state_id="a2", session_id="tenant-a").tolist() == [2.0]


def test_two_conditional_writers_from_one_version_have_one_winner(store):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([0.0]))
    barrier = threading.Barrier(3)
    outcomes = []

    def writer(value):
        barrier.wait()
        try:
            store.compare_and_swap_many(
                session_id="tenant-a",
                updates={"a1": (0, torch.tensor([value]))},
            )
            outcomes.append("committed")
        except StateVersionConflict:
            outcomes.append("conflict")

    threads = [threading.Thread(target=writer, args=(value,)) for value in (1.0, 2.0)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(outcomes) == ["committed", "conflict"]
    assert store.read(state_id="a1", session_id="tenant-a").item() in {1.0, 2.0}


def test_conditional_transition_retry_is_effect_free_and_digest_bound(store):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([0.0]))
    first = store.compare_and_swap_many(
        session_id="tenant-a",
        updates={"a1": (0, torch.tensor([1.0]))},
        transition_id="step-1",
        transition_digest="a" * 64,
    )
    replay = store.compare_and_swap_many(
        session_id="tenant-a",
        updates={"a1": (0, torch.tensor([1.0]))},
        transition_id="step-1",
        transition_digest="a" * 64,
    )

    assert first["versions"] == replay["versions"] == {"a1": 1}
    assert first["replayed"] is False
    assert replay["replayed"] is True
    assert store.read(state_id="a1", session_id="tenant-a").item() == 1.0

    with pytest.raises(StateTransitionCollision, match="different bytes"):
        store.compare_and_swap_many(
            session_id="tenant-a",
            updates={"a1": (1, torch.tensor([2.0]))},
            transition_id="step-1",
            transition_digest="b" * 64,
        )
    assert store.read(state_id="a1", session_id="tenant-a").item() == 1.0


def test_commit_guard_failure_discards_every_staged_replacement(store):
    store.persist(state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0]))
    store.persist(state_id="a2", session_id="tenant-a", tensor=torch.tensor([2.0]))

    @contextmanager
    def stale_epoch_guard():
        raise RuntimeError("epoch advanced before publication")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="epoch advanced"):
        store.compare_and_swap_many(
            session_id="tenant-a",
            updates={
                "a1": (0, torch.tensor([10.0])),
                "a2": (0, torch.tensor([20.0])),
            },
            publication_guard=stale_epoch_guard,
        )

    assert store.read(state_id="a1", session_id="tenant-a").tolist() == [1.0]
    assert store.read(state_id="a2", session_id="tenant-a").tolist() == [2.0]


def test_multi_state_execution_snapshot_is_version_checked_and_pins_old_values(store):
    first = store.persist(
        state_id="a1", session_id="tenant-a", tensor=torch.tensor([1.0])
    )
    second = store.persist(
        state_id="a2", session_id="tenant-a", tensor=torch.tensor([2.0])
    )

    with store.borrow_many_for_execution(
        session_id="tenant-a", expected_versions={"a2": 0, "a1": 0}
    ) as snapshot:
        receipt = store.compare_and_swap_many(
            session_id="tenant-a",
            updates={
                "a1": (0, torch.tensor([10.0])),
                "a2": (0, torch.tensor([20.0])),
            },
        )
        assert snapshot["a1"].item() == 1.0
        assert snapshot["a2"].item() == 2.0
        assert first.active_borrows == second.active_borrows == 1

    assert receipt["versions"] == {"a1": 1, "a2": 1}
    assert first.active_borrows == second.active_borrows == 0
    assert store.read(state_id="a1", session_id="tenant-a").item() == 10.0
    assert store.read(state_id="a2", session_id="tenant-a").item() == 20.0

    with pytest.raises(StateVersionConflict):
        with store.borrow_many_for_execution(
            session_id="tenant-a", expected_versions={"a1": 0, "a2": 1}
        ):
            pass
    assert first.active_borrows == second.active_borrows == 0


def test_failed_multi_state_snapshot_rolls_back_every_started_borrow(store, monkeypatch):
    entries = [
        store.persist(
            state_id=state_id,
            session_id="tenant-a",
            tensor=torch.tensor([value]),
        )
        for state_id, value in (("a1", 1.0), ("a2", 2.0))
    ]
    original = store._begin_borrow_locked
    calls = 0

    def fail_second(entry):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected snapshot failure")
        return original(entry)

    monkeypatch.setattr(store, "_begin_borrow_locked", fail_second)
    with pytest.raises(RuntimeError, match="injected snapshot failure"):
        with store.borrow_many_for_execution(
            session_id="tenant-a", expected_versions={"a1": 0, "a2": 0}
        ):
            pass

    assert [entry.active_borrows for entry in entries] == [0, 0]


def test_read_only_commit_precondition_is_checked_without_incrementing_it(store):
    store.persist(state_id="state", session_id="tenant-a", tensor=torch.tensor([1.0]))
    constant = store.persist(
        state_id="constant", session_id="tenant-a", tensor=torch.tensor([2.0])
    )

    receipt = store.compare_and_swap_many(
        session_id="tenant-a",
        updates={"state": (0, torch.tensor([3.0]))},
        preconditions={"state": 0, "constant": 0},
    )

    assert receipt["versions"] == {"state": 1}
    assert constant.version == 0
    assert store.read(state_id="constant", session_id="tenant-a").item() == 2.0

    store.write(
        state_id="constant", session_id="tenant-a", tensor=torch.tensor([4.0])
    )
    with pytest.raises(StateVersionConflict) as failure:
        store.compare_and_swap_many(
            session_id="tenant-a",
            updates={"state": (1, torch.tensor([5.0]))},
            preconditions={"state": 1, "constant": 0},
        )
    assert failure.value.state_id == "constant"
    assert store.read(state_id="state", session_id="tenant-a").item() == 3.0
