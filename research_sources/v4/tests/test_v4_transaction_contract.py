import pytest

from djinn.tensor_process.v4 import (
    AttemptPermit, LifecycleTier, MovePermit, PhysicalRootHandle, ProcessSnapshot,
    PUBLICATION_LOCK_ORDER, RepresentationKind, RequestRecord, RequestState,
    causal_successor_root,
)
from djinn.tensor_process.v4.contract import V4ContractError


def _physical(epoch=1):
    return PhysicalRootHandle(
        worker_epoch="worker", arena_class_id="arena", slot_id="slot",
        slot_epoch=epoch, representation=RepresentationKind.FULL_COPY,
        backend_root="backend-root",
    )


def test_snapshot_separates_logical_and_physical_identity():
    snapshot = ProcessSnapshot("logical", 3, _physical(), LifecycleTier.RESIDENT, "plan")
    rebound = ProcessSnapshot("logical", 3, _physical(2), LifecycleTier.RESIDENT, "plan")
    assert snapshot.causal_root == rebound.causal_root
    assert snapshot.logical_version == rebound.logical_version
    assert snapshot.physical_root != rebound.physical_root


def test_request_state_machine_is_terminal_and_requires_receipt():
    pending = RequestRecord("request", "digest", "nonce")
    published = pending.transition(RequestState.PUBLISHED, receipt_handle="output")
    assert published.state is RequestState.PUBLISHED
    with pytest.raises(V4ContractError, match="invalid request transition"):
        published.transition(RequestState.FAILED)
    with pytest.raises(V4ContractError, match="requires a receipt"):
        RequestRecord("r", "d", "n", RequestState.PUBLISHED)


def test_permits_are_generation_root_and_tier_fenced():
    permit = AttemptPermit("p", 2, 9, "r", "d", "root", 4, "plan", "nonce")
    assert permit.base_version == 4
    move = MovePermit("p", 2, 10, "root", 4, LifecycleTier.RESIDENT, LifecycleTier.WARM_LOCAL, "move")
    assert move.target_tier is LifecycleTier.WARM_LOCAL
    with pytest.raises(V4ContractError, match="distinct tiers"):
        MovePermit("p", 2, 10, "root", 4, LifecycleTier.RESIDENT, LifecycleTier.RESIDENT, "move")


def test_causal_root_is_stable_and_excludes_physical_handle():
    args = dict(
        predecessor_root="root", plan_digest="plan", request_digest="request",
        next_logical_version=5, deterministic_effect_metadata={"append": 1},
    )
    assert causal_successor_root(**args) == causal_successor_root(**args)
    assert PUBLICATION_LOCK_ORDER == ("process", "ledger")
