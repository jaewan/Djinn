import threading

import pytest
import torch

from djinn.server.session_manager import SessionManager
from djinn.tensor_process import ProcessAuthority, ProcessAuthorityError
from djinn.tensor_process.resources import DeviceResourceLedger, ResourceTransferRequest
from djinn.tensor_process.v4 import (
    AuthorityOutputArtifact, BatchCompatibility, ExecutableKind, LifecycleTier,
    OutputHandle, PhysicalRootHandle, PreparedPublication, ProcessSnapshot,
    ProgramPlan, RepresentationKind, ResourceBounds, TerminalCompletion,
    causal_successor_root, output_artifact_id,
)
from tests.test_tensor_process_contract_v2 import MemoryV2Backend, _bundle


class Backend:
    backend_id = "publication-test"
    representation = RepresentationKind.FULL_COPY
    def topology_digest(self, snapshot): return "topology"
    def validate_snapshot(self, snapshot, plan):
        assert snapshot.plan_digest == plan.plan_digest
    def validate_successor(self, predecessor, successor, plan):
        assert successor.logical_version == predecessor.logical_version + 1
    def discard_candidate(self, snapshot): pass
    def retire_snapshot(self, predecessor, successor): pass
    def release_snapshot(self, snapshot): pass


class BlockingBackend(Backend):
    def __init__(self):
        self.validation_started = threading.Event()
        self.allow_validation = threading.Event()

    def validate_successor(self, predecessor, successor, plan):
        self.validation_started.set()
        if not self.allow_validation.wait(timeout=5):
            raise RuntimeError("validation test timed out")
        super().validate_successor(predecessor, successor, plan)


def make_plan():
    return ProgramPlan(
        "p", "g", ExecutableKind.INFERENCE_EFFECT, (), "topology", "effect",
        ("state",), (), RepresentationKind.FULL_COPY, ResourceBounds(),
        BatchCompatibility("one"), {},
    )


def test_prepared_publication_replays_opaque_output_and_transfers_quota():
    admin = object(); publisher = object(); sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(4096); backend = Backend()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
        v4_max_receipts=1,
    )
    capability = authority.create_process("owner", _bundle("publication"))
    process_id = capability.process_id
    plan = make_plan()
    old_lease = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=8)
    snapshot = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle("w", "a", "s", 0,
        RepresentationKind.FULL_COPY, "old"), LifecycleTier.RESIDENT,
        plan.plan_digest, (old_lease,),
    )
    authority.install_v4_binding(capability, plan=plan, snapshot=snapshot,
                                 backend=backend, administration_token=admin)
    permit = authority.begin_v4_attempt(
        capability, expected_root="root-0", request_id="r", request_digest="d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=8)
    output_lease = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=4)
    successor_root = causal_successor_root(
        predecessor_root="root-0", plan_digest=plan.plan_digest,
        request_digest="d", next_logical_version=1,
        deterministic_effect_metadata={"kind": "test"},
    )
    successor_lease = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output_lease, "OUTPUT", "process"),
    ))
    successor = ProcessSnapshot(
        successor_root, 1, PhysicalRootHandle("w", "a", "s", 1,
        RepresentationKind.FULL_COPY, "new"), LifecycleTier.RESIDENT,
        plan.plan_digest, successor_lease.targets[:1],
    )
    handle = OutputHandle(output_artifact_id(
        process_id=process_id, request_id="r", request_digest="d",
        successor_root=successor_root,
    ), process_id, "r", 4, LifecycleTier.RESIDENT)
    artifact = AuthorityOutputArtifact(handle, successor_lease.targets[1], b"data")
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        process_id, "r", "d", successor_root, 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt, artifact, successor_lease,
        {"kind": "test"}, TerminalCompletion.completed(),
    )
    with pytest.raises(ProcessAuthorityError, match="completion-reactor"):
        authority.publish_v4_attempt(
            capability, package=package, publication_token=object(),
        )
    published = authority.publish_v4_attempt(
        capability, package=package, publication_token=publisher,
    )
    assert published is receipt
    assert ledger.inventory()["used_bytes"] == 12
    replay = authority.begin_v4_attempt(
        capability, expected_root="wrong", request_id="r", request_digest="d",
    )
    assert replay is receipt
    assert authority.v4_output(capability, handle=handle).payload == b"data"
    with pytest.raises(ProcessAuthorityError, match="changed retry"):
        authority.begin_v4_attempt(
            capability, expected_root="wrong", request_id="r", request_digest="changed",
        )
    authority.acknowledge_v4_output(capability, handle=handle)
    authority.acknowledge_v4_output(capability, handle=handle)
    acknowledged = authority.v4_receipt(
        capability, request_id="r", request_digest="d",
    )
    assert acknowledged is not None and not acknowledged.output_retained
    forged = OutputHandle(
        "forged-artifact", handle.process_id, handle.request_id,
        handle.nbytes, handle.residency,
    )
    with pytest.raises(ProcessAuthorityError, match="stale or forged"):
        authority.acknowledge_v4_output(capability, handle=forged)
    assert authority.begin_v4_attempt(
        capability, expected_root="wrong", request_id="r", request_digest="d",
    ) is acknowledged
    committed = authority.v4_binding(capability).snapshot
    with pytest.raises(ProcessAuthorityError, match="history capacity"):
        authority.begin_v4_attempt(
            capability, expected_root=committed.causal_root,
            request_id="new", request_digest="new-digest",
        )
    assert authority.v4_binding(capability).snapshot == committed
    assert ledger.inventory()["used_bytes"] == 8
    authority.destroy(capability); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_abort_keeps_root_and_allows_new_request():
    admin = object(); sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    authority = ProcessAuthority(sessions=sessions, state_backend=MemoryV2Backend(),
                                 v4_administration_token=admin)
    cap = authority.create_process("owner", _bundle("abort")); plan = make_plan()
    snap = ProcessSnapshot("r", 0, PhysicalRootHandle("w", "a", "s", 0,
        RepresentationKind.FULL_COPY, "b"), LifecycleTier.RESIDENT, plan.plan_digest)
    authority.install_v4_binding(cap, plan=plan, snapshot=snap, backend=Backend(), administration_token=admin)
    permit = authority.begin_v4_attempt(cap, expected_root="r", request_id="a", request_digest="d")
    authority.abort_v4_attempt(cap, permit=permit, cancelled=True)
    assert authority.v4_binding(cap).snapshot.causal_root == "r"
    authority.destroy(cap); authority.close(); sessions.close()


def test_prepared_publication_rejects_untracked_extra_target():
    ledger = DeviceResourceLedger(128)
    a = ledger.reserve(category="CANDIDATE_DATA", owner="a", nbytes=4)
    b = ledger.reserve(category="OUTPUT", owner="a", nbytes=4)
    extra = ledger.reserve(category="DEVICE_SCRATCH", owner="a", nbytes=4)
    prepared = ledger.prepare_transfer((
        ResourceTransferRequest(a, "ACTIVE_DATA", "p"),
        ResourceTransferRequest(b, "OUTPUT", "p"),
        ResourceTransferRequest(extra, "DEVICE_SCRATCH", "p"),
    ))
    plan = make_plan()
    permit = __import__("djinn.tensor_process.v4.transaction", fromlist=["AttemptPermit"]).AttemptPermit(
        "p", 0, 1, "r", "d", "old", 0, plan.plan_digest, "nonce",
    )
    snap = ProcessSnapshot("new", 1, PhysicalRootHandle("w", "a", "s", 1,
        RepresentationKind.FULL_COPY, "new"), LifecycleTier.RESIDENT,
        plan.plan_digest, (prepared.targets[0],))
    handle = OutputHandle("artifact", "p", "r", 4, LifecycleTier.RESIDENT)
    artifact = AuthorityOutputArtifact(handle, prepared.targets[1], b"data")
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        "p", "r", "d", "new", 1, handle,
    )
    with pytest.raises(ValueError, match="untracked"):
        PreparedPublication(
            permit, snap, receipt, artifact, prepared, {"kind": "test"},
            TerminalCompletion.completed(),
        )
    ledger.abort_transfer(prepared)


def test_publication_recomputes_and_refuses_attacker_chosen_causal_root():
    admin = object(); publisher = object()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(128); backend = Backend()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("forged-root")); plan = make_plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=4)
    initial = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle("w", "a", "s", 0,
        RepresentationKind.FULL_COPY, "old"), LifecycleTier.RESIDENT,
        plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=initial, backend=backend,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="r", request_digest="d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=4)
    output = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=1)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output, "OUTPUT", "process"),
    ))
    forged_root = "attacker-chosen-not-causal"
    successor = ProcessSnapshot(
        forged_root, 1, PhysicalRootHandle("w", "a", "s", 1,
        RepresentationKind.FULL_COPY, "new"), LifecycleTier.RESIDENT,
        plan.plan_digest, transfer.targets[:1],
    )
    handle = OutputHandle(output_artifact_id(
        process_id=cap.process_id, request_id="r", request_digest="d",
        successor_root=forged_root,
    ), cap.process_id, "r", 1, LifecycleTier.RESIDENT)
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        cap.process_id, "r", "d", forged_root, 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], b"x"), transfer,
        {"kind": "test"}, TerminalCompletion.completed(),
    )
    with pytest.raises(Exception, match="causal root"):
        authority.publish_v4_attempt(
            cap, package=package, publication_token=publisher,
        )
    assert authority.v4_binding(cap).snapshot.causal_root == "root-0"
    authority.discard_v4_publication(
        cap, package=package, publication_token=publisher,
    )
    assert ledger.inventory()["used_bytes"] == 4
    authority.destroy(cap); authority.close(); sessions.close()


def test_publication_retains_shared_physical_lease_without_double_charge():
    admin = object(); publisher = object()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(128); backend = Backend()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("retained-lease")); plan = make_plan()
    retained = ledger.reserve(category="ACTIVE_DATA", owner="process", nbytes=4)
    initial = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle("w", "a", "s", 0,
        RepresentationKind.FULL_COPY, "old"), LifecycleTier.RESIDENT,
        plan.plan_digest, (retained,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=initial, backend=backend,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="r", request_digest="d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=4)
    output = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=4)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output, "OUTPUT", "process"),
    ))
    root = causal_successor_root(
        predecessor_root="root-0", plan_digest=plan.plan_digest,
        request_digest="d", next_logical_version=1,
        deterministic_effect_metadata={"kind": "retain"},
    )
    successor = ProcessSnapshot(
        root, 1, PhysicalRootHandle("w", "a", "s", 1,
        RepresentationKind.FULL_COPY, "new"), LifecycleTier.RESIDENT,
        plan.plan_digest, (retained, transfer.targets[0]),
    )
    handle = OutputHandle(output_artifact_id(
        process_id=cap.process_id, request_id="r", request_digest="d",
        successor_root=root,
    ), cap.process_id, "r", 4, LifecycleTier.RESIDENT)
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        cap.process_id, "r", "d", root, 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], torch.tensor([7.0])), transfer,
        {"kind": "retain"}, TerminalCompletion.completed(),
    )
    authority.publish_v4_attempt(
        cap, package=package, publication_token=publisher,
    )
    assert ledger.inventory()["used_bytes"] == 12
    view = authority.v4_output(cap, handle=handle)
    assert view.materialize_tensor().item() == 7
    authority.acknowledge_v4_output(cap, handle=handle)
    assert ledger.inventory()["used_bytes"] == 8
    with pytest.raises(ProcessAuthorityError, match="acknowledged"):
        view.materialize_tensor()
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_finalization_claim_fences_destroy_and_competing_discard():
    admin = object(); publisher = object(); backend = BlockingBackend()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(128)
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("finalization-race"))
    plan = make_plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=4)
    initial = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle("w", "a", "s", 0,
        RepresentationKind.FULL_COPY, "old"), LifecycleTier.RESIDENT,
        plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=initial, backend=backend,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="r", request_digest="d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=4)
    output = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=1)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output, "OUTPUT", "process"),
    ))
    metadata = {"kind": "race"}
    root = causal_successor_root(
        predecessor_root="root-0", plan_digest=plan.plan_digest,
        request_digest="d", next_logical_version=1,
        deterministic_effect_metadata=metadata,
    )
    successor = ProcessSnapshot(
        root, 1, PhysicalRootHandle("w", "a", "s", 1,
        RepresentationKind.FULL_COPY, "new"), LifecycleTier.RESIDENT,
        plan.plan_digest, transfer.targets[:1],
    )
    handle = OutputHandle(output_artifact_id(
        process_id=cap.process_id, request_id="r", request_digest="d",
        successor_root=root,
    ), cap.process_id, "r", 1, LifecycleTier.RESIDENT)
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        cap.process_id, "r", "d", root, 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], b"x"), transfer,
        metadata, TerminalCompletion.completed(),
    )
    result = []
    thread = threading.Thread(target=lambda: result.append(
        authority.publish_v4_attempt(
            cap, package=package, publication_token=publisher,
        )
    ))
    thread.start()
    assert backend.validation_started.wait(timeout=5)
    with pytest.raises(ProcessAuthorityError, match="finalization"):
        authority.destroy(cap)
    with pytest.raises(ProcessAuthorityError, match="stale"):
        authority.discard_v4_publication(
            cap, package=package, publication_token=publisher,
        )
    backend.allow_validation.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [receipt]
    authority.acknowledge_v4_output(cap, handle=handle)
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_active_attempt_intent_fences_destroy_and_session_cleanup():
    admin = object(); publisher = object(); backend = Backend()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(128)
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("intent-destroy-race"))
    plan = make_plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=4)
    initial = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle(
            "w", "a", "s", 0, RepresentationKind.FULL_COPY, "old",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=initial, backend=backend,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="r", request_digest="d",
    )

    with pytest.raises(ProcessAuthorityError, match="intent"):
        authority.destroy(cap)
    assert authority._processes[cap.process_id].destroying is False
    assert authority._processes[cap.process_id].v4.intent == permit
    assert ledger.inventory()["used_bytes"] == 4

    with pytest.raises(ProcessAuthorityError, match="intent"):
        authority._on_session_cleanup("intent-destroy-race")
    assert authority._processes[cap.process_id].v4.intent == permit
    assert authority.v4_binding(cap).snapshot.causal_root == "root-0"
    assert ledger.inventory()["used_bytes"] == 4

    authority.abort_v4_attempt(cap, permit=permit, cancelled=True)
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_admit_returns_permit_and_binding_or_prior_receipt():
    admin = object(); publisher = object()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(128)
    from djinn.tensor_process.v4 import V4AttemptAdmission, V4Receipt
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("admit"))
    plan = make_plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=4)
    initial = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle(
            "w", "a", "s", 0, RepresentationKind.FULL_COPY, "old",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=initial, backend=Backend(),
        administration_token=admin,
    )
    heartbeats = {"n": 0}
    real_heartbeat = authority.sessions.heartbeat

    def counting_heartbeat(*args, **kwargs):
        heartbeats["n"] += 1
        return real_heartbeat(*args, **kwargs)

    authority.sessions.heartbeat = counting_heartbeat
    before = heartbeats["n"]
    admitted = authority.admit_v4_attempt(
        cap, request_id="r", request_digest="d", expected_root="root-0",
    )
    assert isinstance(admitted, V4AttemptAdmission)
    assert admitted.permit.base_root == admitted.binding.snapshot.causal_root
    assert admitted.binding.snapshot is initial
    assert heartbeats["n"] - before == 2
    authority.abort_v4_attempt(cap, permit=admitted.permit, cancelled=True)
    with pytest.raises(ProcessAuthorityError, match="stale V4 process root"):
        authority.admit_v4_attempt(
            cap, request_id="other", request_digest="other",
            expected_root="not-the-root",
        )

    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="fresh", request_digest="fresh-d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=4)
    output = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=1)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output, "OUTPUT", "process"),
    ))
    metadata = {"kind": "admit"}
    root = causal_successor_root(
        predecessor_root="root-0", plan_digest=plan.plan_digest,
        request_digest="fresh-d", next_logical_version=1,
        deterministic_effect_metadata=metadata,
    )
    successor = ProcessSnapshot(
        root, 1, PhysicalRootHandle(
            "w", "a", "s", 1, RepresentationKind.FULL_COPY, "new",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, transfer.targets[:1],
    )
    handle = OutputHandle(output_artifact_id(
        process_id=cap.process_id, request_id="fresh", request_digest="fresh-d",
        successor_root=root,
    ), cap.process_id, "fresh", 1, LifecycleTier.RESIDENT)
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        cap.process_id, "fresh", "fresh-d", root, 1, handle,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], b"x"), transfer,
        metadata, TerminalCompletion.completed(),
    )
    published = authority.publish_v4_attempt(
        cap, package=package, publication_token=publisher,
    )
    updated = authority.acknowledge_v4_output(cap, handle=handle)
    assert isinstance(updated, V4Receipt)
    assert updated.output_handle == handle
    assert updated.output_retained is False
    again = authority.acknowledge_v4_output(cap, handle=handle)
    assert again is updated or again.output_retained is False
    replay = authority.admit_v4_attempt(
        cap, request_id="fresh", request_digest="fresh-d",
        expected_root="wrong",
    )
    assert isinstance(replay, V4Receipt)
    assert replay.output_retained is False
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0



class PublicationPlant(RuntimeError):
    """Injected cut through the physical/ledger/logical publication window."""


class PhysicalBackend(Backend):
    requires_physical_commit = True


def _lease_identity(ledger, token):
    with ledger._lock:
        lease = ledger._leases[token]
        prepared = token in ledger._prepared_lease_tokens
        return lease.category, lease.owner, prepared


def _make_physical_publication():
    admin = object()
    publisher = object()
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(4096)
    backend = PhysicalBackend()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("publication-plant"))
    plan = make_plan()
    old = ledger.reserve(category="ACTIVE_DATA", owner="old", nbytes=8)
    snapshot = ProcessSnapshot(
        "root-0", 0, PhysicalRootHandle(
            "w", "a", "s", 0, RepresentationKind.FULL_COPY, "old",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, (old,),
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=snapshot, backend=backend,
        administration_token=admin,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root="root-0", request_id="r", request_digest="d",
    )
    candidate = ledger.reserve(category="CANDIDATE_DATA", owner="attempt", nbytes=8)
    output_lease = ledger.reserve(category="OUTPUT", owner="attempt", nbytes=4)
    transfer = ledger.prepare_transfer((
        ResourceTransferRequest(candidate, "ACTIVE_DATA", "process"),
        ResourceTransferRequest(output_lease, "OUTPUT", "process"),
    ))
    metadata = {"kind": "plant"}
    successor_root = causal_successor_root(
        predecessor_root="root-0", plan_digest=plan.plan_digest,
        request_digest="d", next_logical_version=1,
        deterministic_effect_metadata=metadata,
    )
    successor = ProcessSnapshot(
        successor_root, 1, PhysicalRootHandle(
            "w", "a", "s", 1, RepresentationKind.FULL_COPY, "new",
        ),
        LifecycleTier.RESIDENT, plan.plan_digest, transfer.targets[:1],
    )
    handle = OutputHandle(output_artifact_id(
        process_id=cap.process_id, request_id="r", request_digest="d",
        successor_root=successor_root,
    ), cap.process_id, "r", 4, LifecycleTier.RESIDENT)
    receipt = __import__("djinn.tensor_process.v4", fromlist=["V4Receipt"]).V4Receipt(
        cap.process_id, "r", "d", successor_root, 1, handle,
    )
    physical = {"generation": "predecessor"}
    from djinn.tensor_process.v4.backend import PreparedPhysicalCommit
    hooks = {"commit_error": None, "rollback_error": None}

    def commit(_leases):
        physical["generation"] = "successor"
        if hooks["commit_error"] is not None:
            raise hooks["commit_error"]
        return "committed"

    def rollback():
        if hooks["rollback_error"] is not None:
            raise hooks["rollback_error"]
        physical["generation"] = "predecessor"

    physical_commit = PreparedPhysicalCommit(
        backend=backend, validate_callback=lambda *_args: None,
        commit_callback=commit, discard_callback=lambda: None,
        rollback_callback=rollback,
    )
    package = PreparedPublication(
        permit, successor, receipt,
        AuthorityOutputArtifact(handle, transfer.targets[1], b"data"),
        transfer, metadata, TerminalCompletion.completed(), physical_commit,
    )
    ctx = {
        "admin": admin, "publisher": publisher, "sessions": sessions,
        "ledger": ledger, "backend": backend, "authority": authority,
        "cap": cap, "old": old, "candidate": candidate,
        "package": package, "physical": physical, "receipt": receipt,
        "successor_root": successor_root, "handle": handle, "hooks": hooks,
    }
    return ctx


def _assert_predecessor_triple(ctx):
    authority = ctx["authority"]
    cap = ctx["cap"]
    ledger = ctx["ledger"]
    old = ctx["old"]
    candidate = ctx["candidate"]
    assert authority.v4_binding(cap).snapshot.causal_root == "root-0"
    assert ctx["physical"]["generation"] == "predecessor"
    assert _lease_identity(ledger, old.token) == ("ACTIVE_DATA", "old", False)
    assert _lease_identity(ledger, candidate.token) == (
        "CANDIDATE_DATA", "attempt", True,
    )


def _assert_successor_triple(ctx):
    authority = ctx["authority"]
    cap = ctx["cap"]
    ledger = ctx["ledger"]
    candidate = ctx["candidate"]
    assert authority.v4_binding(cap).snapshot.causal_root == ctx["successor_root"]
    assert ctx["physical"]["generation"] == "successor"
    assert _lease_identity(ledger, candidate.token) == (
        "ACTIVE_DATA", "process", False,
    )


def _assert_rollback_failed_quarantine(ctx):
    """Fail-closed terminal: no abort, no second admit, no unpublished reclaim.

    Intent and PENDING stay. Destroy also refuses while intent is active.
    That strand is the named quarantine; do not recover leases here.
    """
    authority = ctx["authority"]
    cap = ctx["cap"]
    package = ctx["package"]
    physical = package.physical_commit
    assert physical is not None
    assert not physical.allows_unpublished_lease_release()
    with pytest.raises(ProcessAuthorityError, match="failed closed"):
        authority.abort_v4_attempt(cap, permit=package.permit, cancelled=True)
    with pytest.raises(ProcessAuthorityError, match="already pending"):
        authority.begin_v4_attempt(
            cap, expected_root="root-0", request_id="r", request_digest="d",
        )
    with pytest.raises(ProcessAuthorityError, match="changed retry"):
        authority.begin_v4_attempt(
            cap, expected_root="root-0", request_id="r",
            request_digest="changed",
        )
    with pytest.raises(ProcessAuthorityError, match="active V4 intent"):
        authority.begin_v4_attempt(
            cap, expected_root="root-0", request_id="other",
            request_digest="other-d",
        )
    with pytest.raises(ProcessAuthorityError, match="failed closed"):
        authority.discard_v4_publication(
            cap, package=package, publication_token=ctx["publisher"],
            cancelled=True,
        )
    with pytest.raises(ProcessAuthorityError, match="intent or finalization"):
        authority.destroy(cap)


def _leave_rollback_failed_strand(ctx):
    # Process remains PENDING with quota held. Do not abort, reclaim, or
    # destroy; that would reopen a split or invent a second-effect recovery.
    try:
        ctx["authority"].close()
    except ProcessAuthorityError:
        pass
    ctx["sessions"].close()


def _cleanup_plant(ctx, *, abort=True):
    authority = ctx["authority"]
    cap = ctx["cap"]
    if abort:
        try:
            authority.abort_v4_attempt(
                cap, permit=ctx["package"].permit, cancelled=True,
            )
        except ProcessAuthorityError:
            pass
        try:
            ctx["ledger"].abort_transfer(ctx["package"].transfer)
        except Exception:
            pass
    authority.destroy(cap)
    authority.close()
    ctx["sessions"].close()
    assert ctx["ledger"].inventory()["used_bytes"] == 0


def test_plant_after_physical_commit_before_logical_rolls_back_triple():
    # Without rollback this cut leaves RING/physical successor while logical
    # authority still names the predecessor. The plant still throws; the
    # triple must remain the predecessor.
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    authority._v4_publication_faults["after_physical_commit"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("after physical commit"))
    )
    with pytest.raises(PublicationPlant, match="after physical commit"):
        authority.publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    _assert_predecessor_triple(ctx)
    with pytest.raises(ProcessAuthorityError, match="changed retry"):
        authority.begin_v4_attempt(
            ctx["cap"], expected_root="root-0", request_id="r",
            request_digest="changed",
        )
    authority.discard_v4_publication(
        ctx["cap"], package=ctx["package"],
        publication_token=ctx["publisher"], cancelled=True,
    )
    _cleanup_plant(ctx, abort=False)


def test_plant_after_ledger_transfer_rolls_back_triple():
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    authority._v4_publication_faults["after_ledger_transfer"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("after ledger transfer"))
    )
    with pytest.raises(PublicationPlant, match="after ledger transfer"):
        authority.publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    _assert_predecessor_triple(ctx)
    authority.discard_v4_publication(
        ctx["cap"], package=ctx["package"],
        publication_token=ctx["publisher"], cancelled=True,
    )
    _cleanup_plant(ctx, abort=False)


def test_plant_before_record_v4_install_rolls_back_triple():
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    authority._v4_publication_faults["before_logical_install"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("before record.v4"))
    )
    with pytest.raises(PublicationPlant, match="before record.v4"):
        authority.publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    _assert_predecessor_triple(ctx)
    authority.discard_v4_publication(
        ctx["cap"], package=ctx["package"],
        publication_token=ctx["publisher"], cancelled=True,
    )
    _cleanup_plant(ctx, abort=False)


def test_plant_after_record_v4_install_keeps_published_triple():
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    authority._v4_publication_faults["after_logical_install"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("after record.v4"))
    )
    published = authority.publish_v4_attempt(
        ctx["cap"], package=ctx["package"],
        publication_token=ctx["publisher"],
    )
    assert published is ctx["receipt"]
    _assert_successor_triple(ctx)
    replay = authority.begin_v4_attempt(
        ctx["cap"], expected_root="wrong", request_id="r", request_digest="d",
    )
    assert replay is ctx["receipt"]
    with pytest.raises(ProcessAuthorityError, match="changed retry"):
        authority.begin_v4_attempt(
            ctx["cap"], expected_root="wrong", request_id="r",
            request_digest="changed",
        )
    authority.acknowledge_v4_output(ctx["cap"], handle=ctx["handle"])
    _cleanup_plant(ctx, abort=False)


def test_authority_publisher_cancel_loses_to_real_publish_v4_attempt():
    from djinn.tensor_process.v4.async_runtime import (
        AuthorityCompletionPublisher, CompletionEnvelope, TransitionFuture,
    )
    from djinn.tensor_process.v4.backend import LeasePolicy
    from djinn.tensor_process.v4.contract import PublicationCandidate

    ctx = _make_physical_publication()
    authority = ctx["authority"]
    package = ctx["package"]
    entered = threading.Event()
    proceed = threading.Event()

    def wait_inside_publish():
        entered.set()
        assert proceed.wait(timeout=5)

    authority._v4_publication_faults["after_physical_commit"] = wait_inside_publish
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability=ctx["cap"],
        publication_token=ctx["publisher"],
        attempt_permit=package.permit,
        build_package=lambda envelope: package,
    )
    envelope = CompletionEnvelope(
        make_plan(),
        PublicationCandidate(
            ctx["successor_root"], ctx["handle"].artifact_id, package.terminal,
        ),
        {},
        None,
        package.successor.resource_leases,
        package.terminal,
        package.physical_commit,
        package.successor,
        (
            LeasePolicy.swapped(
                ctx["candidate"], target_category="ACTIVE_DATA",
                target_owner="process",
            ),
        ),
    )
    future = TransitionFuture()
    assert future._mark_submitted() is True
    assert future._begin_commit() is True
    outcome = []

    def run():
        try:
            committed = publisher(envelope)
            outcome.append(("ok", committed))
            future._finish(result=committed)
        except BaseException as exc:
            outcome.append(("err", exc))
            future._finish(exception=exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(timeout=5)
    assert future.cancel() is False
    proceed.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome[0][0] == "ok"
    _assert_successor_triple(ctx)
    replay = authority.begin_v4_attempt(
        ctx["cap"], expected_root="wrong", request_id="r", request_digest="d",
    )
    assert replay is ctx["receipt"]
    authority.acknowledge_v4_output(ctx["cap"], handle=ctx["handle"])
    _cleanup_plant(ctx, abort=False)



def test_ledger_rollback_throw_still_rolls_physical():
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    ledger = ctx["ledger"]
    original = ledger._rollback_prevalidated_transfer_locked

    def boom(prepared):
        original(prepared)
        raise PublicationPlant("ledger rollback after restore")

    ledger._rollback_prevalidated_transfer_locked = boom
    authority._v4_publication_faults["after_ledger_transfer"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("after ledger transfer"))
    )
    with pytest.raises(PublicationPlant, match="after ledger transfer"):
        authority.publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    assert ctx["physical"]["generation"] == "predecessor"
    assert authority.v4_binding(ctx["cap"]).snapshot.causal_root == "root-0"
    with pytest.raises(ProcessAuthorityError, match="failed closed"):
        authority.discard_v4_publication(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"], cancelled=True,
        )
    assert _lease_identity(ledger, ctx["old"].token) == ("ACTIVE_DATA", "old", False)
    _assert_rollback_failed_quarantine(ctx)
    _leave_rollback_failed_strand(ctx)


def test_physical_rollback_throw_fail_closes_discard_lease_release():
    ctx = _make_physical_publication()
    authority = ctx["authority"]
    physical = ctx["physical"]
    ctx["hooks"]["rollback_error"] = PublicationPlant("physical rollback refused")
    authority._v4_publication_faults["after_physical_commit"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("after physical commit"))
    )
    with pytest.raises(PublicationPlant, match="after physical commit"):
        authority.publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    assert physical["generation"] == "successor"
    assert authority.v4_binding(ctx["cap"]).snapshot.causal_root == "root-0"
    used_before = ctx["ledger"].inventory()["used_bytes"]
    with pytest.raises(ProcessAuthorityError, match="failed closed"):
        authority.discard_v4_publication(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"], cancelled=True,
        )
    assert ctx["ledger"].inventory()["used_bytes"] == used_before
    assert _lease_identity(ctx["ledger"], ctx["candidate"].token) == (
        "CANDIDATE_DATA", "attempt", True,
    )
    _assert_rollback_failed_quarantine(ctx)
    _leave_rollback_failed_strand(ctx)


def test_commit_callback_mutation_then_raise_rolls_back():
    ctx = _make_physical_publication()
    physical = ctx["physical"]

    ctx["hooks"]["commit_error"] = PublicationPlant("commit mutated then raised")
    with pytest.raises(PublicationPlant, match="commit mutated"):
        ctx["authority"].publish_v4_attempt(
            ctx["cap"], package=ctx["package"],
            publication_token=ctx["publisher"],
        )
    _assert_predecessor_triple(ctx)
    ctx["authority"].discard_v4_publication(
        ctx["cap"], package=ctx["package"],
        publication_token=ctx["publisher"], cancelled=True,
    )
    _cleanup_plant(ctx, abort=False)


def test_authority_publisher_cancel_and_abort_after_physical_are_consistent():
    from djinn.tensor_process.v4.async_runtime import (
        AuthorityCompletionPublisher, CompletionEnvelope, TransitionFuture,
    )
    from djinn.tensor_process.v4.backend import LeasePolicy
    from djinn.tensor_process.v4.contract import PublicationCandidate

    ctx = _make_physical_publication()
    authority = ctx["authority"]
    package = ctx["package"]
    entered = threading.Event()
    proceed = threading.Event()

    def wait_inside_publish():
        entered.set()
        assert proceed.wait(timeout=5)

    authority._v4_publication_faults["after_physical_commit"] = wait_inside_publish
    publisher = AuthorityCompletionPublisher(
        authority=authority, capability=ctx["cap"],
        publication_token=ctx["publisher"],
        attempt_permit=package.permit,
        build_package=lambda envelope: package,
    )
    envelope = CompletionEnvelope(
        make_plan(),
        PublicationCandidate(
            ctx["successor_root"], ctx["handle"].artifact_id, package.terminal,
        ),
        {},
        None,
        package.successor.resource_leases,
        package.terminal,
        package.physical_commit,
        package.successor,
        (
            LeasePolicy.swapped(
                ctx["candidate"], target_category="ACTIVE_DATA",
                target_owner="process",
            ),
        ),
    )
    future = TransitionFuture()
    assert future._mark_submitted() is True
    assert future._begin_commit() is True
    outcome = []

    def run():
        try:
            committed = publisher(envelope)
            outcome.append(("ok", committed))
            future._finish(result=committed)
        except BaseException as exc:
            outcome.append(("err", exc))
            future._finish(exception=exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(timeout=5)
    assert future.cancel() is False
    abort_error = []

    def abort():
        try:
            authority.abort_v4_attempt(
                ctx["cap"], permit=package.permit, cancelled=True,
            )
            abort_error.append(None)
        except BaseException as exc:
            abort_error.append(exc)

    aborter = threading.Thread(target=abort)
    aborter.start()
    proceed.set()
    thread.join(timeout=5)
    aborter.join(timeout=5)
    assert not thread.is_alive() and not aborter.is_alive()
    assert outcome[0][0] == "ok"
    assert isinstance(abort_error[0], ProcessAuthorityError)
    _assert_successor_triple(ctx)
    ctx["authority"].acknowledge_v4_output(ctx["cap"], handle=ctx["handle"])
    _cleanup_plant(ctx, abort=False)


def test_executor_cancel_before_cas_aborts_to_predecessor():
    from djinn.core.continuation_bundle import build_continuation
    from djinn.tensor_process.v4 import (
        AsyncTransitionExecutor, AuthorityAttemptContext,
        AuthorityCompletionPublisher, ProgramArena, RingResidencyArena,
        SpecializedIssuanceStrategy, TransferEngine,
        canonical_cpu_request_digest,
    )
    from tests.test_v4_async_specialized import _fixture

    gate = threading.Event()
    seed_tensor, backend_type, plan, bind_options, executable, producer = _fixture(
        "ring", gate=gate,
    )
    ledger = DeviceResourceLedger(plan.resource_bounds.active_data_bytes + 4096)
    backend = backend_type(ledger=ledger)
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher_token = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher_token,
    )
    cap = authority.create_process("owner", _bundle("cancel-before-cas"))
    predecessor = backend.bind(
        process_id=cap.process_id, plan=plan,
        bundle=build_continuation(
            session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
            metadata={"schema": "ring"}, version=0, produced_by="plant",
        ),
        **bind_options,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=predecessor, backend=backend,
        administration_token=admin,
    )
    request_inputs = {"delta": torch.tensor([9.0])}
    digest = canonical_cpu_request_digest(request_inputs)
    permit = authority.begin_v4_attempt(
        cap, expected_root=predecessor.causal_root,
        request_id="r", request_digest=digest,
    )
    transfer_engine = TransferEngine(device="cpu", owner="ingress", ledger=ledger)
    transfer_engine.warm(request_inputs)
    ingress = transfer_engine.receive_bound(request_inputs, permit=permit)
    handle_box = []

    def build_package(envelope):
        from djinn.tensor_process.v4 import (
            AuthorityOutputArtifact, OutputHandle, PreparedPublication, V4Receipt,
            output_artifact_id, LifecycleTier,
        )
        successor = envelope.successor_snapshot
        output = envelope.outputs["response"]
        transfer, output_target = envelope.attempt_resources.prepare_output(
            process_id=cap.process_id,
        )
        handle = OutputHandle(
            output_artifact_id(
                process_id=cap.process_id, request_id=permit.request_id,
                request_digest=permit.request_digest,
                successor_root=successor.causal_root,
            ),
            cap.process_id, permit.request_id, output.nbytes,
            LifecycleTier.RESIDENT,
        )
        handle_box.append(handle)
        receipt = V4Receipt(
            cap.process_id, permit.request_id, permit.request_digest,
            successor.causal_root, successor.logical_version, handle,
        )
        return PreparedPublication(
            permit, successor, receipt,
            AuthorityOutputArtifact(handle, output_target, output),
            transfer, {"kind": "ring"}, envelope.terminal,
            envelope.physical_commit,
        )

    publisher = AuthorityCompletionPublisher(
        authority=authority, capability=cap,
        publication_token=publisher_token, attempt_permit=permit,
        build_package=build_package,
    )
    program = ProgramArena(
        arena_id="program-ring", executable=executable,
        allow_unsealed_for_tests=True,
    )
    runtime = AsyncTransitionExecutor(
        program=program, device="cpu", ledger=ledger,
        issuance_strategy=SpecializedIssuanceStrategy(
            backend=backend, producer=producer,
        ),
    )
    future = runtime.submit(
        process_id=cap.process_id, ingress=ingress, publisher=publisher,
        attempt_context=AuthorityAttemptContext(permit, predecessor, {"kind": "ring"}),
    )
    assert future.wait_submitted(timeout=2)
    assert future.cancel() is True
    # Cancel won before reactor CAS. Abort is the real unpublished closer.
    # A package handle does not exist until publish; ACK cannot be required
    # without parking after physical, which is after CAS.
    authority.abort_v4_attempt(cap, permit=permit, cancelled=True)
    gate.set()
    with pytest.raises(Exception):
        future.result(timeout=5)
    assert authority.v4_binding(cap).snapshot.causal_root == predecessor.causal_root
    if handle_box:
        with pytest.raises(ProcessAuthorityError):
            authority.acknowledge_v4_output(cap, handle=handle_box[0])
    runtime.close()
    transfer_engine.close()
    program.close()
    authority.destroy(cap)
    authority.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_ring_backend_plants_restore_predecessor_and_dirty_repair():
    from djinn.core.continuation_bundle import build_continuation
    from djinn.tensor_process.v4 import RingResidencyArena
    from tests.test_v4_ring import _produced, _ring_package

    seed_tensor = torch.arange(3, dtype=torch.float32)
    capacity = 8
    arena = RingResidencyArena()
    topo = arena.topology_digest_for(
        capacity=capacity, dtype=seed_tensor.dtype, block_records=4,
    )
    plan = ProgramPlan(
        "ring-plant", "g", ExecutableKind.INFERENCE_EFFECT, (), topo, "e",
        (), (), RepresentationKind.RING,
        ResourceBounds(
            active_data_bytes=2 * capacity * seed_tensor.element_size(),
            candidate_data_bytes=6 * seed_tensor.element_size(),
        ), BatchCompatibility("ring"),
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    ledger = DeviceResourceLedger(4096)
    arena = RingResidencyArena(ledger=ledger)
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("ring-plant"))
    seed = build_continuation(
        session_id="s", continuation_id="c", tensors={"cache": seed_tensor},
        metadata={"schema": "ring-test"}, version=0, produced_by="ring-test",
    )
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=seed, capacity=capacity,
        block_records=4,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena, administration_token=admin,
    )
    predecessor_root = root.causal_root
    for cut in (
        "after_physical_commit", "after_ledger_transfer", "before_logical_install",
    ):
        permit = authority.begin_v4_attempt(
            cap, expected_root=predecessor_root, request_id=f"r-{cut}",
            request_digest=f"d-{cut}",
        )
        candidate = arena.prepare(
            permit=permit, predecessor=authority.v4_binding(cap).snapshot,
            plan=plan,
            produced=_produced(plan, permit, torch.tensor([99., 99., 99., 99., 99., 99.])),
            deterministic_effect_metadata={"kind": "ring"},
        )
        package = _ring_package(
            arena=arena, ledger=ledger, cap=cap, permit=permit,
            candidate=candidate, effect={"kind": "ring"},
        )
        authority._v4_publication_faults[cut] = (
            lambda cut=cut: (_ for _ in ()).throw(PublicationPlant(cut))
        )
        with pytest.raises(PublicationPlant, match=cut):
            authority.publish_v4_attempt(
                cap, package=package, publication_token=publisher,
            )
        assert authority.v4_binding(cap).snapshot.causal_root == predecessor_root
        assert torch.equal(arena.snapshot_tensor(cap.process_id), seed_tensor)
        dirty = arena._state[cap.process_id].dirty_blocks
        assert dirty
        authority._v4_publication_faults.pop(cut, None)
        authority.abort_v4_attempt(cap, permit=permit, cancelled=True)
        arena.discard_candidate(package.successor)
        try:
            ledger.abort_transfer(package.transfer)
        except Exception:
            pass
    permit = authority.begin_v4_attempt(
        cap, expected_root=predecessor_root, request_id="r-final",
        request_digest="d-final",
    )
    assert arena._state[cap.process_id].dirty_blocks
    candidate = arena.prepare(
        permit=permit, predecessor=authority.v4_binding(cap).snapshot,
        plan=plan, produced=_produced(plan, permit, torch.tensor([7.])),
        deterministic_effect_metadata={"kind": "ring"},
    )
    package = _ring_package(
        arena=arena, ledger=ledger, cap=cap, permit=permit,
        candidate=candidate, effect={"kind": "ring"},
    )
    authority.publish_v4_attempt(cap, package=package, publication_token=publisher)
    live = arena.snapshot_tensor(cap.process_id)
    assert 99. not in live.tolist()
    assert live[-1].item() == 7.
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_paged_backend_plants_restore_predecessor_and_descriptor_repair():
    from tests.test_v4_paged_kv import _paged_produced, _plan, _seed
    from djinn.tensor_process.v4 import PagedKVResidencyArena
    from tests.test_v4_ring import _ring_package

    seed = torch.arange(4, dtype=torch.float32)
    capacity, block_records, spare_blocks = 8, 4, 2
    arena_probe = PagedKVResidencyArena()
    plan = _plan(
        arena_probe, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=4,
    )
    ledger = DeviceResourceLedger(plan.resource_bounds.active_data_bytes + 64)
    arena = PagedKVResidencyArena(ledger=ledger)
    plan = _plan(
        arena, seed, capacity=capacity, block_records=block_records,
        spare_blocks=spare_blocks, max_delta=4,
    )
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    admin, publisher = object(), object()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    cap = authority.create_process("owner", _bundle("paged-plant"))
    root = arena.bind(
        process_id=cap.process_id, plan=plan, bundle=_seed(seed),
        capacity=capacity, block_records=block_records, spare_blocks=spare_blocks,
    )
    authority.install_v4_binding(
        cap, plan=plan, snapshot=root, backend=arena, administration_token=admin,
    )
    predecessor_root = root.causal_root
    permit = authority.begin_v4_attempt(
        cap, expected_root=predecessor_root, request_id="r", request_digest="d",
    )
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_paged_produced(arena, root, plan, permit, torch.tensor([4., 5., 6., 7.])),
        deterministic_effect_metadata={"kind": "ring"},
    )
    package = _ring_package(
        arena=arena, ledger=ledger, cap=cap, permit=permit,
        candidate=candidate, effect={"kind": "ring"},
    )
    authority._v4_publication_faults["after_physical_commit"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("paged physical"))
    )
    with pytest.raises(PublicationPlant, match="paged physical"):
        authority.publish_v4_attempt(
            cap, package=package, publication_token=publisher,
        )
    assert authority.v4_binding(cap).snapshot.causal_root == predecessor_root
    assert torch.equal(arena.snapshot_tensor(cap.process_id), seed)
    dirty = arena._state[cap.process_id].inactive_descriptor_dirty
    assert dirty
    authority.abort_v4_attempt(cap, permit=permit, cancelled=True)
    arena.discard_candidate(package.successor)
    try:
        ledger.abort_transfer(package.transfer)
    except Exception:
        pass
    permit2 = authority.begin_v4_attempt(
        cap, expected_root=predecessor_root, request_id="r2", request_digest="d2",
    )
    next_candidate = arena.prepare(
        permit=permit2, predecessor=authority.v4_binding(cap).snapshot,
        plan=plan,
        produced=_paged_produced(
            arena, authority.v4_binding(cap).snapshot, plan, permit2,
            torch.tensor([8.]),
        ),
        deterministic_effect_metadata={"kind": "ring"},
    )
    assert next_candidate.descriptor_repair_bytes > 0
    authority.abort_v4_attempt(cap, permit=permit2, cancelled=True)
    arena.discard_candidate(next_candidate.successor)
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_append_backend_plants_restore_pages_so_second_commit_is_not_empty():
    from tests.test_v4_append_extent import _arena, _inputs, _package, _produced

    arena, plan, spec, root, authority, cap, publisher, sessions, ledger = _arena(
        metered=True,
    )
    permit = authority.begin_v4_attempt(
        cap, expected_root=root.causal_root, request_id="r", request_digest="d",
    )
    effect = {"kind": "append"}
    candidate = arena.prepare(
        permit=permit, predecessor=root, plan=plan,
        produced=_produced(plan, permit, _inputs(0, 3)),
        deterministic_effect_metadata=effect,
    )
    package = _package(arena, ledger, cap, permit, candidate, effect)
    authority._v4_publication_faults["before_logical_install"] = (
        lambda: (_ for _ in ()).throw(PublicationPlant("append before logical"))
    )
    with pytest.raises(PublicationPlant, match="append before logical"):
        authority.publish_v4_attempt(
            cap, package=package, publication_token=publisher,
        )
    assert authority.v4_binding(cap).snapshot.causal_root == root.causal_root
    binding = arena._bindings[cap.process_id]
    assert binding.causal_root == root.causal_root
    attempt = candidate.attempt
    assert attempt._pages, "rollback must restore attempt pages emptied by _take_pages"
    # PreparedPhysicalCommit returns to validated; a second commit_callback
    # without validate must not install empty pages.
    package.physical_commit.commit_callback(package.successor.resource_leases)
    assert binding.engine._pages
    package.physical_commit.rollback_callback()
    authority.discard_v4_publication(
        cap, package=package, publication_token=publisher, cancelled=True,
    )
    authority.destroy(cap); authority.close(); sessions.close()
    assert ledger.inventory()["used_bytes"] == 0
