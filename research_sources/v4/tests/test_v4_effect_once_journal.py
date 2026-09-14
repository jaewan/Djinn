from __future__ import annotations

import threading

import pytest

from djinn.tensor_process import ProcessAuthority, ProcessAuthorityError
from djinn.tensor_process.persistent_map import PersistentMap
from djinn.tensor_process.resources import DeviceResourceLedger
from djinn.tensor_process.v4 import V4Receipt, V4_EFFECT_ONCE_SAFETY_FUSE
from experiments.v4.authority_history_microbench import (
    _authority, _bind, _publish_one,
)
from tests.test_v4_authority_publication import BlockingBackend


def _cleanup(authority, capability, sessions, ledger):
    authority.destroy(capability)
    authority.close()
    sessions.close()
    assert ledger.inventory()["used_bytes"] == 0


def test_8192_acknowledged_requests_replay_and_teardown():
    authority, admin, publisher, sessions = _authority()
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)
    try:
        assert authority.v4_effect_once_census(capability)["max_receipts"] == (
            V4_EFFECT_ONCE_SAFETY_FUSE
        )
        for index in range(8192):
            _publish_one(
                authority=authority, capability=capability, publisher=publisher,
                ledger=ledger, plan=plan, request_id=f"r{index}",
                request_digest=f"d{index}", slot=index + 1,
            )
        census = authority.v4_effect_once_census(capability)
        assert census["request_count"] == 8192
        assert census["receipt_count"] == 8192
        assert census["output_count"] == 0
        committed = authority.v4_binding(capability).snapshot
        for index in (0, 4096, 8191):
            receipt = authority.begin_v4_attempt(
                capability, expected_root="wrong",
                request_id=f"r{index}", request_digest=f"d{index}",
            )
            assert isinstance(receipt, V4Receipt)
            assert receipt.request_id == f"r{index}"
            assert receipt.output_retained is False
            with pytest.raises(ProcessAuthorityError, match="changed retry"):
                authority.begin_v4_attempt(
                    capability, expected_root="wrong",
                    request_id=f"r{index}", request_digest="changed",
                )
        assert authority.v4_binding(capability).snapshot == committed
        journal = authority._processes[capability.process_id].v4.journal
        assert isinstance(journal.requests, PersistentMap)
        assert isinstance(journal.receipts, PersistentMap)
        assert isinstance(journal.outputs, PersistentMap)
    finally:
        _cleanup(authority, capability, sessions, ledger)


def test_acknowledgement_loss_retains_output_and_replays():
    authority, admin, publisher, sessions = _authority()
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)
    try:
        _publish_one(
            authority=authority, capability=capability, publisher=publisher,
            ledger=ledger, plan=plan, request_id="held",
            request_digest="digest", slot=1, acknowledge=False,
        )
        census = authority.v4_effect_once_census(capability)
        assert census["output_count"] == 1
        held = authority.v4_receipt(
            capability, request_id="held", request_digest="digest",
        )
        assert held is not None and held.output_retained is True
        assert authority.v4_output(capability, handle=held.output_handle).payload == b"data"
        replay = authority.begin_v4_attempt(
            capability, expected_root="wrong",
            request_id="held", request_digest="digest",
        )
        assert replay is held
        authority.acknowledge_v4_output(capability, handle=held.output_handle)
        authority.acknowledge_v4_output(capability, handle=held.output_handle)
        acked = authority.v4_receipt(
            capability, request_id="held", request_digest="digest",
        )
        assert acked is not None and acked.output_retained is False
        assert authority.v4_effect_once_census(capability)["output_count"] == 0
        assert authority.begin_v4_attempt(
            capability, expected_root="wrong",
            request_id="held", request_digest="digest",
        ) is acked
    finally:
        _cleanup(authority, capability, sessions, ledger)


def test_cancellation_and_failure_tombstones_occupy_fuse():
    authority, admin, publisher, sessions = _authority(max_receipts=1)
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)
    try:
        cancelled = authority.begin_v4_attempt(
            capability, expected_root="root-0",
            request_id="tomb", request_digest="digest",
        )
        authority.abort_v4_attempt(capability, permit=cancelled, cancelled=True)
        assert authority.v4_effect_once_census(capability)["request_count"] == 1
        with pytest.raises(ProcessAuthorityError, match="changed retry"):
            authority.begin_v4_attempt(
                capability, expected_root="root-0",
                request_id="tomb", request_digest="other",
            )
        with pytest.raises(ProcessAuthorityError, match="history capacity"):
            authority.begin_v4_attempt(
                capability, expected_root="root-0",
                request_id="other", request_digest="other",
            )
        retry = authority.begin_v4_attempt(
            capability, expected_root="root-0",
            request_id="tomb", request_digest="digest",
        )
        assert retry.permit_nonce != cancelled.permit_nonce
        authority.abort_v4_attempt(capability, permit=retry, cancelled=False)
        failed_retry = authority.begin_v4_attempt(
            capability, expected_root="root-0",
            request_id="tomb", request_digest="digest",
        )
        authority.abort_v4_attempt(capability, permit=failed_retry, cancelled=False)
        assert authority.v4_effect_once_census(capability)["request_count"] == 1
        assert authority.v4_binding(capability).snapshot.causal_root == "root-0"
    finally:
        _cleanup(authority, capability, sessions, ledger)


def test_lookup_during_publication_sees_complete_predecessor_journal():
    admin, publisher = object(), object()
    from djinn.server.session_manager import SessionManager
    from tests.test_tensor_process_contract_v2 import MemoryV2Backend
    sessions = SessionManager(vmu=None, monitor_interval_secs=60)
    ledger = DeviceResourceLedger(4096)
    backend = BlockingBackend()
    authority = ProcessAuthority(
        sessions=sessions, state_backend=MemoryV2Backend(),
        v4_administration_token=admin, v4_publication_token=publisher,
    )
    capability, plan = _bind(
        authority, admin=admin, ledger=ledger, backend=backend,
    )
    observed = {}

    def publish_second():
        _publish_one(
            authority=authority, capability=capability, publisher=publisher,
            ledger=ledger, plan=plan, request_id="live",
            request_digest="live-digest", slot=2,
        )

    try:
        backend.allow_validation.set()
        _publish_one(
            authority=authority, capability=capability, publisher=publisher,
            ledger=ledger, plan=plan, request_id="prior",
            request_digest="prior-digest", slot=1,
        )
        backend.allow_validation.clear()
        backend.validation_started.clear()
        thread = threading.Thread(target=publish_second)
        thread.start()
        assert backend.validation_started.wait(timeout=5)
        prior = authority.v4_receipt(
            capability, request_id="prior", request_digest="prior-digest",
        )
        observed["prior"] = prior
        observed["replay"] = authority.begin_v4_attempt(
            capability, expected_root="wrong",
            request_id="prior", request_digest="prior-digest",
        )
        with pytest.raises(ProcessAuthorityError, match="changed retry"):
            authority.begin_v4_attempt(
                capability, expected_root="wrong",
                request_id="prior", request_digest="changed",
            )
        with pytest.raises(ProcessAuthorityError, match="already pending"):
            authority.begin_v4_attempt(
                capability, expected_root=authority.v4_binding(capability).snapshot.causal_root,
                request_id="live", request_digest="live-digest",
            )
        backend.allow_validation.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert observed["prior"] is not None
        assert observed["replay"] is observed["prior"]
        assert observed["prior"].output_retained is False
        live = authority.v4_receipt(
            capability, request_id="live", request_digest="live-digest",
        )
        assert live is not None and live.output_retained is False
    finally:
        if not backend.allow_validation.is_set():
            backend.allow_validation.set()
        _cleanup(authority, capability, sessions, ledger)


def test_hot_path_does_not_iterate_the_journal(monkeypatch):
    authority, admin, publisher, sessions = _authority()
    ledger = DeviceResourceLedger(4096)
    capability, plan = _bind(authority, admin=admin, ledger=ledger)

    def forbid(self):
        raise AssertionError("full journal iteration")

    try:
        for index in range(32):
            _publish_one(
                authority=authority, capability=capability, publisher=publisher,
                ledger=ledger, plan=plan, request_id=f"r{index}",
                request_digest=f"d{index}", slot=index + 1,
            )
        monkeypatch.setattr(PersistentMap, "__iter__", forbid)
        monkeypatch.setattr(PersistentMap, "items", forbid)
        monkeypatch.setattr(PersistentMap, "keys", forbid)
        monkeypatch.setattr(PersistentMap, "values", forbid)
        _publish_one(
            authority=authority, capability=capability, publisher=publisher,
            ledger=ledger, plan=plan, request_id="hot",
            request_digest="hot-digest", slot=33,
        )
        census = authority.v4_effect_once_census(capability)
        assert census["request_count"] == 33
        assert census["output_count"] == 0
    finally:
        monkeypatch.undo()
        _cleanup(authority, capability, sessions, ledger)
