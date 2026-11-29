"""Real remote owners remain authoritative under read-only inventory sampling."""
import concurrent.futures
import socket
import struct
import threading
import time

import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.server.resource_report import ResourceReporter
from djinn.server.session_manager import SessionState
from djinn.server.transport.protocol import MessageType
from tests.test_remote_tensor_rpc import worker  # noqa: F401
from tests.test_owner_resource_inventory import isolated as owner_inventory_environment


@pytest.fixture(autouse=True)
def _isolate_other_owner_families(owner_inventory_environment):
    """This suite exercises remote ownership; other families have their own suite."""
    yield


def report_over_wire(worker):
    body = SecureSerializer.serialize_request({})
    host, port = worker.address.rsplit(':', 1)
    with socket.create_connection((host, int(port)), timeout=2) as sock:
        sock.sendall(bytes([MessageType.RESOURCE_REPORT]) + struct.pack('>Q', len(body)) + body)

        def exact(size):
            result = bytearray()
            while len(result) < size:
                data = sock.recv(size - len(result))
                assert data, 'resource report truncated'
                result.extend(data)
            return bytes(result)

        assert exact(1)[0] == MessageType.RESOURCE_REPORT
        size = struct.unpack('>Q', exact(8))[0]
        return SecureSerializer.deserialize_response(exact(size))


@pytest.mark.parametrize('direction', ['park', 'restore'])
def test_partial_shared_install_is_incomplete_publicly_then_recovers(worker, monkeypatch, direction):
    from tests.test_remote_tensor_placement_repairs import direct
    worker.transport.server._resource_reporter = ResourceReporter('inventory-partial')
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.arange(8.), immutable=True)
        alias = x[2:6]
        survivor = b.tensor(torch.arange(8.), immutable=True)
        if direction == 'restore':
            a.park()
            b.park()
        else:
            a.park()
        record = worker.runtime.sessions[a.session_id]

        def partial(storage, flat, *, parked):
            def install():
                handle = x.handle_id
                sid, value = record.handles[handle]
                record.handles = dict(record.handles)
                record.handles[handle] = (sid, flat.as_strided(value.shape, value.stride(), value.storage_offset()))
                raise MemoryError('partial shared installation')
            return install

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime.residency, '_prepare_rebind', partial)
            assert direct(worker, b if direction == 'park' else a, direction)['status'] == 'error'
        inventory = worker.runtime.inventory()
        assert not inventory['complete'] and inventory['totals'] is None
        report = report_over_wire(worker)['storage_inventory']
        assert not report['complete'] and report['totals'] is None
        provider = report['providers']['remote_tensor']
        assert provider['scope'] == 'registered retained store/shared/live backing roots'
        assert 'quarantine-only private candidates' in provider['exclusions']
        assert all(row['reclaimable_bytes'] == 0 for row in report['storages'])
        assert torch.equal(alias.materialize(), torch.arange(8.)[2:6])
        a.close()
        assert torch.equal(survivor.materialize(), torch.arange(8.))
        assert worker.runtime.inventory()['complete']
        assert report_over_wire(worker)['storage_inventory']['complete']


@pytest.mark.parametrize('root', ['shared', 'store'])
def test_unbound_retained_roots_cannot_disappear_from_complete_sample(worker, root):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8), immutable=root == 'shared')
        if root == 'store':
            session.park()
        record = worker.runtime.sessions[session.session_id]
        handles = record.handles
        try:
            record.handles = {}
            sample = worker.runtime.inventory()
            assert not sample['complete'] and sample['totals'] is None
            assert sample['reason'] == 'unbound_retained_backing'
        finally:
            record.handles = handles
        assert worker.runtime.inventory()['complete']
        assert torch.equal(x.materialize(), torch.ones(8))


def test_retained_resident_entry_busy_state_vetoes_reclamation(worker):
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.ones(8))
        record = worker.runtime.sessions[session.session_id]
        sid, value = record.handles[x.handle_id]
        store = worker.runtime.residency.store
        store._adopt_completed_backing(state_id=sid, session_id=sid, tensor=value)
        entry = store._entries[sid]
        with entry.lock:
            entry.active_borrows = 1
            try:
                sample = worker.runtime.inventory()
                assert sample['complete'] and sample['busy']
                assert sample['storages'][0]['busy']
                assert sample['totals']['reclaimable_bytes'] == 0
            finally:
                entry.active_borrows = 0


def test_shared_alias_inventory_deduplicates_and_close_preserves_survivor(worker):
    a, b = RemoteTensorSession(worker.address), RemoteTensorSession(worker.address)
    try:
        wa = a.tensor(torch.ones(4, 4), immutable=True)
        alias = wa.t()
        wb = b.tensor(torch.ones(4, 4), immutable=True)
        a.tensor(torch.zeros(2, 4))
        assert alias.storage_id == wa.storage_id == wb.storage_id
        inventory = worker.runtime.inventory()
        assert inventory['complete']
        assert inventory['totals']['physical_storages'] == 2
        assert inventory['totals']['resident_bytes'] == 96
        shared = next(row for row in inventory['storages'] if wa.storage_id in row['storage_ids'])
        assert shared['owner_count'] == 2
        assert shared['view_count'] == 3
        assert shared['physical_bytes'] == 64
        assert shared['logical_view_bytes'] == 192
        a.close()
        inventory = worker.runtime.inventory()
        assert inventory['totals']['physical_storages'] == 1
        assert inventory['totals']['resident_bytes'] == 64
        assert inventory['storages'][0]['owner_count'] == 1
        assert torch.equal(wb.materialize(), torch.ones(4, 4))
    finally:
        a.close()
        b.close()
    assert worker.runtime.inventory()['totals']['physical_storages'] == 0


def test_parked_inventory_reports_actual_host_backing_and_public_composition(worker, monkeypatch):
    import djinn.server.persistent_state_store as stores
    monkeypatch.setattr(stores, 'peek_persistent_state_store', lambda: None)
    worker.transport.server._resource_reporter = ResourceReporter('inventory-public')
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.arange(8.0))
        session.park()
        host = worker.runtime.residency.store._entries[x.storage_id].host_tensor
        expected_pinned = host.untyped_storage().nbytes() if host.is_pinned() else 0
        inventory = worker.runtime.inventory()
        assert inventory['complete']
        assert inventory['totals']['parked_bytes'] == 32
        assert inventory['totals']['pinned_host_bytes'] == expected_pinned
        assert inventory['totals']['pageable_host_bytes'] == 32 - expected_pinned
        assert inventory['totals']['resident_bytes'] == 0
        report = report_over_wire(worker)
        assert report['status'] == 'success'
        assert report['storage_inventory']['providers']['remote_tensor']['worker_epoch'] == worker.runtime.worker_epoch
        assert report['storage_inventory']['totals']['parked_bytes'] == 32
        assert report['pinned_host']['used_bytes'] == expected_pinned
        assert report['pageable_host']['used_bytes'] == 32 - expected_pinned
        assert report['pinned_host']['capacity_bytes'] is None
    report = report_over_wire(worker)
    assert report['storage_inventory']['totals']['physical_storages'] == 0


def test_report_during_actual_park_is_nonblocking_and_unknown(worker, monkeypatch):
    import djinn.server.persistent_state_store as stores
    monkeypatch.setattr(stores, 'peek_persistent_state_store', lambda: None)
    entered, finish = threading.Event(), threading.Event()
    worker.transport.server._resource_reporter = ResourceReporter('inventory-moving')
    with RemoteTensorSession(worker.address) as session:
        session.tensor(torch.arange(8.0))
        original = worker.runtime.residency.store._copy_to_host

        def slow_copy(value):
            result = original(value)
            entered.set()
            assert finish.wait(3)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime.residency.store, '_copy_to_host', slow_copy)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                parked = pool.submit(session.park)
                try:
                    assert entered.wait(2)
                    start = time.monotonic()
                    inventory = worker.runtime.inventory()
                    assert time.monotonic() - start < .5
                    assert not inventory['complete'] and inventory['busy']
                    assert inventory['totals'] is None
                    report = report_over_wire(worker)
                    assert not report['storage_inventory']['complete']
                    assert report['storage_inventory']['totals'] is None
                finally:
                    finish.set()
                assert not parked.result(timeout=3)['failed_storages']
        assert worker.runtime.inventory()['totals']['parked_bytes'] == 32


@pytest.mark.parametrize('condition', ['active', 'borrowed', 'expired', 'revoked', 'closing', 'replaced'])
def test_owner_eligibility_is_reported_from_exact_lease(worker, condition):
    with RemoteTensorSession(worker.address) as session:
        session.tensor(torch.ones(8))
        lease = worker.runtime.sessions[session.session_id].lease
        with worker.manager.lock:
            old = (lease.resource_borrows, lease.last_heartbeat_monotonic, lease.hard_revoked, lease.state)
            try:
                if condition == 'borrowed':
                    lease.resource_borrows += 1
                elif condition == 'expired':
                    lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1
                elif condition == 'revoked':
                    lease.hard_revoked = True
                elif condition == 'closing':
                    lease.state = SessionState.CLOSE_DRAINING
                elif condition == 'replaced':
                    from dataclasses import replace
                    worker.manager.sessions[session.session_id] = replace(lease, epoch=lease.epoch + 1)
                inventory = worker.runtime.inventory()
                assert inventory['complete']
                row = inventory['storages'][0]
                assert row['owners'][0]['lease_valid'] == (condition in ('active', 'borrowed'))
                assert row['busy'] == (condition != 'active')
                assert row['reclaimable_bytes'] == 0  # CPU backing is not HBM.
            finally:
                worker.manager.sessions[session.session_id] = lease
                (lease.resource_borrows, lease.last_heartbeat_monotonic,
                 lease.hard_revoked, lease.state) = old
