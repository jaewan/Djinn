"""Exact renewal is independent of mutation serialization and client custody."""
from dataclasses import replace

import asyncio
import gc
import time
import weakref

import pytest

from tests.test_remote_tensor_rpc import worker
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession, _RemoteLeaseEndpoint
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.core.remote_tensor_contract import SCHEMA, RENEWAL_SCHEMA


def test_idle_renewal_survives_ttl_without_consuming_sequence(worker):
    worker.manager.heartbeat_timeout_secs = .6
    with RemoteTensorSession(worker.address) as session:
        record = worker.runtime.sessions[session.session_id]
        sequence = record.sequence
        first = record.lease.last_heartbeat_monotonic
        with session._lock:  # renewer must not require the mutation/client lock
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                time.sleep(.01)
        assert record.lease.last_heartbeat_monotonic > first
        assert not record.lease.is_expired
        assert record.sequence == sequence
        session.stats()


@pytest.mark.parametrize('field,value', [('epoch',True),('epoch',2),('worker_epoch','other'),('token','wrong')])
def test_renewal_refuses_wrong_exact_identity(worker, field, value):
    with RemoteTensorSession(worker.address) as session:
        request = dict(session._lease_endpoint.identity, schema=SCHEMA, renewal_schema=RENEWAL_SCHEMA, op='renew')
        request[field] = value
        record = worker.runtime.sessions[session.session_id]
        before = record.lease.last_heartbeat_monotonic
        result = worker.runtime.renew(request)
        assert result['renewed'] is False
        assert record.lease.last_heartbeat_monotonic == before
        assert record.sequence == 0


def test_transient_failure_blocks_work_until_exact_ack(worker, monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as module
    with RemoteTensorSession(worker.address) as session:
        original = module._exchange
        def failed(*args, **kwargs):
            raise TimeoutError('transient')
        monkeypatch.setattr(module, '_exchange', failed)
        assert asyncio.run(session._lease_endpoint.renew()) is False
        before = session._sequence
        with pytest.raises(RemoteTensorV2Error, match='uncertain'):
            session.stats()
        assert session._sequence == before
        monkeypatch.setattr(module, '_exchange', original)
        assert asyncio.run(session._lease_endpoint.renew()) is True
        session.stats()


def test_close_stops_exact_renewal(worker):
    session = RemoteTensorSession(worker.address)
    endpoint = session._lease_endpoint
    session.close()
    assert endpoint.terminal
    assert not session._lease_finalizer.alive
    assert asyncio.run(endpoint.renew()) is False


def test_gc_does_not_leave_client_owned_by_renewer(worker):
    session = RemoteTensorSession(worker.address)
    endpoint = weakref.ref(session._lease_endpoint)
    client = weakref.ref(session)
    del session
    gc.collect()
    assert client() is None and endpoint() is None


def test_late_ack_does_not_extend_lease_from_receive_time(monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as module
    identity = dict(session_id='s',epoch=1,worker_epoch='w',token='t')
    endpoint = _RemoteLeaseEndpoint('unused:1',identity,1,1)
    now = [100.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    def exchange(*args, **kwargs):
        now[0] = 102.0
        return dict(identity,status='success',renewed=True,renewal_schema=RENEWAL_SCHEMA),0,0
    monkeypatch.setattr(module, '_exchange', exchange)
    assert asyncio.run(endpoint.renew()) is False
    with pytest.raises(RemoteTensorV2Error,match='uncertain'):
        endpoint.check()


def test_successful_renewal_is_included_in_traffic_snapshot(monkeypatch):
    import djinn.frontend.core.remote_tensor_rpc as module
    identity = dict(session_id='s', epoch=1, worker_epoch='w', token='t')
    endpoint = _RemoteLeaseEndpoint('unused:1', identity, 10, 1)
    monkeypatch.setattr(module, '_exchange', lambda *args, **kwargs: (
        dict(identity, status='success', renewed=True, renewal_schema=RENEWAL_SCHEMA),
        123, 456,
    ))
    assert asyncio.run(endpoint.renew()) is True
    assert endpoint.traffic_snapshot() == (123, 456)


def test_active_offloop_work_holding_runtime_lock_survives_several_ttls(worker, monkeypatch):
    import threading
    import torch
    # Warm Python/operator dispatch before imposing the tiny diagnostic TTL;
    # cold imports are not the long-running worker operation under test.
    with RemoteTensorSession(worker.address) as warm:
        warm.tensor(torch.ones(4)).add_(1)
    worker.manager.heartbeat_timeout_secs = .6
    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.ones(4))
        original = worker.runtime._prepare
        observed = []
        def prepare(record, request):
            prepared = original(record, request)
            if request['op'] != 'execute':
                return prepared
            def operation():
                # Model/native movers can hold this metadata lock on their
                # worker thread. Renewals must use only exact manager custody.
                with worker.runtime.lock:
                    before = record.lease.last_heartbeat_monotonic
                    time.sleep(2.0)
                    observed.append(record.lease.last_heartbeat_monotonic > before)
                    assert not record.lease.is_expired
                    return prepared.operation()
            return replace(prepared, operation=operation)
        monkeypatch.setattr(worker.runtime, '_prepare', prepare)
        value.add_(2)
        assert observed == [True]
        assert torch.equal(value.materialize(), torch.full((4,), 3.0))


def test_dead_client_expiry_and_old_renewal_cannot_touch_replacement(worker):
    worker.manager.heartbeat_timeout_secs = .3
    session = RemoteTensorSession(worker.address, session_id='replace', epoch=1)
    stale = dict(session._lease_endpoint.identity, schema=SCHEMA,
                 renewal_schema=RENEWAL_SCHEMA, op='renew')
    # Model process death: unregister and stop renewal, then wait without any
    # client operation. Explicit monitor action avoids the fixture's 60s poll.
    session._lease_endpoint.stop()
    session._lease_finalizer()
    time.sleep(.45)
    worker.manager.kill_session('replace', only_if_expired=True)
    assert worker.manager.sessions['replace'].state.value == 'cleaned'
    with RemoteTensorSession(worker.address, session_id='replace', epoch=2) as replacement:
        current = worker.manager.sessions['replace']
        before = current.last_heartbeat_monotonic
        result = worker.runtime.renew(stale)
        assert not result['renewed']
        assert current.last_heartbeat_monotonic == before
        replacement.stats()
    # The simulated dead client must not send CLOSE to the replacement epoch.
    session._closed = True


def test_close_during_inflight_renewal_cannot_reactivate_endpoint(worker, monkeypatch):
    import threading
    import djinn.frontend.core.remote_tensor_rpc as module
    session = RemoteTensorSession(worker.address)
    endpoint = session._lease_endpoint
    entered, finish = threading.Event(), threading.Event()
    original = module._exchange
    def exchange(address, body, *args, **kwargs):
        request = module.SecureSerializer.deserialize_request(body)
        if request.get('op') == 'renew':
            reply = original(address, body, *args, **kwargs)
            entered.set()
            assert finish.wait(3)
            return reply
        return original(address, body, *args, **kwargs)
    monkeypatch.setattr(module, '_exchange', exchange)
    results = []
    thread = threading.Thread(target=lambda: results.append(asyncio.run(endpoint.renew())))
    thread.start()
    try:
        assert entered.wait(2)
        session.close()
        assert endpoint.terminal
        finish.set()
        thread.join(2)
        assert not thread.is_alive()
        assert results == [False]
        assert endpoint.terminal and not session._lease_finalizer.alive
    finally:
        finish.set()
        thread.join(3)
        if not session._closed:
            session.close()


def test_worker_saturated_data_budget_and_flow_do_not_block_renewal(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        server = worker.transport.server
        budget = server._request_budget
        # A received OPEN reply can precede the server's finally cleanup.
        # Wait for that owned charge before injecting independent saturation.
        deadline = time.monotonic() + 2
        while budget.used and time.monotonic() < deadline:
            time.sleep(.001)
        assert budget.used == 0
        async def forbidden(*args, **kwargs):
            pytest.fail('bounded renewal tried to acquire data flow credits')
        original_acquire = server.flow_controller.acquire
        monkeypatch.setattr(server.flow_controller, 'acquire', forbidden)
        budget.used = budget.capacity
        try:
            assert asyncio.run(session._lease_endpoint.renew())
            assert budget.used == budget.capacity
        finally:
            budget.used = 0
            monkeypatch.setattr(server.flow_controller, 'acquire', original_acquire)
        deadline = time.monotonic() + 1
        while server._request_control_budget.used and time.monotonic() < deadline:
            time.sleep(.001)
        assert server._request_control_budget.used == 0


@pytest.mark.parametrize('extra', [{'unexpected': 'field'}, {'op': 'stats'}])
def test_nonrenewal_body_cannot_bypass_saturated_worker_budget(worker, extra):
    import djinn.frontend.core.remote_tensor_rpc as module
    with RemoteTensorSession(worker.address) as session:
        server = worker.transport.server
        request = dict(session._lease_endpoint.identity, schema=SCHEMA,
                       renewal_schema=RENEWAL_SCHEMA, op='renew')
        request.update(extra)
        record = worker.runtime.sessions[session.session_id]
        heartbeat = record.lease.last_heartbeat_monotonic
        deadline = time.monotonic() + 2
        while server._request_budget.used and time.monotonic() < deadline:
            time.sleep(.001)
        assert server._request_budget.used == 0
        server._request_budget.used = server._request_budget.capacity
        try:
            response, _, _ = module._exchange(worker.address,
                module.SecureSerializer.serialize_request(request), 2, max_response=64*1024, message_type=0x21)
            assert response.get('status') == 'error'
            assert record.lease.last_heartbeat_monotonic == heartbeat
        finally:
            server._request_budget.used = 0
        deadline = time.monotonic() + 1
        while server._request_control_budget.used and time.monotonic() < deadline:
            time.sleep(.001)
        assert server._request_control_budget.used == 0


def test_worker_unfinished_data_frames_leave_control_pool_free(worker):
    import socket
    import struct
    from contextlib import ExitStack
    with RemoteTensorSession(worker.address) as session, ExitStack() as stack:
        host, port = worker.address.rsplit(':', 1)
        for _ in range(31):
            sock = stack.enter_context(socket.create_connection((host, int(port)), timeout=2))
            sock.sendall(bytes([0x20]) + struct.pack('>Q', 1))
        server = worker.transport.server
        deadline = time.monotonic() + 2
        while server._request_budget.used < 31 * (2 * 1024**2 + 4) and time.monotonic() < deadline:
            time.sleep(.001)
        assert server._request_budget.used >= 31 * (2 * 1024**2 + 4)
        assert server._request_control_budget.used == 0
        assert asyncio.run(session._lease_endpoint.renew())
