"""Authenticated worker diagnostic collection stays outside request custody."""
import asyncio

import pytest

from djinn.core import remote_tensor_profile as profile
from djinn.core.remote_tensor_contract import SCHEMA
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.server.gpu_serialization import gpu_guard_owned_by_current_task
from tests.test_remote_tensor_rpc import worker


def dispatch(worker, session, **fields):
    request = dict(schema=SCHEMA, op='stats', session_id=session.session_id,
                   epoch=session.epoch, sequence=session._sequence,
                   **session._credentials)
    request.update(fields)
    return asyncio.run_coroutine_threadsafe(
        worker.transport.server._handle_remote_tensor(request),
        worker.transport._loop).result(timeout=5)


def test_worker_profile_flush_runs_after_authenticated_stats_releases_custody(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as session:
        lease = worker.manager.sessions[session.session_id]
        calls = []
        async def flush(timeout):
            assert not gpu_guard_owned_by_current_task()
            assert lease.resource_borrows == 0
            calls.append(timeout)
            return {'complete': True, 'pending_events': 0}
        monkeypatch.setattr(profile, 'enabled', lambda: True)
        monkeypatch.setattr(profile, 'flush_async', flush)
        response = dispatch(worker, session, profile_flush_timeout=.1)
        assert response['status'] == 'success'
        assert response['worker_profile_flush']['complete']
        assert calls == [.1]


@pytest.mark.parametrize('fields,enabled', [
    ({'op': 'close', 'profile_flush_timeout': .1}, True),
    ({'_profile_tag': 'measured', 'profile_flush_timeout': .1}, True),
    ({'profile_flush_timeout': True}, True),
    ({'profile_flush_timeout': None}, True),
    ({'profile_flush_timeout': float('nan')}, True),
    ({'profile_flush_timeout': float('inf')}, True),
    ({'profile_flush_timeout': -.1}, True),
    ({'profile_flush_timeout': 1.1}, True),
    ({'profile_flush_timeout': 10**400}, True),
    ({'profile_flush_timeout': -(10**400)}, True),
    ({'profile_flush_timeout': .1}, False),
])
def test_worker_profile_flush_rejects_wrong_scope_and_invalid_bound(worker, monkeypatch, fields, enabled):
    with RemoteTensorSession(worker.address) as session:
        async def unexpected(_):
            raise AssertionError('invalid diagnostic request reached sink')
        monkeypatch.setattr(profile, 'enabled', lambda: enabled)
        monkeypatch.setattr(profile, 'flush_async', unexpected)
        record = worker.runtime.sessions[session.session_id]
        before = record.sequence
        response = dispatch(worker, session, **fields)
        assert response['error'] == 'invalid remote profile flush request'
        assert record.sequence == before
        assert record.lease.resource_borrows == 0


@pytest.mark.parametrize('fields', [{'token': 'foreign'}, {'sequence': 999}])
def test_worker_profile_flush_requires_successful_authorized_stats(worker, monkeypatch, fields):
    with RemoteTensorSession(worker.address) as session:
        async def unexpected(_):
            raise AssertionError('refused request reached sink')
        monkeypatch.setattr(profile, 'enabled', lambda: True)
        monkeypatch.setattr(profile, 'flush_async', unexpected)
        response = dispatch(worker, session, profile_flush_timeout=.1, **fields)
        assert response['status'] == 'error'
        assert 'worker_profile_flush' not in response
