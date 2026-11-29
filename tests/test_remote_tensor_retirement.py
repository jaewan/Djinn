"""Explicit retirement through the real worker protocol and its failure cuts."""
import pytest
import torch

from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def test_alias_retirement_preserves_versions_and_last_backing(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(6.0))
        alias = x.view(2, 3)
        alias.add_(1)
        assert s.release(x, x) == 1  # frontend explicitly deduplicates its batch
        assert alias.remote_view.version == 1
        assert torch.equal(alias.materialize(), (torch.arange(6.0) + 1).reshape(2, 3))
        with pytest.raises(RemoteTensorV2Error, match='released|stale'):
            x.materialize()
        assert s.stats()['unique_tensor_bytes'] == 24
        assert s.release(alias) == 1
        record = worker.runtime.sessions[s.session_id]
        assert not record.handles and not record.versions
        assert not s._views and not s._versions
        assert s.stats()['unique_tensor_bytes'] == 0


def test_shared_parked_last_owner_release_never_restores(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.ones(8), immutable=True)
        alias = x.view(2, 4)
        y = b.tensor(torch.ones(8), immutable=True)
        a.park()
        b.park()
        assert a.stats()['host_reserved_bytes'] == 32
        def forbidden(*args, **kwargs):
            pytest.fail('retirement must not restore parked backing')
        monkeypatch.setattr(worker.runtime.residency, 'restore', forbidden)
        a.release(x)
        assert a.stats()['host_reserved_bytes'] == 32
        a.release(alias)
        assert worker.runtime.sessions[a.session_id].idle
        assert a.stats()['host_reserved_bytes'] == 32
        assert worker.runtime.shared[y.storage_id][1] == {id(worker.runtime.sessions[b.session_id].lease)}
        b.release(y)
        assert worker.runtime.sessions[b.session_id].idle
        assert not worker.runtime.shared and not worker.runtime.residency.parked
        assert b.stats()['host_reserved_bytes'] == 0


@pytest.mark.parametrize('malformed', ['foreign', 'duplicate', 'wrong_type', 'empty'])
def test_wire_release_validates_entire_batch(worker, malformed):
    with RemoteTensorSession(worker.address) as s, RemoteTensorSession(worker.address) as other:
        x = s.tensor(torch.ones(2))
        y = other.tensor(torch.ones(2))
        handles = {'foreign': [x.handle_id, y.handle_id], 'duplicate': [x.handle_id]*2,
                   'wrong_type': [x.handle_id, 1], 'empty': []}[malformed]
        with pytest.raises(RemoteTensorV2Error, match='release'):
            s._call('release', handles=handles)
        assert not s._ambiguous
        assert torch.equal(x.materialize(), torch.ones(2))
        assert x.handle_id in worker.runtime.sessions[s.session_id].handles


def test_release_during_capture_aborts_without_retirement(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(2))
        with pytest.raises(RemoteTensorV2Error, match='aborted'):
            with s.group():
                x.add_(1)
                with pytest.raises(RemoteTensorV2Error, match='capture'):
                    s.release(x)
        assert torch.equal(x.materialize(), torch.ones(2))
        assert x.remote_view.version == 0


def test_eager_inplace_and_out_keep_handles_at_quota(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(3))
        out = s.tensor(torch.zeros(3))
        worker.runtime.max_handles = 2
        for _ in range(4):
            assert x.add_(1) is x
            assert torch.add(x, x, out=out) is out
        assert len(worker.runtime.sessions[s.session_id].handles) == 2
        assert len(s._views) == 2
        assert torch.equal(out.materialize(), torch.full((3,), 10.0))
        assert x.remote_view.version == out.remote_view.version == 4


def test_lost_release_receipt_fences_client_without_replay(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(2))
        original = SecureSerializer.serialize_response
        fired = []
        def fail(response, *args, **kwargs):
            if 'released' in response:
                fired.append(response)
                raise RuntimeError('lost retirement receipt')
            return original(response, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(fail))
            with pytest.raises(Exception):
                s.release(x)
        assert len(fired) == 1 and fired[0]['commit_state'] == 'committed'
        assert s._ambiguous
        assert x.handle_id not in worker.runtime.sessions[s.session_id].handles
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            s.release(x)


def test_postmutation_release_failure_is_unknown_and_client_fenced(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(2))
        original = worker.runtime.install_handle_release
        serialize = SecureSerializer.serialize_response
        replies = []
        def install(*args):
            original(*args)
            raise RuntimeError('after retirement mutation')
        def capture(response, *args, **kwargs):
            if response.get('error') == 'after retirement mutation':
                replies.append(response)
            return serialize(response, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(worker.runtime, 'install_handle_release', install)
            patch.setattr(SecureSerializer, 'serialize_response', staticmethod(capture))
            with pytest.raises(RemoteTensorV2Error, match='after retirement'):
                s.release(x)
        assert replies and replies[0]['commit_state'] == 'unknown'
        assert s._ambiguous
        assert not worker.runtime.sessions[s.session_id].handles
        with pytest.raises(RemoteTensorV2Error, match='ambiguous'):
            s.stats()


def test_group_inplace_outputs_collapse_without_losing_later_references(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(3))
        with s.group():
            assert x.add_(1) is x
            y = x + x
            assert x.add_(3) is x
            z = y + x
        assert torch.equal(x.materialize(), torch.full((3,), 5.0))
        assert torch.equal(y.materialize(), torch.full((3,), 4.0))
        assert torch.equal(z.materialize(), torch.full((3,), 9.0))
        assert x.remote_view.version == 2
        assert len(worker.runtime.sessions[s.session_id].handles) == 3
        assert len(s._views) == 3
        assert s.release(x, y, z) == 3
        assert s.stats()['unique_tensor_bytes'] == 0


def test_equal_geometry_view_is_independent_handle(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(4.0))
        alias = x.view(4)
        assert alias is not x and alias.handle_id != x.handle_id
        assert alias.storage_id == x.storage_id
        s.release(alias)
        assert torch.equal(x.materialize(), torch.arange(4.0))


def test_close_waits_for_queued_release_custody(worker, monkeypatch):
    import concurrent.futures
    import threading
    import time
    from djinn.server.session_manager import SessionState

    entered, unblock = threading.Event(), threading.Event()
    original = torch.Tensor.to
    installed = []
    install = worker.runtime.install_handle_release
    def delayed(value, *args, **kwargs):
        if kwargs.get('copy') is True:
            entered.set()
            assert unblock.wait(5), 'delayed upload was not released'
        return original(value, *args, **kwargs)
    def observe(*args):
        installed.append(True)
        return install(*args)
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = b.tensor(torch.ones(2))
        lease = worker.manager.sessions[b.session_id]
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, 'to', delayed)
                patch.setattr(worker.runtime, 'install_handle_release', observe)
                upload = pool.submit(a.tensor, torch.ones(2))
                try:
                    assert entered.wait(2)
                    release = pool.submit(b.release, x)
                    deadline = time.monotonic() + 2
                    while not lease.resource_borrows and time.monotonic() < deadline:
                        if release.done():
                            release.result()
                        time.sleep(.005)
                    assert lease.resource_borrows == 1
                    close = pool.submit(worker.manager.kill_session, b.session_id,
                                        expected_epoch=b.epoch, timeout_secs=4)
                    deadline = time.monotonic() + 2
                    while lease.state is SessionState.ACTIVE and time.monotonic() < deadline:
                        time.sleep(.005)
                    assert lease.state is not SessionState.ACTIVE
                    assert not close.done()
                    assert x.handle_id in worker.runtime.sessions[b.session_id].handles
                    assert not installed
                finally:
                    unblock.set()
                upload.result(timeout=2)
                with pytest.raises(RemoteTensorV2Error):
                    release.result(timeout=2)
                close.result(timeout=2)
        assert lease.resource_borrows == 0
        assert b.session_id not in worker.runtime.sessions
        assert not installed, 'revoked queued release published after close began'
        # The existing lease retains close-only authentication after external
        # cleanup, so the client can confirm retirement without live tensors.
        b.close()
        assert b.disposal_state == 'CLOSED_CONFIRMED'
        assert b._lease_endpoint.terminal and not b._lease_finalizer.alive
