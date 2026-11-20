"""Cleanup waiting for placement never monopolizes lease renewal authority."""
import threading

import pytest
import torch

from djinn.core.remote_tensor_contract import SCHEMA, RENEWAL_SCHEMA
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime, TensorSession
from djinn.server.session_manager import SessionManager


class ObservedLock:
    def __init__(self):
        self.lock = threading.RLock()
        self.cleanup_thread = None
        self.attempted = threading.Event()

    def acquire(self, *args, **kwargs):
        if threading.get_ident() == self.cleanup_thread:
            self.attempted.set()
        return self.lock.acquire(*args, **kwargs)

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


@pytest.fixture
def runtime():
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    value = RemoteTensorRuntime(manager, 'cpu')
    try:
        yield value
    finally:
        manager.cleanup_all()
        manager.close()


def record(runtime, sid):
    runtime.manager.create_session(session_id=sid)
    lease = runtime.manager.sessions[sid]
    lease.epoch = 1
    state = TensorSession(lease)
    runtime.sessions[sid] = state
    return state


def start_cleanup(runtime, target, lock):
    errors = []
    done = threading.Event()
    def cleanup():
        lock.cleanup_thread = threading.get_ident()
        try:
            runtime.release_lease(target.lease)
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()
    thread = threading.Thread(target=cleanup, daemon=True)
    thread.start()
    assert lock.attempted.wait(1)
    return thread, done, errors


def test_cleanup_waiting_for_mover_does_not_block_authenticated_renewal(runtime):
    target = record(runtime, 'closing')
    survivor = record(runtime, 'live')
    shared = torch.ones(4)
    key = 'shared:one'
    for state in (target, survivor):
        state.handles['view'] = (key, shared)
        state.shared.add(key)
    runtime.shared[key] = (shared, {id(target.lease), id(survivor.lease)})
    lock = runtime.lock = ObservedLock()
    lock.lock.acquire()  # A joined mover owns runtime metadata on another thread.
    thread = None
    try:
        thread, done, errors = start_cleanup(runtime, target, lock)
        assert not done.is_set()
        available = runtime.manager.lock.acquire(timeout=.2)
        assert available, 'cleanup monopolized lease authority while waiting for movement'
        try:
            reply = runtime.renew(dict(schema=SCHEMA, renewal_schema=RENEWAL_SCHEMA,
                session_id='live', epoch=1, token=survivor.token, worker_epoch=runtime.worker_epoch))
            assert reply['renewed'] is True
        finally:
            runtime.manager.lock.release()
        assert runtime.sessions['closing'] is target
    finally:
        lock.lock.release()
        if thread is not None:
            thread.join(2)
            assert not thread.is_alive()
    assert errors == []
    assert 'closing' not in runtime.sessions
    assert runtime.sessions['live'] is survivor
    assert runtime.shared[key][1] == {id(survivor.lease)}
    assert torch.equal(runtime.shared[key][0], torch.ones(4))


def test_cleanup_rechecks_completion_fault_after_wait(runtime, monkeypatch):
    import djinn.server.remote_tensor_runtime as module
    state = record(runtime, 'closing')
    lock = runtime.lock = ObservedLock()
    failed = threading.Event()
    def completion():
        if failed.is_set():
            raise RuntimeError('completion became unknown while cleanup waited')
    monkeypatch.setattr(module, 'assert_gpu_completion_known', completion)
    lock.lock.acquire()
    thread = None
    try:
        thread, done, errors = start_cleanup(runtime, state, lock)
        failed.set()
    finally:
        lock.lock.release()
        if thread is not None:
            thread.join(2)
            assert not thread.is_alive()
        failed.clear()  # No GPU work was issued; permit fixture cleanup.
    assert len(errors) == 1
    assert 'completion became unknown' in str(errors[0])
    assert runtime.sessions['closing'] is state


def test_delayed_upload_allows_other_admission_and_authenticated_renewal(worker, monkeypatch):
    import asyncio
    import concurrent.futures
    import time
    from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

    entered, release = threading.Event(), threading.Event()
    original = torch.Tensor.to
    first_copy = threading.Lock()
    def delayed(value, *args, **kwargs):
        if kwargs.get('copy') is True and not entered.is_set():
            with first_copy:
                if not entered.is_set():
                    entered.set()
                    assert release.wait(5), 'test did not release delayed upload'
        return original(value, *args, **kwargs)

    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, 'to', delayed)
                upload = pool.submit(a.tensor, torch.ones(4))
                try:
                    assert entered.wait(2)
                    queued = pool.submit(b.stats)
                    deadline = time.monotonic() + 1
                    while not worker.manager.sessions[b.session_id].resource_borrows and time.monotonic() < deadline:
                        if queued.done():
                            queued.result()  # Surface a prior transport/admission error, not a misleading lock timeout.
                        time.sleep(.005)
                    assert worker.manager.sessions[b.session_id].resource_borrows == 1, 'unrelated admission blocked behind upload metadata lock'
                    renewed = pool.submit(lambda: asyncio.run(b._lease_endpoint.renew()))
                    assert renewed.result(timeout=1) is True
                    assert not upload.done() and not queued.done()
                finally:
                    release.set()
                tensor = upload.result(timeout=2)
                queued.result(timeout=2)
            assert torch.equal(tensor.materialize(), torch.ones(4))


from tests.test_remote_tensor_rpc import worker  # noqa: E402,F401
