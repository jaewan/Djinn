"""Exact lease registrations share one scheduler without retaining sessions."""
import asyncio
import gc
import threading
import time
import weakref

import pytest

from djinn.core.session_lease import SessionLeaseRenewer


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


class Endpoint:
    terminal = False

    def __init__(self, outcomes=()):
        self.calls = 0
        self.outcomes = iter(outcomes)

    async def renew(self):
        self.calls += 1
        result = next(self.outcomes, True)
        if isinstance(result, Exception):
            raise result
        return result


def test_exact_identities_do_not_collide_and_unregister_is_exact():
    renewer = SessionLeaseRenewer(interval_seconds=10)
    a, b = Endpoint(), Endpoint()
    first = ('worker-a', 'incarnation', 'same-session', 1, 'owner-a')
    second = ('worker-b', 'incarnation', 'same-session', 2, 'owner-b')
    try:
        renewer.register_exact(first, a, interval_seconds=.01)
        thread = renewer._thread
        renewer.register_exact(first, a, interval_seconds=.01)
        renewer.register_exact(second, b, interval_seconds=.01)
        assert renewer._thread is thread
        assert renewer.stats()['exact_registrations'] == 2
        with pytest.raises(RuntimeError, match='another owner'):
            renewer.register_exact(first, b)
        wait_for(lambda: a.calls and b.calls)
        assert renewer.unregister_exact(first)
        assert not renewer.unregister_exact(first)
        assert renewer.stats()['exact_registrations'] == 1
        before = b.calls
        wait_for(lambda: b.calls > before)
    finally:
        assert renewer.shutdown()


def test_registration_does_not_retain_endpoint():
    renewer = SessionLeaseRenewer(interval_seconds=10)
    endpoint = Endpoint()
    reference = weakref.ref(endpoint)
    try:
        renewer.register_exact(('key',), endpoint)
        del endpoint
        gc.collect()
        assert reference() is None
        assert renewer.stats()['exact_registrations'] == 0
    finally:
        assert renewer.shutdown()


def test_transient_refusal_and_exception_retry_until_terminal():
    renewer = SessionLeaseRenewer(interval_seconds=10)
    endpoint = Endpoint([False, RuntimeError('transient'), True])
    try:
        renewer.register_exact(('key',), endpoint, interval_seconds=.01)
        wait_for(lambda: endpoint.calls >= 3)
        assert renewer.stats()['exact_registrations'] == 1
        endpoint.terminal = True
        wait_for(lambda: renewer.stats()['exact_registrations'] == 0)
        assert renewer.stats()['renewal_failures'] >= 2
    finally:
        assert renewer.shutdown()


def test_slow_legacy_renewal_does_not_block_exact_heartbeat():
    class Legacy:
        started = threading.Event()
        finished = threading.Event()

        async def renew_remote_state_session(self, session_id, epoch=None):
            self.started.set()
            await asyncio.sleep(.25)
            self.finished.set()
            return True

    legacy, endpoint = Legacy(), Endpoint()
    renewer = SessionLeaseRenewer(interval_seconds=.02, rpc_timeout_seconds=1)
    try:
        renewer.register('legacy', legacy, epoch=1)
        renewer.register_exact(('exact',), endpoint, interval_seconds=.01)
        assert legacy.started.wait(1)
        wait_for(lambda: endpoint.calls >= 4)
        assert not legacy.finished.is_set()
        assert legacy.finished.wait(1), 'legacy RPC was improperly shortened'
    finally:
        assert renewer.shutdown()


def test_same_exact_key_never_overlaps_renewal():
    class Slow(Endpoint):
        concurrent = 0
        peak = 0

        async def renew(self):
            self.calls += 1
            self.concurrent += 1
            self.peak = max(self.peak, self.concurrent)
            try:
                await asyncio.sleep(.04)
                return True
            finally:
                self.concurrent -= 1

    endpoint = Slow()
    renewer = SessionLeaseRenewer(interval_seconds=1)
    try:
        renewer.register_exact(('key',), endpoint, interval_seconds=.005)
        wait_for(lambda: endpoint.calls >= 3)
        assert endpoint.peak == 1
    finally:
        assert renewer.shutdown()


def test_exact_timeout_is_bounded_and_shutdown_releases_pending():
    class Stuck(Endpoint):
        async def renew(self):
            self.calls += 1
            await asyncio.Event().wait()

    endpoint = Stuck()
    renewer = SessionLeaseRenewer(interval_seconds=1, rpc_timeout_seconds=.02)
    renewer.register_exact(('key',), endpoint, interval_seconds=.005)
    wait_for(lambda: endpoint.calls >= 2)
    assert renewer.shutdown(timeout=1)
    assert renewer.stats()['exact_registrations'] == 0
