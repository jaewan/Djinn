"""Worker-wide admission for participating host payload owners.

This ledger is not RSS, locked-memory accounting, or a physical-page census.
Managed CPU storages are charged once across leases; independent byte quotas
cover specialized stores whose existing ownership counters remain authoritative.
Library temporaries and uninstrumented allocations still require the process
resource guard. A lease must outlive all uses and copies of its backing.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
import uuid
import weakref


_release_worker = None
_release_worker_lock = threading.Lock()


def _off_collector_thread(work):
    """Run a blocking release somewhere other than the thread that dropped a lease.

    `weakref.finalize` fires during garbage collection, on whichever thread
    happened to drop the last reference -- and under CPython's refcounting that
    is usually the thread doing ordinary work, including the asyncio event
    loop. Releasing a lease synchronizes its outstanding copy events, so a
    finalizer that releases inline blocks that thread for as long as the
    kernel takes: measured at 2.07 s on an event loop with a stand-in event,
    and unbounded in principle.

    One shared daemon worker keeps that cost off the collector. It is created
    lazily so a process that never drops a lease never spawns it. Returns False
    when the work could not be scheduled -- during interpreter shutdown the
    executor refuses new work -- so the caller can decide what to do instead.
    """
    global _release_worker
    try:
        with _release_worker_lock:
            if _release_worker is None:
                _release_worker = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix='host-lease-release')
        _release_worker.submit(work)
        return True
    except RuntimeError:
        # Interpreter shutting down: no new threads, and no need for them.
        return False


class HostMemoryRejected(MemoryError):
    code = 'HOST_PAYLOAD_LIMIT'


def _bytes(value):
    if type(value) is not int or value < 0:
        raise ValueError('host payload bytes must be a non-negative integer')
    return value


def cpu_storages(tensors):
    """Own complete storages, including unused bytes in a retained view."""
    result = {}
    for tensor in tensors:
        if tensor.device.type != 'cpu':
            raise ValueError('host backing must be a concrete CPU tensor')
        storage = tensor.untyped_storage()
        if storage.nbytes():
            result[storage._cdata] = storage
    return result


class HostMemoryLease:
    def __init__(self, budget, identity):
        self.budget, self.identity = budget, identity
        self._finalizer = weakref.finalize(self, budget._finalize, identity)

    def commit(self, tensors):
        self.budget._commit(self.identity, cpu_storages(tensors))
        return self

    def record_event(self, event):
        """Retain backing/charge until this issued copy has completed."""
        with self.budget._lock:
            record = self.budget._live(self.identity)
            if record['releasing']:
                raise RuntimeError('host lease is already releasing')
            record['events'].append(event)
        return self

    def transfer_pending_to_quota(self, account, nbytes):
        """Atomically turn reserved staging bytes into an owned quota charge.

        The physical allocation has not changed, so the worker-wide total must
        not dip between releasing a reservation and charging its destination.
        Only uncommitted pending bytes can move this way.
        """
        if not isinstance(account, HostQuotaAccount) or account.budget is not self.budget:
            raise ValueError("host reservation transfer requires a quota on the same budget")
        _bytes(nbytes)
        with self.budget._lock:
            record = self.budget._live(self.identity)
            quota = self.budget._quotas.get(account.identity)
            if quota is None:
                raise RuntimeError("host reservation transfer target is closed")
            if record['committed'] or record['releasing']:
                raise RuntimeError("only a live pending host reservation can transfer")
            if nbytes > record['pending']:
                raise RuntimeError("host reservation transfer exceeds pending ownership")
            record['pending'] -= nbytes
            quota['bytes'] += nbytes
            self.budget._high_water()
        return self

    def release(self):
        self.budget._release(self.identity)
        self._finalizer.detach()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class HostQuotaAccount:
    """Share admission with an existing store's aggregate owned/pending quota.

    These bytes are reported separately from independently deduplicated storage.
    The account owner must release only after its existing completion boundary.
    """
    def __init__(self, budget, owner, category):
        self.budget, self.identity = budget, uuid.uuid4().hex
        with budget._lock:
            budget._quotas[self.identity] = dict(owner=owner, category=category, bytes=0)
        self._finalizer = weakref.finalize(self, budget._drop_quota, self.identity)

    def reserve(self, nbytes):
        _bytes(nbytes)
        with self.budget._lock:
            self.budget._admit(nbytes)
            self.budget._quotas[self.identity]['bytes'] += nbytes
            self.budget._high_water()

    def release(self, nbytes):
        _bytes(nbytes)
        with self.budget._lock:
            record = self.budget._quotas[self.identity]
            if nbytes > record['bytes']:
                raise RuntimeError('host quota release exceeds ownership')
            record['bytes'] -= nbytes


class HostMemoryBudget:
    def __init__(self, limit_bytes=None):
        if limit_bytes is not None:
            _bytes(limit_bytes)
        self.limit_bytes = limit_bytes
        self._lock = threading.RLock()
        self._leases, self._storages, self._quotas = {}, {}, {}
        self._peak = 0
        self._rejections = 0

    def _total(self):
        return (sum(r['pending'] for r in self._leases.values())
                + sum(r['storage'].nbytes() for r in self._storages.values())
                + sum(r['bytes'] for r in self._quotas.values()))

    def _admit(self, extra):
        if self.limit_bytes is not None and self._total() + extra > self.limit_bytes:
            self._rejections += 1
            raise HostMemoryRejected(
                f'HOST_PAYLOAD_LIMIT: need {extra} additional bytes; '
                f'{self._total()} reserved of {self.limit_bytes}')

    def _high_water(self):
        self._peak = max(self._peak, self._total())

    def _live(self, identity):
        record = self._leases.get(identity)
        if record is None:
            raise RuntimeError('host backing lease is released or foreign')
        return record

    def reserve(self, owner, category, nbytes):
        _bytes(nbytes)
        if not isinstance(owner, str) or not owner or not isinstance(category, str) or not category:
            raise ValueError('host owner and category must be named')
        identity = uuid.uuid4().hex
        with self._lock:
            self._admit(nbytes)
            self._leases[identity] = dict(owner=owner, category=category, pending=nbytes,
                                         storages=set(), events=[], releasing=False,
                                         committed=False)
            self._high_water()
        return HostMemoryLease(self, identity)

    def retain(self, owner, category, tensors):
        """Acquire another owner of existing storage without double charging it.

        Use reserve BEFORE allocating new backing. Retain is for transfer of
        ownership and adoption of already-loaded caller tensors.
        """
        storages = cpu_storages(tensors)
        with self._lock:
            needed = sum(s.nbytes() for key, s in storages.items() if key not in self._storages)
            lease = self.reserve(owner, category, needed)
            self._commit(lease.identity, storages)
            return lease

    def quota_account(self, owner, category):
        return HostQuotaAccount(self, owner, category)

    def _commit(self, identity, storages):
        with self._lock:
            record = self._live(identity)
            if record['committed'] or record['releasing']:
                raise RuntimeError('host lease cannot be committed twice or during release')
            needed = sum(s.nbytes() for key, s in storages.items() if key not in self._storages)
            if needed > record['pending']:
                raise HostMemoryRejected('HOST_PAYLOAD_LIMIT: allocation exceeds its reservation')
            for key, storage in storages.items():
                entry = self._storages.setdefault(key, dict(storage=storage, owners=set()))
                entry['owners'].add(identity)
            record.update(pending=0, storages=set(storages), committed=True)
            self._high_water()

    def _release(self, identity):
        with self._lock:
            record = self._leases.get(identity)
            if record is None:
                return
            if record['releasing']:
                raise RuntimeError('concurrent host lease release')
            record['releasing'] = True
            events = tuple(record['events'])
        try:
            for event in events:
                event.synchronize()
        except BaseException:
            with self._lock:
                record['releasing'] = False
            # Retain both backing and charge when completion is unproved.
            raise
        with self._lock:
            for key in record['storages']:
                entry = self._storages[key]
                entry['owners'].remove(identity)
                if not entry['owners']:
                    del self._storages[key]
            del self._leases[identity]

    def _settled(self, identity):
        """True when every recorded copy for this lease has already completed.

        Conservative: an event that cannot be queried counts as outstanding, so
        an unknown event type defers rather than releasing early.
        """
        with self._lock:
            record = self._leases.get(identity)
            events = tuple(record['events']) if record else ()
        for event in events:
            query = getattr(event, 'query', None)
            try:
                if not callable(query) or not query():
                    return False
            except Exception:
                return False
        return True

    def _finalize(self, identity):
        """Release a lease nobody released explicitly, without blocking the
        thread that dropped it.

        `release()` keeps its contract -- when it returns, the charge is gone
        and the backing is free -- because callers order real work against it.
        This path has no such caller: it runs from a finalizer, so it must
        never make garbage collection wait on a GPU copy.
        """
        logger = logging.getLogger(__name__)
        if self._settled(identity):
            # Nothing outstanding, so the release cannot block; keep it here
            # rather than paying for a thread hand-off on the common path.
            try:
                self._release(identity)
            except BaseException:
                logger.exception('Host lease completion failed; ownership retained')
            return

        def deferred():
            try:
                self._release(identity)
            except BaseException:
                logging.getLogger(__name__).exception(
                    'Host lease completion failed; ownership retained')

        if not _off_collector_thread(deferred):
            # Shutdown: the process is ending and its host memory goes with it.
            # Blocking exit on an outstanding copy would be worse than leaving
            # the accounting unreconciled, so say so and let go.
            logger.warning(
                'Host lease %s dropped with copies still outstanding during '
                'interpreter shutdown; accounting left unreconciled.', identity)

    def _drop_quota(self, identity):
        with self._lock:
            self._quotas.pop(identity, None)

    def snapshot(self):
        # An RLock excludes other threads, but not a weakref finalizer invoked
        # by allocation-triggered GC on this thread. Such a finalizer can remove
        # leases, storage owners or quota accounts while a live view is iterated.
        # Copy storage backing first: finalization between copies can only drop
        # leases, so every subsequently captured lease still has backing here.
        # Do not read mutable entry['owners']; derive ownership from the captured
        # lease membership instead. Registry copies retain removed record values
        # long enough to freeze their scalars and memberships safely.
        with self._lock:
            storage_bytes = {key: entry['storage'].nbytes()
                             for key, entry in self._storages.copy().items()}
            leases = tuple((record['category'], record['pending'], tuple(record['storages']))
                           for record in self._leases.copy().values())
            quotas = tuple((record['category'], record['bytes'])
                           for record in self._quotas.copy().values())
            limit, peak, rejections = self.limit_bytes, self._peak, self._rejections

        categories, storage_categories = {}, {}
        pending_bytes = quota_bytes = 0
        for category, pending, storages in leases:
            row = categories.setdefault(category, dict(pending_bytes=0, owned_storage_bytes=0,
                                                       quota_reserved_bytes=0, leases=0))
            row['pending_bytes'] += pending
            row['leases'] += 1
            pending_bytes += pending
            for key in storages:
                storage_categories.setdefault(key, set()).add(category)
        # Count each captured storage once globally, even when its owners span
        # categories. Ignore storage whose last lease finalized before capture.
        unique_storage_bytes = 0
        for key, owners in storage_categories.items():
            nbytes = storage_bytes[key]
            unique_storage_bytes += nbytes
            for category in owners:
                categories[category]['owned_storage_bytes'] += nbytes
        for category, nbytes in quotas:
            row = categories.setdefault(category, dict(pending_bytes=0, owned_storage_bytes=0,
                                                       quota_reserved_bytes=0, leases=0))
            row['quota_reserved_bytes'] += nbytes
            quota_bytes += nbytes
        return dict(schema='host-payload-budget/1', limit_bytes=limit,
                    reserved_bytes=pending_bytes + unique_storage_bytes + quota_bytes,
                    peak_reserved_bytes=peak, unique_storage_bytes=unique_storage_bytes,
                    pending_bytes=pending_bytes, quota_reserved_bytes=quota_bytes,
                    categories=categories, category_storage_totals_may_overlap=True,
                    rejections=rejections, rss_bytes=None, physical_resident_bytes=None,
                    coverage='participating payload leases/quotas; excludes library temporaries and process overhead')


_budget = None
_budget_lock = threading.Lock()


def get_host_memory_budget():
    global _budget
    with _budget_lock:
        if _budget is None:
            raw = os.environ.get('DJINN_HOST_PAYLOAD_LIMIT_BYTES')
            _budget = HostMemoryBudget(None if raw is None else int(raw))
        return _budget
