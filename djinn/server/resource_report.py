"""Read-only owner inventories and qualified worker resource observations.

Providers remain authoritative. A report samples them independently; it is not
an atomic placement promise and never allocates storage to discover an owner.
"""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
import weakref
from typing import Any, Dict


_BYTE_FIELDS = ('physical_bytes', 'resident_bytes', 'parked_bytes', 'mixed_role_bytes', 'pinned_host_bytes',
                'pageable_host_bytes', 'logical_view_bytes', 'reclaimable_bytes')


def physical_backing_id(tensor):
    """Opaque sample identity, scoped by reporter process epoch (not durable)."""
    token = f'{tensor.device}:{tensor.untyped_storage()._cdata}'
    return hashlib.sha256(token.encode('ascii')).hexdigest()


def inventory_totals(storages):
    return dict(physical_storages=len(storages), **{
        key: sum(row.get(key, 0) or 0 for row in storages) for key in _BYTE_FIELDS
    })


def _persistent_inventory():
    from .persistent_state_store import peek_persistent_state_store
    store = peek_persistent_state_store()
    if store is None:
        return dict(schema='djinn.owner-inventory/1', owner='persistent_state',
                    complete=True, busy=False, storages=[], totals=inventory_totals([]),
                    initialized=False)
    return store.resource_inventory()


class ResourceReporter:
    def __init__(self, worker_id: str) -> None:
        self.worker_id = worker_id
        self._generation = 0
        self.process_epoch = uuid.uuid4().hex
        self._lock = threading.Lock()
        from .owner_resource_inventory import vmu_inventory, model_inventory, kv_inventory
        self._providers = {'persistent_state': _persistent_inventory,
                           'vmu': vmu_inventory, 'models': model_inventory, 'kv': kv_inventory}

    def register_provider(self, owner, callback):
        """Register observation only; bound methods do not retain storage owners."""
        if type(owner) is not str or not owner or not callable(callback):
            raise ValueError('inventory provider needs a name and callable')
        reference = weakref.WeakMethod(callback) if getattr(callback, '__self__', None) is not None else callback
        with self._lock:
            self._providers[owner] = reference

    def unregister_provider(self, owner):
        with self._lock:
            return self._providers.pop(owner, None) is not None

    def sample(self, server) -> Dict[str, Any]:
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        started = time.time()
        with self._lock:
            self._generation += 1
            generation = self._generation
            providers = list(self._providers.items())
        inventories, physical, conflicts = {}, {}, []
        complete = True
        for owner, reference in providers:
            callback = reference() if isinstance(reference, weakref.WeakMethod) else reference
            try:
                if callback is None:
                    raise RuntimeError('inventory owner no longer exists')
                if owner == 'models':
                    from .owner_resource_inventory import model_inventory
                    sample = callback(server) if callback is model_inventory else callback()
                else:
                    sample = callback()
                if type(sample) is not dict or type(sample.get('storages')) is not list:
                    raise ValueError('invalid owner inventory')
                inventories[owner] = sample
                complete = complete and sample.get('complete') is True
                staged = []
                for original in sample['storages']:
                    row = dict(original)
                    key = row.get('physical_id')
                    if type(key) is not str or not key:
                        raise ValueError('inventory lacks physical identity')
                    storage_ids = row.get('storage_ids', [])
                    if type(storage_ids) is not list or any(type(sid) is not str for sid in storage_ids):
                        raise ValueError('invalid inventory storage identities')
                    for field in _BYTE_FIELDS:
                        if type(row.get(field, 0)) is not int or row.get(field, 0) < 0:
                            raise ValueError('invalid inventory byte count')
                    # Missing ownership qualification never grants reclamation.
                    if (row.get('busy') is not False or sample.get('busy') is not False
                            or sample.get('complete') is not True):
                        row['reclaimable_bytes'] = 0
                    row['providers'] = [owner]
                    staged.append((key, row))
                # A malformed later row must not leave an earlier row granting
                # capacity on behalf of a provider classified unavailable.
                for key, row in staged:
                    if key not in physical:
                        physical[key] = row
                    else:
                        prior = physical[key]
                        prior['providers'].append(owner)
                        # Cross-provider sampling can race a placement change.
                        fields = ('physical_bytes', 'device', 'residency',
                                  'pinned_host_bytes', 'pageable_host_bytes')
                        if any(prior.get(field) != row.get(field) for field in fields):
                            conflicts.append(key)
                            complete = False
                            prior['sample_conflict'] = True
                        prior['busy'] = prior.get('busy', True) or row.get('busy', True)
                        prior['reclaimable_bytes'] = (0 if prior['busy'] or prior.get('sample_conflict')
                            else min(prior.get('reclaimable_bytes', 0), row.get('reclaimable_bytes', 0)))
                        prior['storage_ids'] = sorted(set(prior.get('storage_ids', [])) | set(row.get('storage_ids', [])))
                        # Without global view IDs, the two providers may name
                        # the same logical view. Keep their logical metrics only
                        # in individual provider snapshots, not arbitrary sums.
                        for field in ('logical_view_bytes', 'view_count', 'owner_count', 'owners'):
                            prior[field] = None
                        prior['logical_metrics_complete'] = False
            except Exception as error:
                complete = False
                inventories[owner] = dict(complete=False, busy=True, storages=[], totals=None,
                                         error_type=type(error).__name__)
        storages = list(physical.values())
        if not complete:
            # An unavailable provider can own an alias of an observed backing.
            # Its missing activity/borrow veto must not become reclaimability.
            # Preserve provider snapshots and observed occupancy, but grant no
            # aggregate reclamation until all registered owners are sampled.
            for row in storages:
                row['reclaimable_bytes'] = 0
        observed = inventory_totals(storages)
        logical_complete = all(row.get('logical_metrics_complete', True) for row in storages)
        if not logical_complete:
            observed['logical_view_bytes'] = None
        hbm_total = hbm_free = hbm_allocated = 0
        hbm_available = None
        hbm_known = False
        hbm_error = None
        try:
            import torch
            hbm_available = bool(torch.cuda.is_available())
            if hbm_available:
                free, total = torch.cuda.mem_get_info(0)
                allocated = torch.cuda.memory_allocated(0)
                hbm_free, hbm_total, hbm_allocated = free, total, allocated
                hbm_known = True
        except Exception as error:
            # Preserve legacy numeric fields, but never present their default
            # zeros (or a partial query) as a successful HBM observation.
            hbm_error = dict(type=type(error).__name__, message=str(error))
        model_keys, model_keys_complete = [], True
        try:
            from . import model_cache_v23
            cache = model_cache_v23._global_cache
            if cache is not None:
                if cache.lock.acquire(blocking=False):
                    try:
                        model_keys = sorted(cache.models)
                    finally:
                        cache.lock.release()
                else:
                    model_keys_complete = False
        except Exception:
            model_keys_complete = False
        queue = getattr(server, '_registration_queue', None)
        registration_depth = queue.qsize() if queue is not None else 0
        execution_depth = len(getattr(server, '_pending_tasks', {}))
        prefill = int(getattr(server, 'prefill_queue_depth', 0))
        remote = getattr(server, '_remote_tensor_runtime', None)
        remote_requests = remote.request_stats() if remote is not None else dict(
            admitted=0, waiting=0, executing=0)
        # Old private-state consumers retain their metadata shape. New consumers
        # use storage_inventory for physical deduplication and coverage qualifiers.
        private_states = []
        for sample in inventories.values():
            private_states.extend(sample.get('private_states', []))
        return dict(
            status='success', worker_id=self.worker_id, generation=generation,
            worker_process_epoch=self.process_epoch, schema='djinn.worker-resource/v1',
            sampled_at_unix_s=time.time(), sample_started_at_unix_s=started,
            hbm=dict(total_bytes=hbm_total, free_bytes=hbm_free, allocated_bytes=hbm_allocated,
                     available=hbm_available, known=hbm_known, error=hbm_error,
                     reclaimable_bytes=sum(row.get('reclaimable_bytes', 0) for row in storages
                         if str(row.get('device', '')).startswith('cuda')),
                     reclaimability='conditional observed owner backing; admission must revalidate'),
            pinned_host=dict(capacity_bytes=None, used_bytes=observed['pinned_host_bytes'], free_bytes=None,
                             reclaimable_bytes=0, capacity_known=False, coverage_complete=complete),
            pageable_host=dict(used_bytes=observed['pageable_host_bytes'], coverage_complete=complete),
            queue_depth=dict(registration=registration_depth, execution=execution_depth,
                             prefill=prefill, remote=remote_requests["admitted"],
                             total=registration_depth + execution_depth + prefill + remote_requests["admitted"]),
            remote_requests=remote_requests,
            resident_model_keys=model_keys, resident_model_keys_complete=model_keys_complete,
            private_states=private_states,
            storage_inventory=dict(schema='djinn.storage-inventory/1', complete=complete,
                providers=inventories, storages=storages, totals=observed if complete else None,
                logical_metrics_complete=logical_complete,
                observed_totals=observed, sample_conflicts=conflicts,
                coverage='registered owners only; independent samples, not an atomic placement promise',
                excluded_owners=['unregistered capsule/StorageGraph stores',
                                 'unpublished registration/transfer temporaries',
                                 'framework allocator caches and untracked tensors'],
                qualified_owner_families=['VMU slab fields', 'canonical model/ring/host-source owners',
                                          'KV session and swap owners'],
                limitations=['legacy lockless caches are explicitly incomplete when present',
                             'KV async-owner samples require their event loop',
                             'retained backing bytes are not RSS or free allocator capacity']),
            host_payload_budget=get_host_memory_budget().snapshot(),
        )
