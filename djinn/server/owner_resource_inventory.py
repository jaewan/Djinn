"""Observational backing inventories for existing VMU, model and KV owners.

Never call owner getters, lazy slabs, state_dict hooks, cache conversions, event
queries or fences. Logical arena regions are separate from retained StorageImpl
bytes. Physical IDs are sample-scoped; these adapters cannot authorize eviction.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from collections import OrderedDict
import sys
import os
import time

import torch

from .resource_report import physical_backing_id, inventory_totals


def _peek(module, field, default=None):
    loaded = sys.modules.get(module)
    return getattr(loaded, field, default) if loaded is not None else default


class _Busy(RuntimeError):
    pass


class _Sample:
    def __init__(self, owner):
        self.owner = owner
        self.rows = {}
        self.regions = []
        self.notes = []
        self.locks = ExitStack()
        self.lock_ids = set()
        self.objects = set()
        self.seen_tensors = set()

    def lock(self, lock, *, asynchronous=False):
        if lock is None:
            raise _Busy('owner has no synchronization contract')
        if id(lock) in self.lock_ids:
            return
        if asynchronous:
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                raise _Busy('async owner requires its event-loop sample') from None
            if lock.locked() or (getattr(lock, '_loop', None) not in (None, current)):
                raise _Busy('async owner busy or belongs to another event loop')
            # This synchronous observer never yields; supported manager writes
            # are serialized on this same loop. Worker mutation is excluded by
            # the GPU-work/operation-gate checks at the provider boundary.
        else:
            if not lock.acquire(blocking=False):
                raise _Busy('owner metadata busy')
            self.locks.callback(lock.release)
        self.lock_ids.add(id(lock))

    def tensor(self, tensor, reference, *, role, parked=False, busy=False):
        if tensor is None:
            return
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('owner backing is not a tensor')
        if tensor.device.type == 'meta':
            self.notes.append('meta descriptor has no physical backing: ' + reference)
            return
        key = physical_backing_id(tensor)
        size = tensor.untyped_storage().nbytes()
        cpu = tensor.device.type == 'cpu'
        pinned = cpu and tensor.is_pinned()
        row = self.rows.setdefault(key, dict(
            physical_id=key, storage_ids=[], device=str(tensor.device),
            residency='parked' if parked else 'resident', physical_bytes=size,
            resident_bytes=0 if parked else size, parked_bytes=size if parked else 0, mixed_role_bytes=0,
            pinned_host_bytes=size if pinned else 0,
            pageable_host_bytes=size if cpu and not pinned else 0,
            logical_view_bytes=0, view_count=0, owner_count=None, owners=None,
            busy=busy, reclaimable_bytes=0, roles=[],
        ))
        row['storage_ids'].append(reference)
        if role not in row['roles']:
            row['roles'].append(role)
        row['busy'] |= busy
        if row['residency'] != ('parked' if parked else 'resident'):
            # A retained CPU staging buffer can also back an authoritative swap
            # mapping. Count it once, qualify the multiple roles explicitly.
            row['residency'] = 'mixed'
            row['resident_bytes'] = row['parked_bytes'] = 0
            row['mixed_role_bytes'] = size
            row['placement_roles_overlap'] = True
        if id(tensor) not in self.seen_tensors:
            self.seen_tensors.add(id(tensor))
            row['view_count'] += 1
            row['logical_view_bytes'] += tensor.numel() * tensor.element_size()

    def tree(self, value, reference, *, role, parked=False, busy=False):
        if value is None:
            return
        if isinstance(value, torch.Tensor):
            self.tensor(value, reference, role=role, parked=parked, busy=busy)
        elif type(value) in (list, tuple):
            for index, item in enumerate(value):
                self.tree(item, f'{reference}:{index}', role=role, parked=parked, busy=busy)
        elif type(value) in (dict, OrderedDict):
            for key, item in value.items():
                self.tree(item, f'{reference}:{key}', role=role, parked=parked, busy=busy)
        else:
            # Read supported cache representations without invoking conversion
            # methods which can materialize/copy or run application code.
            fields = getattr(value, '__dict__', {})
            if 'layers' in fields:
                for index, layer in enumerate(fields['layers']):
                    layer_fields = getattr(layer, '__dict__', {})
                    for name in ('keys', 'values'):
                        if name not in layer_fields:
                            raise TypeError('unrecognized KV layer storage representation')
                        self.tree(layer_fields[name], f'{reference}:{index}:{name}',
                                  role=role, parked=parked, busy=busy)
            elif 'key_cache' in fields and 'value_cache' in fields:
                for name in ('key_cache', 'value_cache'):
                    self.tree(fields[name], reference + ':' + name, role=role, parked=parked, busy=busy)
            else:
                raise TypeError('unsupported owner tensor representation')

    def finish(self):
        rows = list(self.rows.values())
        totals = inventory_totals(rows)
        totals['physical_bytes'] = sum(row['physical_bytes'] for row in rows)
        return dict(schema='djinn.owner-inventory/1', owner=self.owner,
                    sampled_at_unix_s=time.time(), complete=True,
                    busy=any(row['busy'] for row in rows), storages=rows, totals=totals,
                    logical_regions=self.regions, notes=self.notes,
                    reclaimability='not established; no arena/cache bytes treated as free HBM',
                    logical_view_semantics='observed distinct tensor objects, not application ownership',
                    physical_semantics='retained StorageImpl bytes; not RSS or committed physical pages')


def _observe(owner, read):
    sample = _Sample(owner)
    try:
        read(sample)
        return sample.finish()
    except (Exception, RuntimeError) as error:
        return dict(schema='djinn.owner-inventory/1', owner=owner,
                    sampled_at_unix_s=time.time(), complete=False, busy=True,
                    storages=[], totals=None, reason=str(error), error_type=type(error).__name__)
    finally:
        sample.locks.close()


def _require_quiescent_execution():
    if os.environ.get('DJINN_SERIALIZE_GPU_EXECUTION', '1') in ('0', 'false', 'False'):
        raise _Busy('concurrent execution profile has no qualified inventory snapshot')
    guard = _peek('djinn.server.gpu_serialization', '_lock')
    if guard is not None and guard.locked():
        raise _Busy('GPU execution or placement in progress')
    fault = _peek('djinn.server.completion_safe_launch', '_completion_fault')
    if fault is not None:
        raise _Busy('GPU completion unknown')


def vmu_inventory():
    def read(sample):
        vmus = _peek('djinn.backend.runtime.unified_vmu', '_global_vmus', {})
        for device, vmu in list(vmus.items()):
            sample.lock(vmu.lock)
            for name in ('text_segment', 'data_segment', 'stack_segment'):
                segment = vars(vmu).get(name)
                if segment is None:
                    continue
                sample.lock(segment.lock)
                # buffer is a concrete field; slab properties allocate lazily.
                sample.tensor(vars(segment).get('buffer'), f'vmu:{device}:{name}', role='vmu_slab')
                fields = vars(segment)
                region = dict(owner=f'vmu:{device}:{name}', capacity_bytes=fields.get('capacity'),
                              physical_reclamation_supported=False)
                for key in ('current_offset', 'reserved_tail_bytes', 'next_offset'):
                    if key in fields:
                        region[key] = fields[key]
                if '_free_blocks' in fields:
                    region['allocator_reusable_bytes'] = sum(size for _, size in fields['_free_blocks'])
                sample.regions.append(region)
    return _observe('vmu', read)


def _ring(sample, ring, reference, streamer=None):
    if id(ring) not in sample.objects:
        sample.objects.add(id(ring))
        sample.lock(ring.lock)
        sample.tensor(vars(ring).get('buffer'), reference + ':buffer', role='weight_ring')
        for model_id, registration in ring.registrations.items():
            sample.tree(registration.host_weights, f'{reference}:{model_id}:host_weights', role='ring_host_weights')
            for index, block in enumerate(registration.blocks):
                sample.tensor(block.host_buffer, f'{reference}:{model_id}:block:{index}', role='ring_host_block')
                sample.tree(block.host_sources, f'{reference}:{model_id}:sources:{index}', role='ring_host_source')
    if streamer is not None and id(streamer) not in sample.objects:
        sample.objects.add(id(streamer))
        sample.lock(streamer.queue_lock)
        sample.lock(streamer._staging_lock)
        busy = bool(streamer.prefetch_queue or streamer._staging_leases or streamer._region_slots)
        if busy:
            raise _Busy('weight staging or prefetch active')
        sample.tree(vars(streamer).get('_staging_pool'), reference + ':staging', role='weight_staging')


def _model(sample, model, reference):
    modules = [model]
    visited = set()
    while modules:
        module = modules.pop()
        if id(module) in visited:
            continue
        visited.add(id(module))
        fields = vars(module)
        for name in ('_parameters', '_buffers'):
            sample.tree(fields.get(name, {}), f'{reference}:{len(visited)}:{name}', role='model_tensor')
        modules.extend(value for value in fields.get('_modules', {}).values() if value is not None)
    manager = vars(model).get('_djinn_ring_streaming')
    if manager is not None:
        _ring(sample, manager.ring_buffer, reference + ':ring', manager.streamer)
    source = vars(model).get('_djinn_immutable_host_source')
    if source is not None:
        sample.tree(source.tensors, reference + ':source', role='immutable_host_source')


def model_inventory(server=None):
    def read(sample):
        _require_quiescent_execution()
        cache = _peek('djinn.server.model_cache_v23', '_global_cache')
        if cache is not None:
            sample.lock(cache.lock)
            if cache._ring_turnover_active is not None or any(lock.locked() for lock in cache._registration_locks.values()):
                raise _Busy('model registration or turnover active')
            for table_name in ('models', '_retired_ring_models'):
                for model_id, model in getattr(cache, table_name).items():
                    _model(sample, model, f'{table_name}:{model_id}')
            # Retirement clears model._djinn_ring_streaming but retains this
            # ring for later placement. Standalone backing must remain visible.
            for model_id, metadata in getattr(cache, '_retired_ring_metadata', {}).items():
                ring = metadata.get('ring')
                if ring is not None:
                    _ring(sample, ring, f'retired_metadata:{model_id}:ring')
        # HybridExecutor borrows the canonical owner's current placement and
        # retains no model cache. Canonical live/retired models above are the
        # complete model ownership set; execution remains guarded for sampling.
        source_lock = _peek('djinn.backend.runtime.host_weights', '_lock')
        if source_lock is not None:
            sample.lock(source_lock)
            sources = _peek('djinn.backend.runtime.host_weights', '_sources', {})
            for digest, source in list(sources.items()):
                sample.tree(source.tensors, f'host_source:{digest}', role='immutable_host_source')
        pool = _peek('djinn.server.model_weight_swap_pool', '_global_model_swap_pool')
        if pool is not None:
            sample.lock(pool._lock)
            if pool._pending_backing_bytes:
                raise _Busy('model swap allocation pending')
            sample.tree(pool._model_pinned_buffers, 'model_swap:buffers', role='model_swap_buffer')
            for model_id, mapping in pool.swapped_models.items():
                sample.tree(mapping.cpu_weights, f'model_swap:{model_id}', role='model_swap', parked=True,
                            busy=mapping.completion_event is not None)
        gpu_cache = _peek('djinn.server.gpu_cache', '_global_cache')
        if gpu_cache is not None:
            # Every supported descriptor reader/writer, including legacy
            # registration helpers, participates in this metadata lock. It
            # establishes no GPU completion or eviction permission.
            lock = getattr(gpu_cache, '_metadata_lock', None)
            if lock is None:
                raise _Busy('legacy SimpleGPUCache has no qualified metadata snapshot lock')
            sample.lock(lock)
            sample.tree(gpu_cache.cache_new, 'gpu_cache:new', role='gpu_cache')
            sample.tree(gpu_cache.cache_old, 'gpu_cache:old', role='gpu_cache')
        # Legacy model caches lack a thread-safe metadata/placement contract.
        # Detect served instances instead of treating their bytes as absent.
        if server is not None:
            for name in ('executor', '_model_handler'):
                owner = vars(server).get(name)
                served = vars(owner).get('model_cache') if owner is not None else None
                if served is not None and served is not cache:
                    raise _Busy('served legacy model cache has no qualified inventory adapter')
    return _observe('models', read)


def kv_inventory():
    def read(sample):
        _require_quiescent_execution()
        manager = _peek('djinn.server.multi_tenant.kv_session_manager', '_global_kv_session_manager')
        if manager is not None:
            sample.lock(manager._lock, asynchronous=True)
            if any(gate[0].locked() or gate[1] for gate in manager._operation_gates.values()):
                raise _Busy('KV session transition active')
            for session_id, session in manager._sessions.items():
                if session.prefetch_in_progress:
                    raise _Busy('KV prefetch active')
                sample.tree(session.kv_cache, f'kv:{session_id}', role='kv_resident')
                sample.tree(session.token_ids, f'kv:{session_id}:history', role='kv_token_history')
                if session.is_swapped and session.kv_cache is not None:
                    raise _Busy('KV placement snapshot is transitional')
        pool = _peek('djinn.server.host_swap_pool_v2', '_global_swap_pool')
        if pool is not None:
            sample.lock(pool._lock)
            for session_id, mapping in pool.swapped_sessions.items():
                sample.tree(mapping.cpu_data, f'kv_swap:{session_id}', role='kv_host_swap', parked=True,
                            busy=mapping.completion_event is not None)
        if manager is not None:
            for session_id, session in manager._sessions.items():
                if session.is_swapped and (pool is None or session_id not in pool.swapped_sessions):
                    raise _Busy('swapped KV has no observed host backing')
                if session.had_authoritative_kv and not session.is_swapped and session.kv_cache is None:
                    raise _Busy('authoritative KV backing is missing')
    return _observe('kv', read)
