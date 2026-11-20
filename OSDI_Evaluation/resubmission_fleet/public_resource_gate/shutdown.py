"""R9-W optional harness epilogue, NOT a runtime shutdown implementation.

Bind before serving, delegate the worker hooks, and call finish_after_loop only
after asyncio.run returns. Missing owners/producers/completion evidence refuses
the private host drain. No model unload, session cleanup masquerade, thread kill,
timeout relaxation, CUDA reset, or allocator active-byte-zero assumption.
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
from pathlib import Path
import threading
import time
import weakref

from OSDI_Evaluation.resubmission_fleet.resource_lifecycle.host_release_probe import (
    CUDA_BUILD, RELEASE_API, TORCH_GIT, TORCH_VERSION, require_supported_torch,
)

TQDM_VERSION = '4.70.0'
VMU_STAGING_BYTES = 32 * 1024 * 1024


class ShutdownRefused(RuntimeError):
    pass


def require(value, message):
    if not value:
        raise ShutdownRefused(message)


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _task_state(future):
    done = future.done()
    cancelled = done and future.cancelled()
    error = None
    if done and not cancelled:
        exception = future.exception()
        error = None if exception is None else repr(exception)
    return dict(done=done, cancelled=cancelled, error=error)


def _thread_state(thread):
    return dict(name=thread.name, ident=thread.ident, native_id=thread.native_id,
                daemon=thread.daemon, alive=thread.is_alive())


class ShutdownGate:
    """Optional public_fleet extension component; all receipts are actual reads.

    Injection parameters are for CPU controls. Production acquisition uses the
    installed pinned Torch and real pool/lease-manager modules. A disabled gate
    installs nothing and performs no GC, CUDA observation, join, or drain.
    """
    def __init__(self, out, *, enabled, emit=None, torch_module=None, join_timeout=5.0,
                 copy_inventory='observed_positive'):
        require(type(enabled) is bool, 'enabled must be explicit bool')
        require(0 < join_timeout <= 5, 'join deadline must be in (0,5] seconds')
        require(type(copy_inventory) is str and copy_inventory in ('observed_positive', 'exactly_zero'),
                'unknown prospective copy inventory')
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / 'owners').mkdir()
        self.enabled, self.emit = enabled, emit
        self.torch, self.join_timeout = torch_module, join_timeout
        self.copy_inventory = copy_inventory
        self.lock = threading.RLock()
        self.stage = 'new'
        self.server = self.manager = self.controls = self.loop = None
        self.pool_module = self.lease_getter = None
        self.vmu_module = self.staging_vmu_ref = self.staging_tensor_ref = None
        self.observer_thread = self.listener = None
        self.pool_refs, self.storage_refs, self.copy_events = {}, {}, {}
        self.tasks, self.futures, self.executors = {}, {}, {}
        self.progress_monitors = {}
        self.patches = []
        self.report = dict(schema='r9w-shutdown/1', enabled=enabled, copy_inventory=copy_inventory,
            scope='build-pinned public-worker harness epilogue; not portable/runtime shutdown repair',
            events=[], owner_observations=[], copies=[], tracked_storages=[],
            tasks=[], futures=[], executors=[], threads=[], progress_monitors=[], host_snapshots={},
            errors=[], worker_error=None, qualified=False, staging_owner=None,
            drain=dict(requested=enabled, called=False, returned=False, api=RELEASE_API,
                       start_ns=None, end_ns=None), interpreter_exit_observed_here=False)

    def _mark(self, event, **values):
        with self.lock:
            stamp = time.monotonic_ns()
            row = dict(event=event, monotonic_ns=stamp, pid=os.getpid(), **values)
            self.report['events'].append(row)
            with (self.out / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            if self.emit is not None:
                self.emit('shutdown_' + event, local_monotonic_ns=stamp, **values)
            return stamp

    def _error(self, phase, error):
        self.report['errors'].append(dict(phase=phase, error=repr(error)))

    def _patch(self, obj, name, replacement):
        # Restore instance-vs-class lookup exactly; do not leave bound-method overrides.
        existed = name in vars(obj)
        previous = vars(obj).get(name)
        self.patches.append((obj, name, existed, previous, replacement))
        setattr(obj, name, replacement)

    def _track(self, future, kind):
        book = self.tasks if isinstance(future, asyncio.Task) else self.futures
        identity = id(future)
        with self.lock:
            if any(reference() is future for reference, _ in book.values()):
                return
            # Object IDs may be reused after a completed weakly watched task dies.
            # Retain every completion receipt without retaining its result owner.
            serial = len(book)
            row = dict(index=serial, id=identity, kind=kind, created_ns=time.monotonic_ns(),
                       completed_ns=None, done=False, cancelled=False, error=None)
            if isinstance(future, asyncio.Task):
                row['coroutine'] = getattr(future.get_coro(), '__qualname__', type(future.get_coro()).__name__)
            book[serial] = (weakref.ref(future), row)

        def completed(actual):
            # Never retain .result(): completed Tasks/Futures may own CUDA tensors.
            with self.lock:
                row.update(_task_state(actual), completed_ns=time.monotonic_ns())
                if isinstance(actual, asyncio.Task):
                    row['name'] = actual.get_name()
        future.add_done_callback(completed)

    def _executor(self, executor, kind):
        if executor is None or id(executor) in self.executors:
            return
        require(hasattr(executor, '_threads') and hasattr(executor, '_shutdown'),
                'unknown executor lifecycle: ' + kind)
        self.executors[id(executor)] = (executor, kind)
        original = executor.submit

        def submit(*args, **kwargs):
            future = original(*args, **kwargs)
            self._track(future, kind + '_concurrent_future')
            return future
        self._patch(executor, 'submit', submit)

    def _capture_progress_monitors(self):
        from tqdm._monitor import TMonitor
        for thread in threading.enumerate():
            if type(thread) is TMonitor:
                self.progress_monitors[id(thread)] = thread

    def _stop_progress_monitors(self, serving_quiescent, deadline):
        """Stop only the pinned loader's actual, empty tqdm progress monitors.

        TMonitor.exit() uses an unbounded join. Signal the observed Event and
        use the same bounded join deadline instead. No name-based whitelist.
        """
        import tqdm
        from tqdm._monitor import TMonitor
        from tqdm.std import TqdmDefaultWriteLock, tqdm as ProgressBar
        self._capture_progress_monitors()
        rows = self.report['progress_monitors']
        for thread in self.progress_monitors.values():
            row = dict(started_ns=time.monotonic_ns(), thread_before=_thread_state(thread),
                tqdm_version=tqdm.__version__, actual_type=type(thread).__module__ + '.' + type(thread).__qualname__,
                serving_quiescent=serving_quiescent, known_lifecycle=False, bars_before=None,
                stop_event_before=None, stop_event_after=None, stop_requested=False,
                stop_signal_ns=None, error=None)
            rows.append(row)
            try:
                require(serving_quiescent, 'serving work must end before progress-monitor shutdown')
                require(tqdm.__version__ == TQDM_VERSION and type(thread) is TMonitor,
                        'unsupported progress monitor build/type')
                require(isinstance(thread.was_killed, threading.Event)
                        and isinstance(thread.tqdm_cls, type) and issubclass(thread.tqdm_cls, ProgressBar),
                        'unknown progress-monitor ownership API')
                row['stop_event_before'] = thread.was_killed.is_set()
                # The installed aggregate acquire() discards return values.
                # Acquire each actual component nonblocking, never wait on an
                # unknown/held progress lock or leave a partially acquired lock.
                lock = thread.tqdm_cls.get_lock()
                require(type(lock) is TqdmDefaultWriteLock and bool(lock.locks),
                        'unsupported progress-monitor instance lock')
                held = []
                try:
                    for component in lock.locks:
                        require(component.acquire(False), 'progress instance lock is busy')
                        held.append(component)
                    row['bars_before'] = len(thread.tqdm_cls._instances)
                finally:
                    for component in reversed(held):
                        component.release()
                row['known_lifecycle'] = True
                require(row['bars_before'] == 0, 'live progress bars remain owned')
                if thread.is_alive():
                    row['stop_signal_ns'] = self._mark('progress_monitor_stop', ident=thread.ident)
                    row['stop_requested'] = True
                    thread.was_killed.set()
                    thread.join(timeout=max(0, deadline - time.monotonic()))
                row['stop_event_after'] = thread.was_killed.is_set()
                require(not thread.is_alive(), 'progress monitor did not stop within bounded join')
            except Exception as exc:
                row['error'] = repr(exc)
                self._error('progress_monitor', exc)
            finally:
                row['thread_after'] = _thread_state(thread)
                row['completed_ns'] = time.monotonic_ns()
        return all(row['known_lifecycle'] and row['bars_before'] == 0 and not row['error']
                   and not row['thread_after']['alive'] for row in rows)

    def _watch(self, data, sid, role):
        from torch.multiprocessing.reductions import StorageWeakRef
        if isinstance(data, self.torch.Tensor):
            storage = data.untyped_storage()
            storage_ref = StorageWeakRef(storage)
            key = storage_ref.cdata
            with self.lock:
                if key not in self.storage_refs:
                    row = dict(storage_cdata=key, data_ptr=data.data_ptr(),
                        storage_data_ptr=storage.data_ptr(), storage_bytes=storage.nbytes(),
                        shape=list(data.shape), dtype=str(data.dtype), device=str(data.device),
                        logical_bytes=data.numel() * data.element_size(), pinned=bool(data.is_pinned()),
                        first_seen_ns=time.monotonic_ns(), sources=[])
                    self.storage_refs[key] = (storage_ref, {}, row)
                saved, tensors, row = self.storage_refs[key]
                tensors[id(data)] = weakref.ref(data)
                source = dict(session_id=sid, role=role)
                if source not in row['sources']:
                    row['sources'].append(source)
            return [dict(storage_cdata=key, data_ptr=data.data_ptr(),
                         storage_data_ptr=storage.data_ptr(), storage_bytes=storage.nbytes(),
                         shape=list(data.shape), dtype=str(data.dtype), device=str(data.device),
                         logical_bytes=data.numel() * data.element_size(), pinned=bool(data.is_pinned()))]
        if isinstance(data, (tuple, list)):
            return [row for item in data for row in self._watch(item, sid, role)]
        if data is None:
            return []
        from djinn.server.host_swap_pool_v2 import _dynamic_cache_to_legacy
        return self._watch(_dynamic_cache_to_legacy(data), sid, role)

    def _storage_states(self):
        with self.lock:
            return [dict(row, storage_expired=bool(reference.expired()),
                         tensor_wrappers_alive=sum(ref() is not None for ref in tensors.values()))
                    for reference, tensors, row in self.storage_refs.values()]

    def _staging_tensor_metadata(self, tensor):
        if not isinstance(tensor, self.torch.Tensor):
            return None
        storage = tensor.untyped_storage()
        return dict(storage_cdata=storage._cdata, data_ptr=tensor.data_ptr(),
            storage_data_ptr=storage.data_ptr(), storage_bytes=storage.nbytes(),
            logical_bytes=tensor.numel() * tensor.element_size(), shape=list(tensor.shape),
            dtype=str(tensor.dtype), device=str(tensor.device), pinned=bool(tensor.is_pinned()),
            contiguous=bool(tensor.is_contiguous()))

    def _capture_staging(self):
        """Peek the existing VMU after server.start, before ready/client requests."""
        require(self.report['staging_owner'] is None, 'VMU staging owner captured twice')
        require(set(self.vmu_module._global_vmus) == {0}, 'one existing device-0 VMU is required')
        vmu = self.vmu_module._global_vmus[0]
        require(vmu.lock.acquire(False), 'VMU owner lock is busy before serving')
        try:
            tensor = vmu.staging
            metadata = self._staging_tensor_metadata(tensor)
            require(vmu.device_id == 0 and vmu.staging_size == VMU_STAGING_BYTES and metadata is not None,
                    'missing/default-size VMU staging ownership')
            require(metadata['shape'] == [VMU_STAGING_BYTES] and metadata['dtype'] == 'torch.uint8'
                and metadata['device'] == 'cpu' and metadata['pinned'] and metadata['contiguous']
                and metadata['storage_bytes'] == metadata['logical_bytes'] == VMU_STAGING_BYTES
                and metadata['data_ptr'] == metadata['storage_data_ptr'] > 0,
                'VMU staging must be the exact32MiB pinned CPU uint8 allocation')
            watched, = self._watch(tensor, '<process>', 'vmu_staging')
            require(watched['storage_cdata'] == metadata['storage_cdata'], 'storage weak identity mismatch')
            self.staging_vmu_ref, self.staging_tensor_ref = weakref.ref(vmu), weakref.ref(tensor)
            self.report['staging_owner'] = dict(schema='r9w-vmu-staging/1', captured_at='observer_started',
                captured_ns=None, vmu_identity=id(vmu), device_id=vmu.device_id, attribute='staging',
                declared_bytes=vmu.staging_size, tensor_identity=id(tensor), tensor=metadata,
                host_allocator_at_capture=dict(self.torch.cuda.memory.host_memory_stats()),
                before_release=None, release_begin_ns=None, released_ns=None, released=False, after_gc=None)
            self.report['staging_owner']['captured_ns'] = self._mark('vmu_staging_captured',
                vmu_identity=id(vmu), storage_cdata=metadata['storage_cdata'])
        finally:
            vmu.lock.release()

    def _staging_state(self):
        captured = self.report['staging_owner']
        if captured is None:
            return {'captured': False}
        vmu = self.staging_vmu_ref()
        global_vmu = self.vmu_module._global_vmus.get(0)
        tensor = None if vmu is None else getattr(vmu, 'staging', None)
        metadata = self._staging_tensor_metadata(tensor)
        reference = self.storage_refs[captured['tensor']['storage_cdata']][0]
        return dict(captured=True, observed_ns=time.monotonic_ns(), vmu_alive=vmu is not None,
            current_vmu_identity=None if vmu is None else id(vmu),
            global_vmu_identity=None if global_vmu is None else id(global_vmu),
            global_owner_same=vmu is not None and global_vmu is vmu and set(self.vmu_module._global_vmus) == {0},
            current_declared_bytes=None if vmu is None else vmu.staging_size,
            field_is_none=tensor is None, current_tensor_identity=None if tensor is None else id(tensor),
            current_tensor=metadata, same_tensor=tensor is not None and tensor is self.staging_tensor_ref(),
            metadata_matches_capture=metadata == captured['tensor'],
            tensor_weak_alive=self.staging_tensor_ref() is not None, storage_expired=bool(reference.expired()))

    def _release_staging(self):
        captured = self.report['staging_owner']
        require(captured is not None and not captured['released'], 'VMU staging capture/release order invalid')
        vmu = self.staging_vmu_ref()
        require(vmu is not None and vmu.lock.acquire(False), 'VMU owner missing/locked at terminal release')
        try:
            before = self._staging_state()
            captured['before_release'] = before
            require(before['global_owner_same'] and before['same_tensor'] and before['metadata_matches_capture']
                    and before['current_declared_bytes'] == VMU_STAGING_BYTES
                    and before['tensor_weak_alive'] and not before['storage_expired'],
                    'recorded VMU staging owner was replaced or changed; leave actual owner untouched')
            captured['release_begin_ns'] = self._mark('vmu_staging_release_begin',
                storage_cdata=captured['tensor']['storage_cdata'])
            # The selected terminal worker cannot serve again. No model unload,
            # VMU reset/global removal, or release of an unrecorded replacement.
            vmu.staging = None
            captured['released'] = True
            captured['released_ns'] = self._mark('vmu_staging_released',
                storage_cdata=captured['tensor']['storage_cdata'])
        finally:
            vmu.lock.release()

    def bind(self, server, mgr, control_images, loop, *, pool_module=None, lease_manager_getter=None, vmu_module=None):
        if not self.enabled:
            return
        require(self.stage == 'new', 'shutdown gate bind must occur once before serving')
        if self.torch is None:
            import torch
            self.torch = torch
        require_supported_torch(self.torch)
        self.report['environment'] = dict(torch=str(self.torch.__version__), torch_git=self.torch.version.git_version,
            cuda_build=self.torch.version.cuda, private_release_api=RELEASE_API,
            allocator_environment={k: os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')})
        if pool_module is None:
            import djinn.server.host_swap_pool_v2 as pool_module
        if lease_manager_getter is None:
            import djinn.server.session_manager as leases
            lease_manager_getter = lambda: leases._global_session_manager  # Never instantiate a new owner.
        if vmu_module is None:
            import djinn.backend.runtime.unified_vmu as vmu_module
        self.vmu_module = vmu_module
        self.server, self.manager, self.controls, self.loop = server, mgr, control_images, loop
        self.pool_module, self.lease_getter = pool_module, lease_manager_getter
        self._capture_progress_monitors()
        for task in asyncio.all_tasks(loop):
            self._track(task, 'existing_loop_task')
        old_factory = loop.get_task_factory()

        def task_factory(task_loop, coroutine, context=None):
            if old_factory is None:
                task = asyncio.Task(coroutine, loop=task_loop, context=context)
            else:
                task = old_factory(task_loop, coroutine) if context is None else old_factory(task_loop, coroutine, context=context)
            self._track(task, 'loop_task')
            return task
        self.old_factory, self.task_factory = old_factory, task_factory
        loop.set_task_factory(task_factory)
        original_run = loop.run_in_executor

        def run_in_executor(executor, function, *args):
            if executor is not None:
                self._executor(executor, 'explicit_executor')
            result = original_run(executor, function, *args)
            self._executor(loop._default_executor, 'default_executor')
            self._track(result, 'run_in_executor_future')
            return result
        self._patch(loop, 'run_in_executor', run_in_executor)
        self._executor(server._registration_executor, 'registration_executor')

        def wrap_copy(direction):
            original = getattr(pool_module.HostSwapPool, direction)
            def observed(pool, session_id, *args, **kwargs):
                sid = session_id
                with self.lock:
                    self.pool_refs[id(pool)] = weakref.ref(pool)
                    row = dict(index=len(self.report['copies']), direction=direction, session_id=sid,
                               started_ns=time.monotonic_ns(), returned_ns=None, success=False,
                               event_recorded=False, event_ready_after_fence=None)
                    self.report['copies'].append(row)
                self._mark('copy_begin', index=row['index'], direction=direction, session_id=sid)
                try:
                    if direction == 'allocate_and_swap':
                        self._watch(args[0] if args else kwargs['kv_cache_gpu'], sid, 'swap_source')
                    else:
                        mapping = pool.swapped_sessions.get(sid)
                        if mapping is not None:
                            self._watch(mapping.cpu_data, sid, 'restore_source')
                    result = original(pool, sid, *args, **kwargs)
                    if direction == 'allocate_and_swap':
                        mapping = pool.swapped_sessions.get(sid)
                        if result and mapping is not None:
                            self._watch(mapping.cpu_data, sid, 'parked_host')
                            event = mapping.completion_event
                        else:
                            event = None
                        row['success'] = type(result) is int and result > 0
                        row['logical_bytes'] = result
                    else:
                        self._watch(result, sid, 'restore_target')
                        event_out = args[1] if len(args) > 1 else kwargs.get('event_out')
                        event = event_out[0] if event_out else None
                        row['success'] = result is not None
                    if event is not None:
                        self.copy_events[row['index']] = event
                        row['event_recorded'] = True
                    return result
                except Exception as exc:
                    row['error'] = repr(exc)
                    self._error('copy_observer', exc)
                    raise
                finally:
                    row['returned_ns'] = time.monotonic_ns()
                    self._mark('copy_return', index=row['index'], success=row['success'])
            return observed
        for direction in ('allocate_and_swap', 'restore_and_copy'):
            self._patch(pool_module.HostSwapPool, direction, wrap_copy(direction))
        self.stage = 'bound'
        self._mark('bound')

    def observer_started(self, thread, listener):
        if not self.enabled:
            return
        require(self.stage == 'bound' and self.observer_thread is None, 'observer hook out of order')
        self.observer_thread, self.listener = thread, listener
        self._capture_staging()
        self._mark('observer_started', thread=_thread_state(thread))

    def _owners(self):
        require(self.manager is not None, 'worker resources were never bound')
        pool = self.pool_module._global_swap_pool
        pools = {id(p): p for ref in self.pool_refs.values() if (p := ref()) is not None}
        if pool is not None:
            pools[id(pool)] = pool
        host, host_tensors = {}, {}
        host_count = sum(len(current.swapped_sessions) for current in pools.values())
        # Full inventories bind the prospectively selected 1/4/80 barriers.
        # Repeating every leaf at each intermediate fleet visit is quadratic.
        inventory_complete = host_count <= 4 or host_count == 80
        for current in pools.values():
            for sid, mapping in current.swapped_sessions.items():
                require(sid not in host, 'duplicate host owner across pools')
                host[sid] = int(mapping.size_bytes)
                if inventory_complete:
                    host_tensors[sid] = self._watch(mapping.cpu_data, sid, 'owner_observation')
        sessions = {}
        for sid, session in self.manager._sessions.items():
            rows = self._watch(session.kv_cache, sid, 'session_observation')
            sessions[sid] = dict(resident=session.kv_cache is not None, swapped=bool(session.is_swapped),
                                 bytes=int(session.bytes_used), tensor_count=len(rows))
        lease = self.lease_getter()
        lease_rows = {}
        if lease is not None:
            with lease.lock:
                for sid, value in lease.sessions.items():
                    lease_rows[sid] = dict(state=getattr(value.state, 'value', str(value.state)),
                        refs=sorted(value.refs), reference_count=dict(value.reference_count),
                        cleanup_in_progress=bool(value.cleanup_in_progress))
        host_stats = dict(self.torch.cuda.memory.host_memory_stats())
        return dict(monotonic_ns=time.monotonic_ns(), host_allocator=host_stats,
            process_staging=self._staging_state(),
            sessions=sessions, host_mappings=host,
            host_tensors=host_tensors, host_tensor_inventory_complete=inventory_complete,
            host_tensor_inventory_scope='complete_current' if inventory_complete else 'omitted_intermediate_fleet',
            control_image_ids=sorted(self.controls), leases=lease_rows,
            pending_execution_ids=[str(key) for key, task in self.server._pending_tasks.items() if not task.done()],
            retained_execution_result_ids=[str(key) for key in self.server._task_results],
            server_running=bool(self.server.is_running))

    def observe(self):
        if not self.enabled:
            return {'enabled': False}
        observed = self._owners()
        index = len(self.report['owner_observations'])
        name = 'owners/' + str(index).zfill(4) + '.json'
        write_json(self.out / name, observed)
        self.report['owner_observations'].append(dict(file=name, monotonic_ns=observed['monotonic_ns'],
            sessions=len(observed['sessions']), host_mappings=len(observed['host_mappings']),
            host_tensor_count=sum(len(rows) for rows in observed['host_tensors'].values()),
            host_tensor_inventory_complete=observed['host_tensor_inventory_complete']))
        return observed

    @staticmethod
    def _owners_empty(owners):
        return (not owners['sessions'] and not owners['host_mappings'] and not owners['control_image_ids']
            and not owners['pending_execution_ids'] and not owners['retained_execution_result_ids']
            and all(row['state'] == 'cleaned' and not row['refs'] and not row['reference_count']
                    and not row['cleanup_in_progress'] for row in owners['leases'].values()))

    async def before_server_stop(self):
        if not self.enabled:
            return
        require(self.stage == 'bound', 'before_server_stop hook out of order')
        self.stage = 'before_stop'
        self._capture_progress_monitors()
        self.report['owners_before_stop'] = self.observe()
        self._executor(self.server._registration_executor, 'registration_executor')
        self._executor(self.loop._default_executor, 'default_executor')
        for task in asyncio.all_tasks(self.loop):
            self._track(task, 'before_stop_task')
        self._mark('before_server_stop', owners_empty=self._owners_empty(self.report['owners_before_stop']))
        if not self._owners_empty(self.report['owners_before_stop']):
            self._error('before_stop', ShutdownRefused('authoritative client closes/owner release incomplete'))

    async def after_server_stop(self):
        if not self.enabled:
            return
        require(self.stage == 'before_stop', 'after_server_stop hook out of order')
        self.stage = 'after_stop'
        self._capture_progress_monitors()
        self.report['owners_after_stop'] = self.observe()
        self._executor(self.loop._default_executor, 'default_executor')
        for task in asyncio.all_tasks(self.loop):
            self._track(task, 'after_stop_task')
        lease = self.lease_getter()
        self.lease_thread = None if lease is None else lease.monitor_thread
        if lease is not None:
            # close() joins the real monitor. Never cleanup_all() to hide missed closes.
            if self._owners_empty(self.report['owners_after_stop']):
                self.report['lease_close_returned'] = bool(lease.close(timeout=self.join_timeout))
            else:
                self.report['lease_close_returned'] = False
                self._error('lease_close', ShutdownRefused('live owners; lease close not used to erase them'))
        else:
            self.report['lease_close_returned'] = None
            self._error('lease_close', ShutdownRefused('missing real lease-manager lifecycle'))
        self._mark('after_server_stop', lease_close_returned=self.report['lease_close_returned'])

    def _producers(self):
        require(self.loop.is_closed() and not self.loop.is_running(), 'asyncio.run loop has not closed')
        threads = []
        require(self.observer_thread is not None and self.listener is not None, 'observer lifecycle missing')
        known = [self.observer_thread]
        if getattr(self, 'lease_thread', None) is not None:
            known.append(self.lease_thread)
        for executor, kind in self.executors.values():
            known.extend(executor._threads)
        deadline = time.monotonic() + self.join_timeout
        for thread in dict.fromkeys(known):
            require(thread is not threading.current_thread(), 'cannot join current producer thread')
            thread.join(timeout=max(0, deadline - time.monotonic()))
            threads.append(_thread_state(thread))
        self.report['threads'] = threads
        self.report['executors'] = [dict(kind=kind, shutdown=bool(executor._shutdown),
            threads=[_thread_state(t) for t in executor._threads]) for executor, kind in self.executors.values()]
        for key, book in (('tasks', self.tasks), ('futures', self.futures)):
            rows = []
            for reference, recorded in book.values():
                actual = reference()
                row = dict(recorded)
                if actual is not None:
                    row.update(_task_state(actual))
                row['object_alive'] = actual is not None
                rows.append(row)
            self.report[key] = rows
        listeners = {'tcp_server': self.server.tcp_server,
            'transport': getattr(getattr(self.server, 'transport', None), 'server', None),
            'result_transport': getattr(getattr(self.server, 'result_transport', None), 'server', None)}
        self.report['listeners'] = {name: None if listener is None else bool(listener.is_serving())
                                    for name, listener in listeners.items()}
        self.report['observation_listener_closed'] = getattr(self.listener, '_listener', object()) is None
        self.report['loop_closed'] = self.loop.is_closed()
        serving_quiescent = (bool(threads) and not any(t['alive'] for t in threads)
            and all(row['shutdown'] and not any(t['alive'] for t in row['threads']) for row in self.report['executors'])
            and bool(self.report['tasks']) and all(row['done'] and row['completed_ns'] is not None and not row['error']
                for row in self.report['tasks'] + self.report['futures'])
            and not any(self.report['listeners'].values()) and self.report['observation_listener_closed']
            and self.report.get('lease_close_returned') is True and not self.server.is_running)
        self._capture_progress_monitors()
        known += list(self.progress_monitors.values())
        before_progress = threading.enumerate()
        self.report['python_threads_before_progress'] = [_thread_state(thread) for thread in before_progress]
        serving_quiescent = serving_quiescent and not any(thread is not threading.current_thread()
            and thread not in known and thread.is_alive() for thread in before_progress)
        progress_stopped = self._stop_progress_monitors(serving_quiescent, deadline)
        python_threads = threading.enumerate()
        self.report['python_threads'] = [_thread_state(thread) for thread in python_threads]
        known += list(self.progress_monitors.values())
        self.report['unaccounted_python_threads'] = [_thread_state(thread) for thread in python_threads
            if thread is not threading.current_thread() and thread not in known and thread.is_alive()]
        return serving_quiescent and progress_stopped and not self.report['unaccounted_python_threads']

    def _host(self, phase):
        row = dict(monotonic_ns=time.monotonic_ns(), host=dict(self.torch.cuda.memory.host_memory_stats()))
        for key in ('allocation.current', 'segment.current', 'reserved_bytes.current', 'num_host_alloc', 'num_host_free'):
            require(type(row['host'].get(key)) is int and row['host'][key] >= 0, 'missing host census: ' + key)
        self.report['host_snapshots'][phase] = row
        write_json(self.out / ('host_' + phase + '.json'), row)
        return row['host']

    def finish_after_loop(self, worker_error=None):
        require(self.stage != 'finished', 'shutdown epilogue may run only once')
        self.report['worker_error'] = None if worker_error is None else repr(worker_error)
        if not self.enabled:
            self.stage = 'finished'
            self.report['skipped'] = 'disabled; no lifecycle or CUDA operation performed'
            write_json(self.out / 'result.json', self.report)
            return self.report
        try:
            require(self.stage == 'after_stop', 'worker shutdown hooks did not complete')
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise ShutdownRefused('epilogue must be outside every running asyncio loop')
            self._mark('after_loop')
            producers = self._producers()
            self.report['owners_after_loop'] = self.observe()
            require(producers, 'serving tasks/futures/executors/threads/listeners are not quiescent')
            require(self._owners_empty(self.report['owners_after_loop']), 'owner/alias maps are not empty')
            require(not self.report['errors'] and worker_error is None, 'worker or earlier lifecycle failed')
            require_supported_torch(self.torch)
            self._host('before_fence')
            self._mark('fence_begin')
            self.torch.cuda.synchronize()
            self._mark('fence_end')
            self._host('after_fence')
            self._release_staging()
            self._mark('gc_begin')
            gc.collect()
            self._mark('gc_end')
            self.report['staging_owner']['after_gc'] = self._staging_state()
            staging = self.report['staging_owner']['after_gc']
            require(staging['global_owner_same'] and staging['field_is_none']
                    and staging['storage_expired'] and not staging['tensor_weak_alive'],
                    'released VMU staging storage is still owned through an alias')
            self.report['tracked_storages'] = self._storage_states()
            require(bool(self.report['tracked_storages']), 'no actual transfer-backed storage was witnessed')
            require(all(row['storage_expired'] for row in self.report['tracked_storages']),
                    'a watched KV storage remains owned, possibly through a tensor alias')
            for row in self.report['copies']:
                event = self.copy_events.get(row['index'])
                row['event_ready_after_fence'] = None if event is None else bool(event.query())
            # A prospectively selected resident/no-park evaluator has no swap
            # calls. It still needs every owner, fence, expiry and physical
            # drain check surrounding this inventory-specific predicate.
            if self.copy_inventory == 'exactly_zero':
                require(not self.report['copies'] and not self.copy_events and
                    not any(row['event'] in ('copy_begin', 'copy_return') for row in self.report['events']),
                    'unexpected copy in prospective exactly-zero inventory')
            else:
                require(bool(self.report['copies']) and all(row['success'] and row['returned_ns'] is not None
                    and row['event_recorded'] and row['event_ready_after_fence'] is True for row in self.report['copies']),
                    'actual copy completion was not established')
            before = self._host('after_gc')
            require(before['segment.current'] > 0 and before['reserved_bytes.current'] > 0,
                    'no cached host footprint remains for a discriminating drain')
            self._mark('quiescent')
            self.report['drain']['start_ns'] = self._mark('drain_begin', api=RELEASE_API)
            self.report['drain']['called'] = True
            self.torch._C._host_emptyCache()
            self.report['drain']['returned'] = True
            self.report['drain']['end_ns'] = self._mark('drain_end', api=RELEASE_API)
            after = self._host('after_drain')
            checks = dict(physical_segments_zero=after['segment.current'] == 0,
                physical_reserved_bytes_zero=after['reserved_bytes.current'] == 0,
                active_count_zero=after['allocation.current'] == 0,
                freed_every_pre_drain_segment=after['num_host_free'] - before['num_host_free'] == before['segment.current'],
                no_new_host_allocations=after['num_host_alloc'] == before['num_host_alloc'])
            self.report['checks'] = checks
            self.report['allocated_bytes_zero_informational'] = after.get('allocated_bytes.current') == 0
            require(all(checks.values()), 'private host drain did not establish actual deallocation')
            self.report['qualified'] = True
        except Exception as exc:
            self._error('finish_after_loop', exc)
            self.report['qualified'] = False
        finally:
            if self.storage_refs:
                self.report['tracked_storages'] = self._storage_states()
            for obj, name, existed, previous, installed in reversed(self.patches):
                if getattr(obj, name) is not installed:
                    self._error('hook_restore', ShutdownRefused('hook changed unexpectedly: ' + name))
                    self.report['qualified'] = False
                    continue
                if existed:
                    setattr(obj, name, previous)
                else:
                    delattr(obj, name)
            if self.loop is not None and hasattr(self, 'task_factory'):
                if self.loop.get_task_factory() is self.task_factory:
                    self.loop.set_task_factory(self.old_factory)
                else:
                    self._error('hook_restore', ShutdownRefused('task factory changed unexpectedly'))
                    self.report['qualified'] = False
            self.copy_events.clear()
            self.stage = 'finished'
            self._mark('finished', qualified=self.report['qualified'])
            write_json(self.out / 'result.json', self.report)
        return self.report
