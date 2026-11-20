"""CPU lifecycle controls: real storage aliases/tasks/threads, fake CUDA only.

These do not qualify hardware/DMA; the independently audited public capture does.
Run with CUDA_VISIBLE_DEVICES='' and the pinned interpreter.
"""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shutdown


class FakeTorch:
    def __init__(self, release='drain'):
        import torch
        assert not torch.cuda.is_initialized()
        self.Tensor = torch.Tensor
        self.__version__ = shutdown.TORCH_VERSION
        self.version = SimpleNamespace(git_version=shutdown.TORCH_GIT, cuda=shutdown.CUDA_BUILD)
        self.calls = []
        self.stats = {'allocation.current': 1, 'segment.current': 1,
                      'reserved_bytes.current': shutdown.VMU_STAGING_BYTES, 'allocated_bytes.current': shutdown.VMU_STAGING_BYTES,
                      'num_host_alloc': 1, 'num_host_free': 0}
        self.cuda = SimpleNamespace(memory=SimpleNamespace(host_memory_stats=lambda: dict(self.stats)),
                                    synchronize=lambda: self.calls.append('fence'))

        def empty_cache():
            self.calls.append('release')
            if release == 'error':
                raise RuntimeError('injected private release failure')
            if release == 'drain':
                freed = self.stats['num_host_free'] + self.stats['segment.current']
                self.stats.update({'allocation.current': 0, 'segment.current': 0,
                                   'reserved_bytes.current': 0, 'num_host_free': freed})
                # Deliberately nonzero: event-accounting active bytes are NOT a
                # physical-deallocation/alias test, before or after the drain.
        self._C = SimpleNamespace(_host_emptyCache=empty_cache)


class FakeEvent:
    def __init__(self, ready=True):
        self.ready, self.queries = ready, 0

    def query(self):
        self.queries += 1
        return self.ready


class FakePool:
    def __init__(self, event=True, ready=True):
        self.swapped_sessions = {}
        self.event, self.ready = event, ready

    def allocate_and_swap(self, session_id, kv_cache_gpu, gpu_device=0):
        image = kv_cache_gpu.clone()
        self.swapped_sessions[session_id] = SimpleNamespace(cpu_data=image,
            size_bytes=image.numel() * image.element_size(),
            completion_event=FakeEvent(self.ready) if self.event else None)
        return image.numel() * image.element_size()

    def restore_and_copy(self, session_id, gpu_device=0, event_out=None):
        image = self.swapped_sessions.pop(session_id).cpu_data.clone()
        if self.event and event_out is not None:
            event_out.append(FakeEvent(self.ready))
        return image


class FakeLease:
    def __init__(self):
        self.sessions, self.lock = {}, threading.Lock()
        self.stop, self.close_calls = threading.Event(), 0
        self.monitor_thread = threading.Thread(target=self.stop.wait, name='r9w-cpu-lease')
        self.monitor_thread.start()

    def close(self, timeout=5):
        self.close_calls += 1
        self.stop.set()
        self.monitor_thread.join(timeout)
        return not self.monitor_thread.is_alive()


class FakeVMU:
    def __init__(self):
        import torch
        class PinnedCPUControl(torch.Tensor):
            # Fake pin predicate only; real CPU storage/alias/GC ownership.
            def is_pinned(self):
                return True
        self.staging = torch.empty(shutdown.VMU_STAGING_BYTES, dtype=torch.uint8).as_subclass(PinnedCPUControl)
        self.staging_size, self.device_id = shutdown.VMU_STAGING_BYTES, 0
        self.lock = threading.Lock()


class Fixture:
    def __init__(self, out, *, release='drain', missing_event=False, event_ready=True, join_timeout=5.0,
                 copy_inventory='observed_positive'):
        self.torch = FakeTorch(release)
        self.gate = shutdown.ShutdownGate(Path(out) / 'shutdown', enabled=True,
            torch_module=self.torch, join_timeout=join_timeout, copy_inventory=copy_inventory)
        self.pool = FakePool(event=not missing_event, ready=event_ready)
        self.pool_module = SimpleNamespace(HostSwapPool=FakePool, _global_swap_pool=self.pool)
        self.manager = SimpleNamespace(_sessions={})
        self.vmu = FakeVMU()
        self.vmu_module = SimpleNamespace(_global_vmus={0: self.vmu})
        self.controls, self.hold = {}, []
        self.lease = FakeLease()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='r9w-cpu-register')
        self.server = SimpleNamespace(_registration_executor=self.executor,
            _pending_tasks={}, _task_results={}, is_running=True,
            tcp_server=SimpleNamespace(is_serving=lambda: False), transport=None, result_transport=None)
        self.observer_stop = threading.Event()
        self.observer = threading.Thread(target=self.observer_stop.wait, name='r9w-cpu-observer')
        self.listener = SimpleNamespace(_listener=None)
        self.original_swap = FakePool.allocate_and_swap
        self.original_restore = FakePool.restore_and_copy
        self.observation = None

    async def run(self, mutate=None, *, keep_observer=False, copies=True):
        import torch
        loop = asyncio.get_running_loop()
        self.gate.bind(self.server, self.manager, self.controls, loop,
                       pool_module=self.pool_module, lease_manager_getter=lambda: self.lease,
                       vmu_module=self.vmu_module)
        self.observer.start()
        self.gate.observer_started(self.observer, self.listener)
        self.torch.stats.update({'allocation.current': 2, 'segment.current': 2,
                                'reserved_bytes.current': shutdown.VMU_STAGING_BYTES + 64, 'num_host_alloc': 2})
        source = torch.arange(8, dtype=torch.float32)
        # Exercise actual executor/asyncio completion tracking and positional
        # versus keyword pass-through without touching CUDA.
        if copies:
            await asyncio.to_thread(self.pool.allocate_and_swap, 'sid', source)
        else:
            self.gate._watch(source, 'sid', 'resident_cpu_control')
        self.observation = self.gate.observe()
        if mutate is not None:
            mutate(self, source)
        if copies:
            events = []
            restored = await loop.run_in_executor(None, self.pool.restore_and_copy, 'sid', 0, events)
            self.gate._watch(restored, 'sid', 'test_final_result')
            del restored
        del source
        await loop.run_in_executor(self.executor, lambda: 7)
        if not keep_observer:
            self.observer_stop.set()
        await self.gate.before_server_stop()
        self.server.is_running = False
        self.executor.shutdown(wait=True)
        self.server._registration_executor = None
        await self.gate.after_server_stop()

    def finish(self, worker_error=None):
        return self.gate.finish_after_loop(worker_error=worker_error)

    def cleanup(self):
        self.observer_stop.set()
        self.lease.close(timeout=1)
        if self.observer.ident is not None:
            self.observer.join(1)
        self.executor.shutdown(wait=True)
        self.hold.clear()
        self.controls.clear()
        self.manager._sessions.clear()
        self.pool.swapped_sessions.clear()
        self.vmu.staging = None
        if self.gate.stage != 'finished':
            self.finish(worker_error=RuntimeError('CPU fixture cleanup before completion'))


class ShutdownTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='r9w-shutdown-cpu-')
        self.addCleanup(self.tmp.cleanup)

    def fixture(self, **kwargs):
        value = Fixture(self.tmp.name, **kwargs)
        self.addCleanup(value.cleanup)
        return value

    def progress_monitor(self, *, live_bar=False, unknown_type=False):
        from tqdm._monitor import TMonitor
        from tqdm.std import tqdm as ProgressBar
        class SelectedProgress(ProgressBar):
            _instances = weakref.WeakSet()
            monitor_interval = 0
            monitor = None
        class UnknownMonitor(TMonitor):
            pass
        bar = SelectedProgress(total=1, file=io.StringIO()) if live_bar else None
        monitor = (UnknownMonitor if unknown_type else TMonitor)(SelectedProgress, 10)
        def cleanup():
            if bar is not None:
                bar.close()
            monitor.was_killed.set()
            monitor.join(timeout=1)
        self.addCleanup(cleanup)
        return monitor, bar

    def assert_refused(self, fixture, report, *, before_fence=False):
        self.assertFalse(report['qualified'])
        self.assertFalse(report['drain']['called'])
        self.assertTrue(report['errors'])
        self.assertTrue((fixture.gate.out / 'result.json').exists())
        if before_fence:
            self.assertNotIn('fence', fixture.torch.calls)
            if report['staging_owner'] is not None:
                self.assertFalse(report['staging_owner']['released'])

    def test_actual_weak_storage_and_producer_lifecycle_drains_once_in_order(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assertTrue(report['qualified'], report['errors'])
        self.assertEqual(fixture.torch.calls, ['fence', 'release'])
        self.assertTrue(all(row['storage_expired'] for row in report['tracked_storages']))
        self.assertTrue(all(row['done'] and row['completed_ns'] for row in report['tasks'] + report['futures']))
        self.assertTrue(all(not row['alive'] for row in report['threads']))
        self.assertEqual([row['direction'] for row in report['copies']], ['allocate_and_swap', 'restore_and_copy'])
        self.assertTrue(all(row['event_ready_after_fence'] for row in report['copies']))
        self.assertEqual(report['host_snapshots']['after_gc']['host']['allocation.current'], 2)
        self.assertFalse(report['allocated_bytes_zero_informational'])
        self.assertTrue(all(report['checks'].values()))
        self.assertIs(FakePool.allocate_and_swap, fixture.original_swap)
        self.assertIs(FakePool.restore_and_copy, fixture.original_restore)
        self.assertNotIn('submit', vars(fixture.executor))
        self.assertNotIn('run_in_executor', vars(fixture.gate.loop))
        self.assertIsNone(fixture.gate.loop.get_task_factory())
        events = {row['event']: row['monotonic_ns'] for row in report['events']}
        order = ['bound', 'vmu_staging_captured', 'before_server_stop', 'after_server_stop', 'after_loop',
                 'fence_begin', 'fence_end', 'vmu_staging_release_begin', 'vmu_staging_released',
                 'gc_begin', 'gc_end', 'quiescent', 'drain_begin', 'drain_end', 'finished']
        self.assertEqual([events[name] for name in order], sorted(events[name] for name in order))
        with self.assertRaisesRegex(shutdown.ShutdownRefused, 'only once'):
            fixture.finish()

    def test_current_owner_inventory_is_real_pointer_bytes_and_host_census(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        row = fixture.observation
        self.assertEqual(row['host_mappings'], {'sid': 32})
        self.assertEqual(row['host_allocator']['reserved_bytes.current'], shutdown.VMU_STAGING_BYTES + 64)
        tensor, = row['host_tensors']['sid']
        self.assertEqual((tensor['shape'], tensor['logical_bytes'], tensor['storage_bytes']), ([8], 32, 32))
        self.assertGreater(tensor['storage_data_ptr'], 0)
        self.assertTrue(fixture.finish()['qualified'])

    def test_default_positive_copy_policy_refuses_actual_zero_copy_lifecycle(self):
        fixture = self.fixture()
        asyncio.run(fixture.run(copies=False))
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertEqual(report['copies'], [])
        self.assertEqual(fixture.torch.calls, ['fence'])
        self.assertTrue(all(row['storage_expired'] for row in report['tracked_storages']))
        self.assertIn('actual copy completion was not established', report['errors'][-1]['error'])

    def test_explicit_zero_copy_lifecycle_still_fences_expires_and_drains(self):
        fixture = self.fixture(copy_inventory='exactly_zero')
        asyncio.run(fixture.run(copies=False))
        report = fixture.finish()
        self.assertTrue(report['qualified'], report['errors'])
        self.assertEqual(report['copy_inventory'], 'exactly_zero')
        self.assertEqual(report['copies'], [])
        self.assertEqual(fixture.torch.calls, ['fence', 'release'])
        self.assertGreater(len(report['tracked_storages']), 0)
        self.assertTrue(all(row['storage_expired'] and row['tensor_wrappers_alive'] == 0
                            for row in report['tracked_storages']))
        self.assertGreater(report['host_snapshots']['after_gc']['host']['reserved_bytes.current'], 0)
        self.assertTrue(all(report['checks'].values()))

    def test_exactly_zero_rejects_actual_unexpected_copy_lifecycle(self):
        fixture = self.fixture(copy_inventory='exactly_zero')
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertEqual(len(report['copies']), 2)
        self.assertIn('unexpected copy', report['errors'][-1]['error'])

    def test_exactly_zero_retains_all_other_quiescence_requirements(self):
        changes = ('fence_error', 'storage_alias', 'staging_alias', 'owner', 'lease', 'producer',
                   'worker', 'missing_storage', 'copy_journal', 'copy_event', 'non_draining')
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory(prefix='zero-copy-refusal-') as out:
                fixture = Fixture(out, copy_inventory='exactly_zero', join_timeout=.03,
                                  release='noop' if change == 'non_draining' else 'drain')
                try:
                    def mutate(value, source):
                        if change == 'storage_alias': value.hold.append(source.detach())
                        if change == 'staging_alias': value.hold.append(value.vmu.staging.detach())
                        if change == 'owner': value.controls['live'] = source
                        if change == 'lease':
                            value.lease.sessions['sid'] = SimpleNamespace(state=SimpleNamespace(value='active'),
                                refs={'tensor'}, reference_count={'tensor': 1}, cleanup_in_progress=False)
                    asyncio.run(fixture.run(mutate, copies=False, keep_observer=change == 'producer'))
                    if change == 'fence_error':
                        def bad_fence():
                            raise RuntimeError('injected fence failure')
                        fixture.torch.cuda.synchronize = bad_fence
                    if change == 'missing_storage': fixture.gate._storage_states = lambda: []
                    if change == 'copy_journal': fixture.gate._mark('copy_begin', index=0)
                    if change == 'copy_event': fixture.gate.copy_events[0] = FakeEvent()
                    report = fixture.finish(RuntimeError('worker failed') if change == 'worker' else None)
                    self.assertFalse(report['qualified'])
                    self.assertTrue(report['errors'])
                    self.assertEqual(report['drain']['called'], change == 'non_draining')
                    if change in ('owner', 'lease', 'producer', 'worker'):
                        self.assertNotIn('fence', fixture.torch.calls)
                    if change == 'non_draining':
                        self.assertEqual(fixture.torch.calls, ['fence', 'release'])
                        self.assertGreater(report['host_snapshots']['after_drain']['host']['reserved_bytes.current'], 0)
                finally:
                    fixture.cleanup()

    def test_copy_inventory_is_an_explicit_closed_enum(self):
        for value in (None, True, False, '', 'allow_empty', [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(shutdown.ShutdownRefused, 'copy inventory'):
                shutdown.ShutdownGate(Path(self.tmp.name) / 'never_created', enabled=True, copy_inventory=value)

    def test_exact_staging_owner_stays_live_during_serving_then_expires_after_detach(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        before = fixture.gate.report['staging_owner']
        metadata = before['tensor']
        self.assertEqual(metadata['shape'], [shutdown.VMU_STAGING_BYTES])
        self.assertEqual(metadata['storage_bytes'], shutdown.VMU_STAGING_BYTES)
        self.assertEqual(before['tensor_identity'], id(fixture.vmu.staging))
        serving = fixture.observation['process_staging']
        self.assertEqual(serving['current_tensor'], metadata)
        self.assertTrue(serving['same_tensor'] and serving['tensor_weak_alive'])
        self.assertFalse(serving['storage_expired'])
        report = fixture.finish()
        self.assertTrue(report['qualified'], report['errors'])
        owner = report['staging_owner']
        self.assertEqual(owner['before_release']['current_tensor'], metadata)
        self.assertTrue(owner['released'])
        self.assertIsNone(fixture.vmu.staging)
        self.assertIs(fixture.vmu_module._global_vmus[0], fixture.vmu)
        self.assertTrue(owner['after_gc']['field_is_none'] and owner['after_gc']['storage_expired'])
        self.assertFalse(owner['after_gc']['tensor_weak_alive'])
        tracked = [row for row in report['tracked_storages'] if row['storage_cdata'] == metadata['storage_cdata']]
        self.assertEqual(len(tracked), 1)
        self.assertTrue(tracked[0]['storage_expired'])

    def test_replaced_staging_is_refused_without_touching_replacement(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        replacement = fixture.vmu.staging.clone()
        fixture.vmu.staging = replacement
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertIs(fixture.vmu.staging, replacement)
        self.assertFalse(report['staging_owner']['released'])
        self.assertFalse(report['staging_owner']['before_release']['same_tensor'])

    def test_surviving_staging_alias_refuses_private_drain_after_exact_owner_detach(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        alias = fixture.vmu.staging.detach()
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertTrue(report['staging_owner']['released'])
        self.assertIsNone(fixture.vmu.staging)
        self.assertFalse(report['staging_owner']['after_gc']['storage_expired'])
        self.assertEqual(alias.data_ptr(), report['staging_owner']['tensor']['data_ptr'])

    def test_replaced_global_vmu_does_not_authorize_original_or_new_owner_release(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        original_tensor = fixture.vmu.staging
        replacement = FakeVMU()
        replacement_tensor = replacement.staging
        fixture.vmu_module._global_vmus[0] = replacement
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertIs(fixture.vmu.staging, original_tensor)
        self.assertIs(replacement.staging, replacement_tensor)
        self.assertFalse(report['staging_owner']['before_release']['global_owner_same'])

    def test_changed_staging_geometry_on_same_tensor_refuses_release(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        identity = id(fixture.vmu.staging)
        fixture.vmu.staging.resize_(1)
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertEqual(id(fixture.vmu.staging), identity)
        state = report['staging_owner']['before_release']
        self.assertTrue(state['same_tensor'])
        self.assertFalse(state['metadata_matches_capture'])
        self.assertFalse(report['staging_owner']['released'])

    def test_bad_pre_request_staging_geometry_pin_or_owner_census_refuses(self):
        import torch
        def change(value, name):
            if name == 'size':
                value.vmu.staging = value.vmu.staging[:-1]
            elif name == 'dtype':
                value.vmu.staging = value.vmu.staging.view(torch.int16)
            elif name == 'pageable':
                value.vmu.staging = torch.empty(shutdown.VMU_STAGING_BYTES, dtype=torch.uint8)
            elif name == 'declared':
                value.vmu.staging_size -= 1
            elif name == 'missing':
                value.vmu_module._global_vmus.clear()
            elif name == 'extra':
                value.vmu_module._global_vmus[1] = object()
        for name in ('size', 'dtype', 'pageable', 'declared', 'missing', 'extra'):
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix='r9w-staging-negative-') as out:
                fixture = Fixture(out)
                try:
                    change(fixture, name)
                    with self.assertRaises(shutdown.ShutdownRefused):
                        asyncio.run(fixture.run())
                    report = fixture.finish(worker_error=RuntimeError('pre-request staging refused'))
                    self.assert_refused(fixture, report, before_fence=True)
                finally:
                    fixture.cleanup()

    def test_alias_storage_outlives_original_tensor_and_refuses_drain(self):
        fixture = self.fixture()
        def keep_alias(value, source):
            image = value.pool.swapped_sessions['sid'].cpu_data
            value.hold.append(image.detach())  # Different tensor wrapper, shared C++ storage.
        asyncio.run(fixture.run(keep_alias))
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertTrue(any(not row['storage_expired'] and row['tensor_wrappers_alive'] == 0
                            for row in report['tracked_storages']))

    def test_control_alias_map_blocks_before_fence_and_does_not_erase_it(self):
        fixture = self.fixture(join_timeout=0.03)
        asyncio.run(fixture.run(lambda value, source: value.controls.update(saved=source)))
        self.assert_refused(fixture, fixture.finish(), before_fence=True)
        self.assertIn('saved', fixture.controls)
        self.assertEqual(fixture.lease.close_calls, 0)

    def test_session_owner_blocks_without_cleanup_all(self):
        fixture = self.fixture(join_timeout=0.03)
        def keep_session(value, source):
            value.manager._sessions['unclosed'] = SimpleNamespace(kv_cache=source, bytes_used=32, is_swapped=False)
        asyncio.run(fixture.run(keep_session))
        self.assert_refused(fixture, fixture.finish(), before_fence=True)
        self.assertIn('unclosed', fixture.manager._sessions)

    def test_cleaned_lease_tombstone_is_not_a_live_owner(self):
        fixture = self.fixture()
        fixture.lease.sessions['sid'] = SimpleNamespace(state=SimpleNamespace(value='cleaned'),
            refs=set(), reference_count={}, cleanup_in_progress=False)
        asyncio.run(fixture.run())
        self.assertTrue(fixture.finish()['qualified'])

    def test_active_lease_refuses_close_that_would_hide_owner(self):
        fixture = self.fixture(join_timeout=0.03)
        fixture.lease.sessions['sid'] = SimpleNamespace(state=SimpleNamespace(value='active'),
            refs={'tensor'}, reference_count={'tensor': 1}, cleanup_in_progress=False)
        asyncio.run(fixture.run())
        self.assert_refused(fixture, fixture.finish(), before_fence=True)
        self.assertEqual(fixture.lease.close_calls, 0)

    def test_worker_error_refuses_drain_even_with_empty_owners(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        report = fixture.finish(RuntimeError('actual worker failed'))
        self.assert_refused(fixture, report, before_fence=True)
        self.assertIn('actual worker failed', report['worker_error'])

    def test_observer_still_alive_refuses_before_fence(self):
        fixture = self.fixture(join_timeout=0.03)
        asyncio.run(fixture.run(keep_observer=True))
        report = fixture.finish()
        self.assert_refused(fixture, report, before_fence=True)
        self.assertTrue(any(row['alive'] for row in report['threads']))

    def test_unaccounted_python_producer_is_preserved_and_refuses_drain(self):
        fixture = self.fixture()
        monitor, _ = self.progress_monitor()
        asyncio.run(fixture.run())
        stop = threading.Event()
        thread = threading.Thread(target=stop.wait, name='r9w-unknown-cpu-producer')
        thread.start()
        try:
            report = fixture.finish()
            self.assert_refused(fixture, report, before_fence=True)
            self.assertEqual([row['name'] for row in report['unaccounted_python_threads']],
                             ['r9w-unknown-cpu-producer'])
            self.assertTrue(thread.is_alive())
            self.assertTrue(monitor.is_alive())
            self.assertFalse(report['progress_monitors'][0]['stop_requested'])
        finally:
            stop.set()
            thread.join(1)

    def test_actual_empty_progress_monitor_is_stopped_with_bounded_evidence(self):
        fixture = self.fixture()
        monitor, _ = self.progress_monitor()
        asyncio.run(fixture.run())
        self.assertEqual(fixture.gate.join_timeout, 5.0)
        mark = fixture.gate._mark
        def delayed_mark(event, **values):
            if event == 'progress_monitor_stop':
                # The shared deadline includes fsynced evidence before signal.
                # A positive real-thread test must use the real five-second
                # contract, not assume all scheduling/I/O fits in30ms.
                threading.Event().wait(0.075)
            return mark(event, **values)
        with patch.object(monitor, 'exit', side_effect=AssertionError('unbounded exit forbidden')), \
                patch.object(fixture.gate, '_mark', side_effect=delayed_mark):
            report = fixture.finish()
        self.assertTrue(report['qualified'], report['errors'])
        row, = report['progress_monitors']
        self.assertEqual(row['actual_type'], 'tqdm._monitor.TMonitor')
        self.assertEqual(row['tqdm_version'], shutdown.TQDM_VERSION)
        self.assertTrue(row['serving_quiescent'] and row['known_lifecycle'])
        self.assertEqual(row['bars_before'], 0)
        self.assertTrue(row['thread_before']['alive'])
        self.assertTrue(row['stop_requested'] and row['stop_event_after'])
        self.assertFalse(row['thread_after']['alive'])
        self.assertLessEqual(row['started_ns'], row['stop_signal_ns'])
        self.assertLessEqual(row['stop_signal_ns'], row['completed_ns'])

    def test_progress_monitor_with_live_bar_is_not_stopped_or_ignored(self):
        fixture = self.fixture()
        monitor, bar = self.progress_monitor(live_bar=True)
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assert_refused(fixture, report, before_fence=True)
        row, = report['progress_monitors']
        self.assertEqual(row['bars_before'], 1)
        self.assertFalse(row['stop_requested'])
        self.assertTrue(monitor.is_alive())
        self.assertFalse(monitor.was_killed.is_set())
        self.assertFalse(bar.disable)

    def test_unknown_progress_monitor_subclass_is_not_name_whitelisted(self):
        fixture = self.fixture()
        monitor, _ = self.progress_monitor(unknown_type=True)
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assert_refused(fixture, report, before_fence=True)
        self.assertEqual(report['progress_monitors'], [])
        self.assertEqual(report['unaccounted_python_threads'][0]['name'], 'tqdm_monitor')
        self.assertTrue(monitor.is_alive())

    def test_already_ended_observed_monitor_records_no_fabricated_stop(self):
        fixture = self.fixture()
        monitor, _ = self.progress_monitor()
        def ended(value, source):
            monitor.was_killed.set()
            monitor.join(timeout=1)
        asyncio.run(fixture.run(ended))
        report = fixture.finish()
        self.assertTrue(report['qualified'], report['errors'])
        row, = report['progress_monitors']
        self.assertFalse(row['thread_before']['alive'])
        self.assertTrue(row['stop_event_before'] and row['stop_event_after'])
        self.assertFalse(row['stop_requested'])
        self.assertIsNone(row['stop_signal_ns'])

    def test_progress_monitor_not_stopped_while_serving_producer_lives(self):
        fixture = self.fixture(join_timeout=0.03)
        monitor, _ = self.progress_monitor()
        asyncio.run(fixture.run(keep_observer=True))
        report = fixture.finish()
        self.assert_refused(fixture, report, before_fence=True)
        row, = report['progress_monitors']
        self.assertFalse(row['serving_quiescent'] or row['stop_requested'])
        self.assertTrue(monitor.is_alive())

    def test_intermediate_metadata_omission_is_explicit_and_barrier_complete(self):
        fixture = self.fixture()
        observations = []
        def extra_owners(value, source):
            for index in range(1, 80):
                value.pool.allocate_and_swap(session_id=str(index), kv_cache_gpu=source)
                if index in (4, 78, 79):
                    observations.append(value.gate.observe())
            for index in range(1, 80):
                del value.pool.swapped_sessions[str(index)]
        asyncio.run(fixture.run(extra_owners))
        for row in observations[:2]:
            self.assertFalse(row['host_tensor_inventory_complete'])
            self.assertEqual(row['host_tensor_inventory_scope'], 'omitted_intermediate_fleet')
            self.assertFalse(row['host_tensors'])
        barrier = observations[-1]
        self.assertEqual(len(barrier['host_mappings']), 80)
        self.assertTrue(barrier['host_tensor_inventory_complete'])
        self.assertEqual(len(barrier['host_tensors']), 80)
        pointers = [rows[0]['storage_data_ptr'] for rows in barrier['host_tensors'].values()]
        self.assertEqual(len(set(pointers)), 80)
        self.assertTrue(fixture.finish()['qualified'])

    def test_missing_actual_event_refuses_after_fence(self):
        fixture = self.fixture(missing_event=True)
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertIn('fence', fixture.torch.calls)
        self.assertFalse(report['copies'][0]['event_recorded'])

    def test_unfinished_event_refuses_after_fence(self):
        fixture = self.fixture(event_ready=False)
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assert_refused(fixture, report)
        self.assertIs(report['copies'][0]['event_ready_after_fence'], False)

    def test_private_error_retains_trace_and_pre_drain_observations(self):
        fixture = self.fixture(release='error')
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assertFalse(report['qualified'])
        self.assertTrue(report['drain']['called'])
        self.assertFalse(report['drain']['returned'])
        self.assertIsNone(report['drain']['end_ns'])
        self.assertIn('after_gc', report['host_snapshots'])
        self.assertNotIn('after_drain', report['host_snapshots'])
        self.assertIn('injected private', json.dumps(report['errors']))

    def test_private_noop_cannot_pass_from_empty_python_owners(self):
        fixture = self.fixture(release='noop')
        asyncio.run(fixture.run())
        report = fixture.finish()
        self.assertFalse(report['qualified'])
        self.assertTrue(report['drain']['returned'])
        self.assertFalse(report['checks']['physical_segments_zero'])
        self.assertFalse(report['checks']['freed_every_pre_drain_segment'])

    def test_missing_host_counter_refuses_without_private_call(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        del fixture.torch.stats['num_host_free']
        self.assert_refused(fixture, fixture.finish(), before_fence=True)

    def test_nonempty_cached_footprint_is_required_for_nonvacuity(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        fixture.torch.stats.update({'segment.current': 0, 'reserved_bytes.current': 0})
        self.assert_refused(fixture, fixture.finish())

    def test_unfinished_future_is_real_lifecycle_failure(self):
        fixture = self.fixture()
        asyncio.run(fixture.run())
        future = Future()
        fixture.gate._track(future, 'injected_unfinished_real_future')
        self.assert_refused(fixture, fixture.finish(), before_fence=True)
        future.cancel()

    def test_task_receipts_do_not_keep_completed_tensor_results_alive(self):
        fixture = self.fixture()
        async def body():
            await fixture.run()
            import torch
            async def result():
                return torch.arange(4)
            task = asyncio.create_task(result())
            tensor = await task
            fixture.gate._watch(tensor, 'result', 'completed_task_result')
            reference = weakref.ref(tensor)
            del tensor, task
            await asyncio.sleep(0)  # Run actual completion callbacks; not a timing delay.
            return reference
        reference = asyncio.run(body())
        gc.collect()
        self.assertIsNone(reference())
        self.assertTrue(fixture.finish()['qualified'])

    def test_completed_future_identity_reuse_keeps_every_receipt(self):
        gate = shutdown.ShutdownGate(Path(self.tmp.name) / 'gate', enabled=False)
        for index in range(30):
            future = Future()
            gate._track(future, 'real_future')
            gate._track(future, 'duplicate')
            future.set_result(index)
            del future
        self.assertEqual(len(gate.futures), 30)
        self.assertTrue(all(row['done'] for reference, row in gate.futures.values()))

    def test_wrong_order_never_calls_cuda_and_still_saves_failure(self):
        fake = FakeTorch()
        gate = shutdown.ShutdownGate(Path(self.tmp.name) / 'gate', enabled=True, torch_module=fake)
        report = gate.finish_after_loop()
        self.assertFalse(report['qualified'])
        self.assertEqual(fake.calls, [])
        self.assertTrue((gate.out / 'result.json').exists())

    def test_unsupported_build_or_missing_private_binding_refuses_bind(self):
        for name, value in [('__version__', 'unsupported'), ('_C', SimpleNamespace())]:
            fake = FakeTorch()
            setattr(fake, name, value)
            gate = shutdown.ShutdownGate(Path(self.tmp.name) / name, enabled=True, torch_module=fake)
            with self.assertRaises(RuntimeError):
                gate.bind(None, None, None, None)
            self.assertFalse(gate.finish_after_loop()['qualified'])
            self.assertEqual(fake.calls, [])

    def test_disabled_path_does_not_import_torch_or_install_hooks(self):
        script = (f'import runpy,sys,asyncio,pathlib; m=runpy.run_path({shutdown.__file__!r}); '
            f'g=m["ShutdownGate"]({str(Path(self.tmp.name) / "disabled")!r},enabled=False); '
            'g.bind(None,None,None,None); g.observer_started(None,None); '
            'asyncio.run(g.before_server_stop()); asyncio.run(g.after_server_stop()); '
            'r=g.finish_after_loop(); assert not r["qualified"] and not r["drain"]["called"]; '
            'assert "torch" not in sys.modules; assert "transformers" not in sys.modules')
        result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_capture_directory_must_be_fresh(self):
        with self.assertRaises(FileExistsError):
            shutdown.ShutdownGate(self.tmp.name, enabled=True)


if __name__ == '__main__':
    unittest.main()
