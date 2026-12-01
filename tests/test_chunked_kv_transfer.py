"""Chunked KV park/restore yields the GPU guard to queued work between chunks.

Real HostSwapPool, KVSessionManager and GPU guard on CPU tensors with CUDA
doubles (as test_kv_placement_contract). Every tensor copy is logged with the
owner of the guard at that moment, so a test can prove (1) queued work runs
between chunks, (2) no transfer copy is issued while another task holds the
guard, (3) a restore holds all its device memory before the first yield.
"""
import asyncio
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

LAYERS = 4                       # 8 tensors of 16 bytes
TENSOR_BYTES = 16


def _kv(value=1.0):
    return tuple((torch.full((1, 1, 2, 2), value + i), torch.full((1, 1, 2, 2), -value - i))
                 for i in range(LAYERS))


@pytest.fixture
def env(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools, copy2d, transfer_chunks
    from djinn.server import session_manager as sm_module
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=HostMemoryBudget(1024 * 1024))
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *_a: None)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_a: None)
    noop = lambda: None
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=noop, record_swap_failure=noop,
        record_restore_success=noop, record_restore_failure=noop))
    log = []                      # (event, detail, guard owner name or None)

    def owner():
        task = serial._owner_task
        return task.get_name() if task is not None else None

    def host_alloc(data):
        return torch.empty(data.shape, dtype=data.dtype, device='cpu')

    def device_alloc(data, device):
        log.append(('alloc', None, owner()))
        return torch.empty_like(data, device='cpu')

    monkeypatch.setattr(pools, '_allocate_host_kv_tensor', host_alloc)
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor', device_alloc)

    def logged_copy(dst, src):
        log.append(('copy', None, owner()))
        dst.copy_(src)
        return True

    monkeypatch.setattr(copy2d, 'copy_2d', logged_copy)
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))

    class Event:
        def record(self, _stream=None):
            pass

        def synchronize(self):
            log.append(('chunk_sync', None, owner()))

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(wait_event=lambda *_: None))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    sessions = SimpleNamespace(lock=threading.RLock(), sessions={})
    monkeypatch.setattr(sm_module, 'get_session_manager', lambda: sessions)
    for key in transfer_chunks.STATS:
        monkeypatch.setitem(transfer_chunks.STATS, key, type(transfer_chunks.STATS[key])())
    manager = module.KVSessionManager()

    def add(session_id='s'):
        sess = module.KVSession(session_id, 0, kv_cache=_kv(), bytes_used=LAYERS * 2 * TENSOR_BYTES)
        manager._sessions[session_id] = sess
        manager.stats['kv_bytes_pinned'] += sess.bytes_used
        return sess

    return SimpleNamespace(pool=pool, module=module, manager=manager, add=add, log=log,
                           serial=serial, completion=completion, stats=transfer_chunks.STATS,
                           monkeypatch=monkeypatch)


def _chunks(env, nbytes, policy='all'):
    env.monkeypatch.setenv('DJINN_KV_TRANSFER_CHUNK_BYTES', str(nbytes))
    env.monkeypatch.setenv('DJINN_KV_TRANSFER_YIELD', policy)


async def _waiter(env, entered, hold=0.05, name='decode'):
    """A queued 'decode': holds the guard for ``hold`` seconds once it gets it."""
    asyncio.current_task().set_name(name)
    async with env.serial.gpu_execution_guard(phase='decode'):
        env.log.append(('waiter_in', None, env.serial._owner_task.get_name()))
        entered.set()
        await asyncio.sleep(hold)
        env.log.append(('waiter_out', None, env.serial._owner_task.get_name()))


class _Log(list):
    def __init__(self, hook):
        super().__init__()
        self.hook = hook

    def append(self, row):
        self.hook(self, row)


def _install_waiter_log(env, hold=0.05):
    """Replace env.log with a list that queues a waiter at the first copy."""
    loop = asyncio.get_running_loop()
    state = SimpleNamespace(task=None, entered=asyncio.Event(), started=False)

    def hook(log, row):
        list.append(log, row)
        if row[0] == 'copy' and not state.started:
            state.started = True

            def start():
                state.task = asyncio.ensure_future(_waiter(env, state.entered, hold))
            loop.call_soon_threadsafe(start)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                lock = env.serial._lock
                if lock is not None and any(not w.done() for w in (lock._waiters or ())):
                    break
                time.sleep(0.001)
    new = _Log(hook)
    env.log = new
    return state, new


def _patch_log(env, new):
    """Point the fixture's closures at the new log list."""
    import djinn.server.copy2d as copy2d
    from djinn.server import host_swap_pool_v2 as pools
    serial = env.serial

    def owner():
        task = serial._owner_task
        return task.get_name() if task is not None else None

    def logged_copy(dst, src):
        new.append(('copy', None, owner()))
        dst.copy_(src)
        return True

    def device_alloc(data, device):
        new.append(('alloc', None, owner()))
        return torch.empty_like(data, device='cpu')

    class Event:
        def record(self, _stream=None):
            pass

        def synchronize(self):
            new.append(('chunk_sync', None, owner()))

    env.monkeypatch.setattr(copy2d, 'copy_2d', logged_copy)
    env.monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor', device_alloc)
    env.monkeypatch.setattr(torch.cuda, 'Event', Event)


def _events(log, name):
    return [i for i, row in enumerate(log) if row[0] == name]


async def _named(coro, name):
    asyncio.current_task().set_name(name)
    return await coro


# -- T1: park -----------------------------------------------------------------

@pytest.mark.asyncio
async def test_t1_queued_work_runs_between_park_chunks(env):
    _chunks(env, 2 * TENSOR_BYTES)                 # a boundary every 2 tensors
    sess = env.add()
    state, log = _install_waiter_log(env)
    _patch_log(env, log)
    result = await _named(env.manager.park_kv_to_host('s'), 'transfer')
    await state.task
    copies = _events(log, 'copy')
    assert result.outcome == 'moved' and sess.is_swapped
    assert len(copies) == 2 * LAYERS
    w_in, w_out = _events(log, 'waiter_in')[0], _events(log, 'waiter_out')[0]
    # The waiter ran before the park's last copy...
    assert w_in < copies[-1], log
    # ...and no transfer copy was issued while it held the guard.
    assert not [i for i in copies if w_in < i < w_out], log
    assert all(log[i][2] == 'transfer' for i in copies), log
    assert env.stats['yields'] >= 1


# -- T2: restore --------------------------------------------------------------

@pytest.mark.asyncio
async def test_t2_restore_allocates_everything_then_yields_between_chunks(env):
    sess = env.add()
    parked = await env.manager.park_kv_to_host('s')      # chunking off for the park
    assert parked.outcome == 'moved'
    _chunks(env, 2 * TENSOR_BYTES)
    state, log = _install_waiter_log(env)
    _patch_log(env, log)
    restored = await _named(env.manager.restore_kv_from_host('s', expected_ticket=parked.ticket),
                            'transfer')
    await state.task
    allocs, copies = _events(log, 'alloc'), _events(log, 'copy')
    assert restored > 0 and not sess.is_swapped
    assert len(allocs) == len(copies) == 2 * LAYERS
    # Every destination exists before the first copy (and so before any yield).
    assert allocs[-1] < copies[0], log
    w_in, w_out = _events(log, 'waiter_in')[0], _events(log, 'waiter_out')[0]
    assert w_in < copies[-1], log
    assert not [i for i in copies if w_in < i < w_out], log
    # Restored content is exact.
    layers = sess.kv_cache.to_legacy_cache() if hasattr(sess.kv_cache, 'to_legacy_cache') else sess.kv_cache
    for got, want in zip(layers, _kv()):
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


# -- T3: no waiter, no release -------------------------------------------------

@pytest.mark.asyncio
async def test_t3_no_queued_work_means_no_release(env):
    _chunks(env, 2 * TENSOR_BYTES)
    sess = env.add()
    parked = await env.manager.park_kv_to_host('s')
    restored = await env.manager.restore_kv_from_host('s', expected_ticket=parked.ticket)
    assert parked.outcome == 'moved' and restored > 0 and not sess.is_swapped
    assert env.stats['boundaries'] == 2 * 3     # 3 boundaries per 8-tensor transfer
    assert env.stats['yields'] == 0


# -- T4: cancellation while waiting to re-acquire ---------------------------------

@pytest.mark.asyncio
async def test_t4_cancel_while_yielded_completes_with_guard_and_reraises(env):
    _chunks(env, 2 * TENSOR_BYTES)
    sess = env.add()
    state, log = _install_waiter_log(env, hold=0.2)
    _patch_log(env, log)
    park = asyncio.ensure_future(_named(env.manager.park_kv_to_host('s'), 'transfer'))
    await state.entered.wait()                    # the park is yielded, the waiter holds
    park.cancel()
    with pytest.raises(asyncio.CancelledError):
        await park
    await state.task
    copies = _events(log, 'copy')
    assert len(copies) == 2 * LAYERS             # the transfer finished...
    assert all(log[i][2] == 'transfer' for i in copies), log   # ...always holding the guard
    # The copy completed, so publication was mandatory: one consistent state.
    assert sess.is_swapped == env.pool.is_swapped('s') == True
    assert not env.serial._lock.locked() and env.serial._owner_task is None


# -- T5: completion unknown while yielded -----------------------------------------

@pytest.mark.asyncio
async def test_t5_completion_unknown_while_yielded_park_is_indeterminate(env):
    _chunks(env, 2 * TENSOR_BYTES)
    sess = env.add()
    state, log = _install_waiter_log(env, hold=0.05)
    _patch_log(env, log)
    park = asyncio.ensure_future(_named(env.manager.park_kv_to_host('s'), 'transfer'))
    await state.entered.wait()
    with pytest.raises(env.completion.GpuCompletionUnknown):   # it poisons, then raises
        env.completion.mark_gpu_completion_unknown(RuntimeError('fault in another holder'), owners=())
    result = await park
    await state.task
    assert result.outcome == 'indeterminate', result
    assert not sess.is_swapped and sess.kv_cache is not None
    copies = _events(log, 'copy')
    w_out = _events(log, 'waiter_out')[0]
    assert not [i for i in copies if i > w_out], log   # nothing issued after the fault


@pytest.mark.asyncio
async def test_t5_completion_unknown_while_yielded_restore_publishes_nothing(env):
    sess = env.add()
    parked = await env.manager.park_kv_to_host('s')
    _chunks(env, 2 * TENSOR_BYTES)
    state, log = _install_waiter_log(env, hold=0.05)
    _patch_log(env, log)
    restore = asyncio.ensure_future(_named(
        env.manager.restore_kv_from_host('s', expected_ticket=parked.ticket), 'transfer'))
    await state.entered.wait()
    with pytest.raises(env.completion.GpuCompletionUnknown):   # it poisons, then raises
        env.completion.mark_gpu_completion_unknown(RuntimeError('fault in another holder'), owners=())
    with pytest.raises(env.completion.GpuCompletionUnknown):
        await restore
    await state.task
    assert sess.is_swapped and sess.kv_cache is None    # nothing published
    assert env.pool.is_swapped('s')                      # host image kept


# -- T6: chunking off ------------------------------------------------------------

@pytest.mark.asyncio
async def test_t6_chunking_off_is_one_uninterrupted_transfer(env):
    env.monkeypatch.delenv('DJINN_KV_TRANSFER_CHUNK_BYTES', raising=False)
    sess = env.add()
    state, log = _install_waiter_log(env)
    _patch_log(env, log)
    result = await _named(env.manager.park_kv_to_host('s'), 'transfer')
    await state.task
    copies = _events(log, 'copy')
    assert result.outcome == 'moved'
    assert _events(log, 'waiter_in')[0] > copies[-1]      # waiter only after the transfer
    assert env.stats['transfers'] == env.stats['boundaries'] == 0


# -- T7: ownership ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_t7_yield_requires_guard_ownership(env):
    with pytest.raises(RuntimeError, match='own the GPU guard'):
        await env.serial.yield_gpu_guard()
    async with env.serial.gpu_execution_guard(phase='x'):
        async def other():
            return await env.serial.yield_gpu_guard()
        with pytest.raises(RuntimeError, match='own the GPU guard'):
            await asyncio.ensure_future(other())
        assert await env.serial.yield_gpu_guard() == (None, None)   # owner, nobody queued


# -- T8: the owning loop stops while a transfer thread waits to resume -------------

def test_t8_stopped_loop_aborts_a_waiting_transfer_thread():
    from djinn.server.transfer_chunks import ChunkYield
    loop = asyncio.new_event_loop()          # never run: nobody will serve the yield
    try:
        hook = ChunkYield(loop, 1)
        outcome = {}

        def transfer():
            try:
                hook.before_copy(1)
                hook.before_copy(1)          # boundary: asks the (stopped) loop to yield
                outcome['result'] = 'continued'
            except RuntimeError as error:
                outcome['result'] = str(error)
        thread = threading.Thread(target=transfer, daemon=True)
        thread.start()
        thread.join(10)
        assert not thread.is_alive(), 'transfer thread blocked forever on a stopped loop'
        assert 'event loop' in outcome['result']
    finally:
        loop.close()


# -- Red-team regressions (chunked7b PLAN change log: D1, D2, C1, C2, C3) -------------

@pytest.fixture
def guard(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import transfer_chunks
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setenv('DJINN_KV_TRANSFER_CHUNK_BYTES', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    for key in transfer_chunks.STATS:
        monkeypatch.setitem(transfer_chunks.STATS, key, type(transfer_chunks.STATS[key])())
    return SimpleNamespace(serial=serial, chunks=transfer_chunks, monkeypatch=monkeypatch)


def _copies(n, pause=0.002, fail=False):
    def transfer(hook):
        for _ in range(n):
            if hook is not None:
                hook.before_copy(1)
            time.sleep(pause)
        if fail:
            raise ValueError('copy failed')
        return n
    return transfer


_D1_SCRIPT = r"""
import asyncio, concurrent.futures, os, sys, time
from djinn.server.gpu_serialization import gpu_execution_guard
from djinn.server.transfer_chunks import run_with_guard_yields, STATS
count, workers, decodes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

def transfer(hook):
    for _ in range(4):
        if hook is not None:
            hook.before_copy(1)
        time.sleep(0.002)
    return 1

async def main():
    if workers:
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(workers))
    done = []
    async def one():
        async with gpu_execution_guard(phase='kv_evict', timeout_seconds=1000):
            result, cancellation = await run_with_guard_yields(transfer)
        done.append(result)
    served = []
    async def decode():
        # Non-transfer work that itself needs the default executor under the guard.
        for _ in range(3):
            async with gpu_execution_guard(phase='decode', timeout_seconds=1000):
                await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.002)
            served.append(1)
            await asyncio.sleep(0.001)
    tasks = [asyncio.ensure_future(one()) for _ in range(count)]
    tasks += [asyncio.ensure_future(decode()) for _ in range(decodes)]
    await asyncio.wait(tasks, timeout=15)
    print(f"done={len(done)} decodes={len(served)} yields={STATS['yields']}", flush=True)
    os._exit(0)          # a deadlocked executor must not hang the test process

asyncio.run(main())
"""


def _d1(count, workers, max_yielded=None, decodes=0):
    """Run the overlap scenario in a subprocess (a deadlock cannot wedge pytest)."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', DJINN_KV_TRANSFER_CHUNK_BYTES='1',
               DJINN_SERIALIZE_GPU_EXECUTION='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('DJINN_KV_TRANSFER_MAX_YIELDED', None)
    if max_yielded is not None:
        env['DJINN_KV_TRANSFER_MAX_YIELDED'] = str(max_yielded)
    out = subprocess.run([sys.executable, '-c', _D1_SCRIPT, str(count), str(workers), str(decodes)],
                         capture_output=True, text=True, timeout=60, env=env,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    line = [l for l in out.stdout.splitlines() if l.startswith('done=')]
    assert line, out.stderr[-2000:]
    return dict(kv.split('=') for kv in line[0].split())


def test_d1_yielded_transfers_cannot_exhaust_a_small_executor():
    result = _d1(3, 2, max_yielded=1, decodes=2)
    assert (result['done'], result['decodes']) == ('3', '6'), result


def test_d1_a_burst_beyond_the_default_executor_completes():
    result = _d1(40, 0, decodes=8)               # default executor: min(32, cpus + 4)
    assert (result['done'], result['decodes']) == ('40', '24'), result
    assert int(result['yields']) >= 1, result


def test_r1_default_cap_is_safe_on_a_tiny_default_executor():
    """Re-review R1: the default cap (4) deadlocked when the default executor
    had fewer than 5 threads. Transfers now have their own executor."""
    result = _d1(20, 2, decodes=4)               # 2-thread default executor, cap 4
    assert (result['done'], result['decodes']) == ('20', '12'), result


@pytest.mark.asyncio
async def test_d2_cancellation_survives_a_failing_chunked_transfer(guard):
    async def owner():
        async with guard.serial.gpu_execution_guard(phase='kv_evict'):
            await guard.chunks.run_with_guard_yields(_copies(3, pause=0.05, fail=True))

    async def waiter():
        async with guard.serial.gpu_execution_guard(phase='decode'):
            await asyncio.sleep(0.01)
    task = asyncio.ensure_future(owner())
    await asyncio.sleep(0.01)
    other = asyncio.ensure_future(waiter())
    await asyncio.sleep(0.02)
    task.cancel()
    await asyncio.gather(task, other, return_exceptions=True)
    assert task.cancelled()                       # not replaced by the ValueError
    assert not guard.serial._lock.locked()


def test_c1_no_yields_when_a_copy_would_stage_on_the_device(monkeypatch):
    from djinn.server import transfer_chunks
    loop = asyncio.new_event_loop()
    try:
        hook = transfer_chunks.ChunkYield(loop, 1)
        hook.disable('staging_copy')
        hook.before_copy(1)
        hook.before_copy(1)                       # would block forever if it asked to yield
        hook.before_copy(1)
        assert hook.disabled == 'staging_copy'
    finally:
        loop.close()


@pytest.mark.parametrize('copy2d_on', [False, True])
def test_c1_pool_disables_yields_for_a_staging_restore(env, copy2d_on):
    """A strided destination with the copy_ fallback stages a device temporary:
    such a restore must never yield (the temporary is outside admission)."""
    from djinn.server import copy2d
    env.monkeypatch.setattr(copy2d, 'copy_2d', lambda dst, src: copy2d_on and (dst.copy_(src) is not None))
    env.monkeypatch.setattr(copy2d, 'stages', lambda t, host=None: not copy2d_on and not t.is_contiguous())
    hooks = []

    class Hook:
        disabled = None

        def disable(self, reason):
            self.disabled = reason

        def before_copy(self, nbytes, stream=None):
            hooks.append(self.disabled)
    from djinn.server.kv_append import allocate_prefix
    # Two heads: with B = H = 1 a prefix view counts as contiguous in PyTorch.
    kv = tuple((allocate_prefix((1, 2, 2, 2), torch.float32, 'cpu'),
                allocate_prefix((1, 2, 2, 2), torch.float32, 'cpu')) for _ in range(2))
    assert not kv[0][0].is_contiguous()
    for pair in kv:
        for t in pair:
            t.fill_(1.0)
    from djinn.server import host_swap_pool_v2 as pools
    env.monkeypatch.setattr(pools, '_allocate_cuda_prefix_kv_tensor',
                            lambda data, device: allocate_prefix(tuple(data.shape), data.dtype, 'cpu'))
    assert env.pool.allocate_and_swap('r', kv, 0) > 0
    env.pool.restore_and_copy('r', 0, [], chunk_hook=Hook())
    if copy2d_on:
        assert hooks and all(state is None for state in hooks)
    else:
        assert hooks and all(state is not None for state in hooks), hooks


@pytest.mark.asyncio
async def test_c2_guard_exit_never_releases_a_lock_it_does_not_own(guard):
    serial = guard.serial
    held = asyncio.Event()
    release = asyncio.Event()

    async def other():
        async with serial.gpu_execution_guard(phase='other'):
            held.set()
            await release.wait()
    async with serial.gpu_execution_guard(phase='kv_evict'):
        # Simulate a failed re-acquire: ownership lost while inside the guard.
        serial._owner_task = None
        serial._lock.release()
        task = asyncio.ensure_future(other())
        await held.wait()
    assert serial._lock.locked() and serial._owner_task is task   # still the other's
    release.set()
    await task
    assert not serial._lock.locked()


def test_c3_no_sync_or_round_trip_when_nobody_waits(monkeypatch):
    from djinn.server import transfer_chunks
    loop = asyncio.new_event_loop()
    try:
        # In-flight bound 0 = unbounded (the eb30654 rule this test was written for).
        hook = transfer_chunks.ChunkYield(loop, 1, has_waiters=lambda: False, inflight=0)
        syncs = []
        monkeypatch.setattr(transfer_chunks.ChunkYield, '_wait',
                            staticmethod(lambda event: syncs.append(event)))
        monkeypatch.setattr(transfer_chunks.ChunkYield, '_complete_chunk',   # the bound-0 sync path
                            staticmethod(lambda stream: syncs.append(stream)))
        for _ in range(5):
            hook.before_copy(1)                   # would block (loop not running) if it posted
        assert syncs == []
    finally:
        loop.close()


# -- Re-review regressions (chunked7b PLAN change log: R1, R2, R3, hardening) ----------

@pytest.mark.asyncio
async def test_r2_a_transfer_does_not_yield_to_another_transfer(guard):
    order = []

    async def transfer(name, steps):
        async with guard.serial.gpu_execution_guard(phase='kv_evict'):
            order.append(name + ':in')
            await guard.chunks.run_with_guard_yields(_copies(steps, pause=0.01))
            order.append(name + ':out')
    first = asyncio.ensure_future(transfer('a', 6))
    await asyncio.sleep(0.015)                    # a is mid-transfer
    second = asyncio.ensure_future(transfer('b', 2))
    await asyncio.gather(first, second)
    assert order == ['a:in', 'a:out', 'b:in', 'b:out'], order
    assert guard.chunks.STATS['yields'] == 0, guard.chunks.STATS


@pytest.mark.asyncio
async def test_r2_a_transfer_yields_to_queued_non_transfer_work(guard):
    order = []

    async def transfer():
        async with guard.serial.gpu_execution_guard(phase='kv_restore'):
            await guard.chunks.run_with_guard_yields(_copies(6, pause=0.01))
            order.append('transfer:out')

    async def decode():
        async with guard.serial.gpu_execution_guard(phase='decode'):
            order.append('decode')
    first = asyncio.ensure_future(transfer())
    await asyncio.sleep(0.015)
    await asyncio.gather(first, asyncio.ensure_future(decode()))
    assert order == ['decode', 'transfer:out'], order
    assert guard.chunks.STATS['yields'] == 1
    assert guard.serial._priority_waiting == 0


def test_r2_capped_or_unneeded_boundaries_cost_no_sync(monkeypatch):
    from djinn.server import transfer_chunks
    loop = asyncio.new_event_loop()
    try:
        syncs = []
        monkeypatch.setattr(transfer_chunks.ChunkYield, '_wait',
                            staticmethod(lambda event: syncs.append(event)))
        monkeypatch.setattr(transfer_chunks.ChunkYield, '_complete_chunk',
                            staticmethod(lambda stream: syncs.append(stream)))
        monkeypatch.setattr(transfer_chunks, '_yielded', 4)
        hook = transfer_chunks.ChunkYield(loop, 1, has_waiters=lambda: True, cap=4, inflight=0)
        for _ in range(5):
            hook.before_copy(1)                   # capped: must not sync or post to the loop
        assert syncs == []
    finally:
        loop.close()


def test_r3_stages_checks_the_host_side_too(monkeypatch):
    from djinn.server import copy2d
    from djinn.server.kv_append import allocate_prefix
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(copy2d, '_load_driver', lambda: object())
    monkeypatch.setenv('DJINN_KV_COPY2D', '1')
    device_side = allocate_prefix((1, 2, 2, 2), torch.float32, 'cpu')   # strided rows
    assert not device_side.is_contiguous()
    pageable = torch.empty((1, 2, 2, 2))
    assert copy2d.stages(device_side) is False                 # layout alone qualifies
    assert copy2d.stages(device_side, pageable) is True         # pageable host: copy_ would stage
    assert copy2d.stages(device_side, torch.empty((1, 2, 3, 2))) is True   # shape mismatch


@pytest.mark.asyncio
async def test_hardening_skipped_release_is_logged(guard, caplog):
    import logging
    serial = guard.serial
    with caplog.at_level(logging.ERROR, logger=serial.__name__):
        async with serial.gpu_execution_guard(phase='x'):
            serial._owner_task = None             # ownership lost inside the guard
    assert any('not released' in record.getMessage() for record in caplog.records)
    serial._lock.release()                        # the test's own cleanup


# -- Yield policy by kind of transfer (parkyield7b PLAN: only parks yield by default) --

async def _contended(g, kind, policy):
    """A chunked transfer of ``kind`` with one decode queued behind it."""
    if policy is None:
        g.monkeypatch.delenv('DJINN_KV_TRANSFER_YIELD', raising=False)
    else:
        g.monkeypatch.setenv('DJINN_KV_TRANSFER_YIELD', policy)
    order = []
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def copies(hook):
        loop.call_soon_threadsafe(started.set)
        for _ in range(6):
            if hook is not None:
                hook.before_copy(1)
            time.sleep(0.01)
        return hook is not None

    async def transfer():
        async with g.serial.gpu_execution_guard(phase='kv_evict' if kind == 'park' else 'kv_restore'):
            chunked, _ = await g.chunks.run_with_guard_yields(copies, kind=kind)
            order.append('transfer:out')
            return chunked

    async def decode():
        async with g.serial.gpu_execution_guard(phase='decode'):
            order.append('decode')
    first = asyncio.ensure_future(transfer())
    signal = asyncio.ensure_future(started.wait())
    await asyncio.wait({first, signal}, return_when=asyncio.FIRST_COMPLETED)
    signal.cancel()
    if first.done():
        first.result()                       # the transfer failed before copying: raise it
    await asyncio.gather(first, asyncio.ensure_future(decode()))
    return order, first.result(), dict(g.chunks.STATS)


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [None, 'park'])
async def test_policy_park_restore_keeps_the_guard(guard, policy):
    order, chunked, stats = await _contended(guard, 'restore', policy)
    assert order == ['transfer:out', 'decode'], order      # the decode waited for the whole restore
    assert chunked is False                                 # ran as with chunking off (no hook)
    assert stats['yields'] == 0 and stats['transfers'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [None, 'park', 'all'])
async def test_policy_park_yields_for_a_park(guard, policy):
    order, chunked, stats = await _contended(guard, 'park', policy)
    assert order == ['decode', 'transfer:out'], order
    assert chunked is True
    assert stats['yields_park'] == 1 and stats['yields_restore'] == 0
    assert stats['transfers_park'] == 1 and stats['reacquire_wait_ms_total_park'] > 0


@pytest.mark.asyncio
async def test_policy_all_yields_for_a_restore_and_counts_it(guard):
    order, chunked, stats = await _contended(guard, 'restore', 'all')
    assert order == ['decode', 'transfer:out'], order
    assert stats['yields_restore'] == 1 and stats['yields_park'] == 0
    assert stats['transfers_restore'] == 1 and stats['yields'] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['park', 'restore'])
async def test_policy_none_equals_chunking_off(guard, kind):
    order, chunked, stats = await _contended(guard, kind, 'none')
    assert order == ['transfer:out', 'decode'] and chunked is False
    assert stats['transfers'] == 0


@pytest.mark.asyncio
async def test_unknown_kind_or_policy_is_rejected(guard):
    async with guard.serial.gpu_execution_guard(phase='kv_evict'):
        with pytest.raises(ValueError):
            await guard.chunks.run_with_guard_yields(lambda hook: 1, kind='other')
    guard.monkeypatch.setenv('DJINN_KV_TRANSFER_YIELD', 'sometimes')
    assert guard.chunks.yield_policy() == 'park'            # unknown value: the safe default


@pytest.mark.asyncio
async def test_manager_passes_the_kind_default_policy_restore_does_not_yield(env):
    """Through the real manager and pool: with the default policy a park yields
    to a queued decode and a restore does not."""
    env.monkeypatch.setenv('DJINN_KV_TRANSFER_CHUNK_BYTES', str(2 * TENSOR_BYTES))
    env.monkeypatch.delenv('DJINN_KV_TRANSFER_YIELD', raising=False)
    sess = env.add()
    state, log = _install_waiter_log(env)
    _patch_log(env, log)
    parked = await _named(env.manager.park_kv_to_host('s'), 'transfer')
    await state.task
    copies = _events(log, 'copy')
    assert parked.outcome == 'moved' and _events(log, 'waiter_in')[0] < copies[-1]   # park yielded
    state, log = _install_waiter_log(env)
    _patch_log(env, log)
    restored = await _named(env.manager.restore_kv_from_host('s', expected_ticket=parked.ticket),
                            'transfer')
    await state.task
    copies = _events(log, 'copy')
    assert restored > 0 and not sess.is_swapped
    assert _events(log, 'waiter_in')[0] > copies[-1], log     # restore kept the guard
    assert env.stats['yields_restore'] == 0 and env.stats['yields_park'] >= 1


# -- Bounded copies in flight (bounded7b PLAN: C2) ----------------------------------------

class _Chunks:
    """Fake chunk events: record() hands out ids 0, 1, ...; waits are logged."""

    def __init__(self, monkeypatch, chunks):
        self.next, self.waited, self.asked = 0, [], 0
        monkeypatch.setattr(chunks.ChunkYield, '_record_chunk', staticmethod(self.record))
        monkeypatch.setattr(chunks.ChunkYield, '_wait', staticmethod(self.waited.append))

    def record(self, stream):
        self.next += 1
        return self.next - 1


def _hook(chunks, monkeypatch, fake, *, waiters, inflight, cap=4):
    loop = asyncio.new_event_loop()
    hook = chunks.ChunkYield(loop, 1, has_waiters=waiters, cap=cap, inflight=inflight)

    def ask():
        fake.asked += 1
        fake.waited.append('ask')
    monkeypatch.setattr(hook, '_ask_to_yield', ask)
    return loop, hook


@pytest.mark.parametrize('inflight', [None, 2])
def test_b1_no_waiter_boundary_waits_for_the_previous_chunk_only(monkeypatch, inflight):
    from djinn.server import transfer_chunks as chunks
    monkeypatch.delenv('DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS', raising=False)
    fake = _Chunks(monkeypatch, chunks)
    loop, hook = _hook(chunks, monkeypatch, fake, waiters=lambda: False, inflight=inflight)
    try:
        for _ in range(6):                        # 6 copies: boundaries before copies 2..6
            hook.before_copy(1)
        # Boundary k records chunk k-1 (ids 0..4); from the second boundary on it
        # waits for the chunk before: at most two chunks are unfinished.
        assert fake.waited == [0, 1, 2, 3], fake.waited
        assert fake.asked == 0
        assert chunks.STATS['inflight_waits'] >= 4
    finally:
        loop.close()


def test_b2_waiter_boundary_drains_the_current_chunk_before_asking(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    fake = _Chunks(monkeypatch, chunks)
    calls = iter([False, False, True])
    loop, hook = _hook(chunks, monkeypatch, fake, waiters=lambda: next(calls), inflight=2)
    try:
        for _ in range(4):                        # boundaries before copies 2, 3, 4
            hook.before_copy(1)
        # boundary 1: chunk 0, nobody waits; boundary 2: wait 0; boundary 3:
        # wait 1 (bound), then drain 2 (current) and ask.
        assert fake.waited == [0, 1, 2, 'ask'], fake.waited
        assert chunks.STATS['drain_waits'] >= 1
    finally:
        loop.close()


def test_b3_zero_is_unbounded_and_one_waits_for_every_chunk(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    fake = _Chunks(monkeypatch, chunks)
    loop, hook = _hook(chunks, monkeypatch, fake, waiters=lambda: False, inflight=0)
    try:
        for _ in range(5):
            hook.before_copy(1)
        assert fake.waited == []
    finally:
        loop.close()
    fake = _Chunks(monkeypatch, chunks)
    loop, hook = _hook(chunks, monkeypatch, fake, waiters=lambda: False, inflight=1)
    try:
        for _ in range(5):
            hook.before_copy(1)
        assert fake.waited == [0, 1, 2, 3]
    finally:
        loop.close()


def test_b4_disabled_transfer_does_not_wait_or_yield(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    fake = _Chunks(monkeypatch, chunks)
    loop, hook = _hook(chunks, monkeypatch, fake, waiters=lambda: True, inflight=2)
    try:
        hook.disable('staging_copy')
        for _ in range(5):
            hook.before_copy(1)
        assert fake.waited == [] and fake.asked == 0
    finally:
        loop.close()


def test_b5_environment_default_is_two(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    monkeypatch.delenv('DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS', raising=False)
    assert chunks.max_inflight_chunks() == 2
    monkeypatch.setenv('DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS', '0')
    assert chunks.max_inflight_chunks() == 0
    monkeypatch.setenv('DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS', 'x')
    assert chunks.max_inflight_chunks() == 2


@pytest.mark.asyncio
async def test_b6_real_pool_park_never_has_more_than_two_unfinished_chunks(env):
    """Through the real manager and pool: count chunk events recorded but not
    yet waited for, at every copy."""
    from djinn.server import transfer_chunks as chunks
    env.monkeypatch.setenv('DJINN_KV_TRANSFER_CHUNK_BYTES', str(TENSOR_BYTES))   # boundary per tensor
    env.monkeypatch.delenv('DJINN_KV_TRANSFER_YIELD', raising=False)
    env.monkeypatch.delenv('DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS', raising=False)
    fake = _Chunks(env.monkeypatch, chunks)
    worst = []
    real_before = chunks.ChunkYield.before_copy

    def before(self, nbytes, stream=None):
        real_before(self, nbytes, stream)
        unfinished = fake.next - len([w for w in fake.waited if w != 'ask'])
        worst.append(unfinished)
    env.monkeypatch.setattr(chunks.ChunkYield, 'before_copy', before)
    env.add()
    result = await env.manager.park_kv_to_host('s')
    assert result.outcome == 'moved'
    assert worst and max(worst) <= 2, worst


def test_b7_bound_zero_still_syncs_once_before_a_yield_and_never_otherwise(monkeypatch):
    """Review D1: with bound 0 the old _complete_chunk path must sync exactly at
    yielding boundaries (this is what c3/r2 now also watch)."""
    from djinn.server import transfer_chunks as chunks
    syncs, asks = [], []
    monkeypatch.setattr(chunks.ChunkYield, '_complete_chunk', staticmethod(lambda stream: syncs.append(1)))
    monkeypatch.setattr(chunks.ChunkYield, '_wait', staticmethod(lambda event: syncs.append('wait')))
    calls = iter([False, True, False])
    loop = asyncio.new_event_loop()
    try:
        hook = chunks.ChunkYield(loop, 1, has_waiters=lambda: next(calls), cap=4, inflight=0)
        monkeypatch.setattr(hook, '_ask_to_yield', lambda: asks.append(1))
        for _ in range(4):
            hook.before_copy(1)
        assert syncs == [1] and asks == [1]
    finally:
        loop.close()


# -- P2.0 F7: one typed configuration; executor replacement does not leak ----

def test_transfer_config_is_typed_validated_and_reparsed_only_on_change(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    monkeypatch.setenv(chunks.ENV, "4096")
    monkeypatch.setenv(chunks.YIELD_ENV, " ALL ")
    monkeypatch.setenv(chunks.INFLIGHT_ENV, "bogus")
    monkeypatch.setenv(chunks.MAX_YIELDED_ENV, "-3")
    cfg = chunks.config()
    assert cfg == chunks.TransferConfig(4096, "all", chunks.DEFAULT_INFLIGHT, 0)
    assert cfg.as_dict()["yield_policy"] == "all" and cfg.yields("restore")
    assert chunks.config() is cfg                      # unchanged setting: not re-parsed
    monkeypatch.setenv(chunks.YIELD_ENV, "nonsense")
    assert chunks.config().yield_policy == "park" and not chunks.yields("restore")
    monkeypatch.setenv(chunks.ENV, "0")
    assert not chunks.yields("park")
    with pytest.raises(ValueError):
        chunks.yields("other")


def test_replaced_transfer_executor_is_shut_down(monkeypatch):
    from djinn.server import transfer_chunks as chunks
    monkeypatch.setattr(chunks, "_executor", None)
    monkeypatch.setattr(chunks, "_executor_cap", None)
    monkeypatch.setenv(chunks.MAX_YIELDED_ENV, "2")
    first, cap = chunks._transfer_executor()
    assert cap == 2 and chunks._transfer_executor()[0] is first
    monkeypatch.setenv(chunks.MAX_YIELDED_ENV, "3")
    second, cap = chunks._transfer_executor()
    try:
        assert cap == 3 and second is not first and first._shutdown
    finally:
        first.shutdown(wait=False)
        second.shutdown(wait=False)
