"""Lookups/refusals are not proof that a session has ever held authoritative KV."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from djinn.server.multi_tenant.kv_session_manager import KVSession, KVSessionManager
from djinn.server.server import _bind_session_kv


def _presents_without_copy(bound_cache, legacy):
    """A legacy session tuple is presented as-is, or wrapped (no copy) in a
    request-private DynamicCache carrying the append update."""
    if bound_cache is legacy:
        return True
    from transformers.cache_utils import DynamicCache
    return (type(bound_cache) is DynamicCache and len(bound_cache.key_cache) == len(legacy)
            and all(bound_cache.key_cache[i] is pair[0] and bound_cache.value_cache[i] is pair[1]
                    for i, pair in enumerate(legacy)))



def bind(state, restore=False):
    return _bind_session_kv({'input_ids': 'same prompt'}, state, restore_attempted=restore)


def test_repeated_lookups_without_forward_remain_fresh():
    async def run():
        manager = KVSessionManager()
        state = None
        for _ in range(4):
            state = await manager.get_or_create('refused-before-forward', 0)
            inputs, error = bind(state)
            assert error is None
            assert 'past_key_values' not in inputs
        assert state.step_count == 4  # Do not hide the old lookup history.
        assert state.had_authoritative_kv is False
    asyncio.run(run())


def test_initial_cache_history_survives_loss_even_at_low_step_count():
    cache = ((torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2)),)
    state = KVSession('initial', 0, kv_cache=cache)
    assert state.had_authoritative_kv is True
    assert _presents_without_copy(bind(state)[0]['past_key_values'], cache)
    state.kv_cache = None
    state.step_count = 0
    assert bind(state)[1]['code'] == 'SESSION_STATE_LOST'


def test_real_update_sets_monotone_history(monkeypatch):
    async def run():
        manager = KVSessionManager()
        monkeypatch.setattr(manager, '_move_structure_to_device', lambda value, device: value)
        state = await manager.get_or_create('updated', 0)
        await manager.update_kv('updated', ((torch.ones(2), torch.zeros(2)),))
        assert state.had_authoritative_kv is True
        await manager.update_kv('updated', None)
        assert state.had_authoritative_kv is True
        assert bind(state)[1]['code'] == 'SESSION_STATE_LOST'
    asyncio.run(run())


def test_restore_attempt_and_parked_state_still_fail_closed():
    state = KVSession('absent', 0)
    assert bind(state, restore=True)[1]['code'] == 'SESSION_STATE_LOST'
    state.is_swapped = True
    assert bind(state)[1]['code'] == 'SESSION_STATE_LOST'


def test_legacy_unknown_history_retains_conservative_rule():
    state = SimpleNamespace(session_id='legacy', kv_cache=None, is_swapped=False, step_count=2)
    assert bind(state)[1]['code'] == 'SESSION_STATE_LOST'


def test_new_incarnation_does_not_inherit_history():
    prior = KVSession('same-id', 0, kv_cache=object())
    fresh = KVSession('same-id', 0)
    assert prior.had_authoritative_kv is True
    assert fresh.had_authoritative_kv is False
    assert bind(fresh)[1] is None


def test_actual_restore_sets_history_after_completion_and_reconstruction(monkeypatch):
    """Run the real manager/guard/reconstruction; only the DMA pool is a CPU fake."""
    from djinn.server import gpu_reservation, gpu_serialization, host_swap_pool_v2

    async def run():
        manager = KVSessionManager()
        state = await manager.get_or_create('restored-host-owner', 0)
        state.is_swapped = True
        assert state.had_authoritative_kv is False
        cache = ((torch.ones(1, 4, 3, 8, dtype=torch.float16),
                  torch.zeros(1, 4, 3, 8, dtype=torch.float16)),)
        size = sum(t.numel() * t.element_size() for t in cache[0])
        lock = asyncio.Lock()
        calls = []

        class Event:
            def synchronize(self):
                assert lock.locked()
                assert state.had_authoritative_kv is False
                assert state.kv_cache is None
                calls.append('copy_complete')

        class Pool:
            def begin_managed_restore(self, sid):
                assert sid == state.session_id
                return object()

            def get_swapped_size_bytes(self, sid):
                assert sid == state.session_id
                return size

            def restore_and_copy(self, sid, gpu_id, events, *, retain_mapping=False, restore_token=None, chunk_hook=None):
                assert (sid, gpu_id) == (state.session_id, 0)
                assert retain_mapping and restore_token is not None
                assert lock.locked()
                assert state.had_authoritative_kv is False
                calls.append('copy')
                events.append(Event())
                return cache

            def validate_managed_restore(self, sid, token, restored):
                assert sid and token is not None and restored is not None

            def finish_managed_restore(self, sid, token, publish):
                publish()
                owner = self
                class Mapping:
                    @property
                    def cpu_data(self):
                        return True
                    @cpu_data.setter
                    def cpu_data(self, _value):
                        owner.release_session(sid)
                return Mapping()

            def abort_managed_restore(self, sid, token):
                raise AssertionError('successful restore must not abort')

            def release_session(self, sid):
                assert sid == state.session_id
                assert lock.locked()
                assert state.had_authoritative_kv and not state.is_swapped
                assert state.kv_cache is not None
                assert calls == ['copy', 'copy_complete']
                calls.append('host_retired')
                return size

        monkeypatch.setattr(host_swap_pool_v2, 'get_swap_pool', lambda: Pool())
        monkeypatch.setattr(gpu_serialization, '_lock', lock)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        controller = gpu_reservation.GpuReservationController()
        monkeypatch.setattr(gpu_reservation, 'get_gpu_reservation_controller', lambda: controller)

        assert await manager.restore_kv_from_host(state.session_id) == size
        assert calls == ['copy', 'copy_complete', 'host_retired']
        assert not lock.locked()
        assert state.had_authoritative_kv is True
        assert state.is_swapped is False
        assert state.kv_cache.get_seq_length() == 3
        assert manager.stats['kv_bytes_pinned'] == size
        bound, error = bind(state, restore=True)
        assert error is None
        private = bound['past_key_values']
        assert private is not state.kv_cache
        assert private.get_seq_length() == state.kv_cache.get_seq_length()
        assert all(left is right for left, right in zip(
            private.key_cache, state.kv_cache.key_cache))
        assert all(left is right for left, right in zip(
            private.value_cache, state.kv_cache.value_cache))
        restored = host_swap_pool_v2._dynamic_cache_to_legacy(state.kv_cache)
        assert all(torch.equal(left, right) for left, right in zip(cache[0], restored[0]))
        state.kv_cache = None
        assert bind(state)[1]['code'] == 'SESSION_STATE_LOST'
        assert not torch.cuda.is_initialized()

    asyncio.run(run())


@pytest.mark.parametrize('had_kv', [False, True])
def test_actual_failed_restore_does_not_invent_or_erase_history(monkeypatch, had_kv):
    from djinn.server import gpu_reservation, gpu_serialization, host_swap_pool_v2

    async def run():
        manager = KVSessionManager()
        state = KVSession('failed-restore', 0, is_swapped=True, had_authoritative_kv=had_kv)
        manager._sessions[state.session_id] = state
        pool = SimpleNamespace(get_swapped_size_bytes=lambda sid: 384,
                               restore_and_copy=lambda sid, gpu_id, events, **kwargs: None,
                               begin_managed_restore=lambda sid: object(),
                               abort_managed_restore=lambda sid, token: None)
        monkeypatch.setattr(host_swap_pool_v2, 'get_swap_pool', lambda: pool)
        lock = asyncio.Lock()
        monkeypatch.setattr(gpu_serialization, '_lock', lock)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        # The CPU fake models a known CUDA placement with a successful fallback fence.
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: None)
        controller = gpu_reservation.GpuReservationController()
        monkeypatch.setattr(gpu_reservation, 'get_gpu_reservation_controller', lambda: controller)

        with pytest.raises(RuntimeError, match='KV restore failed'):
            await manager.restore_kv_from_host(state.session_id)
        assert state.had_authoritative_kv is had_kv
        assert state.kv_cache is None and state.is_swapped
        assert manager.stats['kv_bytes_pinned'] == 0
        assert not lock.locked()
        assert bind(state, restore=True)[1]['code'] == 'SESSION_STATE_LOST'
        assert not torch.cuda.is_initialized()

    asyncio.run(run())


def test_a_parked_session_is_not_reaped_as_idle():
    """Declared dormancy is not abandonment.

    Eviction to host does not refresh last_access, so a session that declared
    IO_WAIT kept counting toward the idle timeout. With a 60 s timeout and a
    60 s think time roughly half of all dormant sessions were destroyed
    mid-dormancy and returned to no_kv_state -- the state this feature exists
    to preserve, deleted by its own housekeeping.
    """
    import asyncio, time
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, KVSession

    manager = KVSessionManager(idle_timeout_seconds=1.0)
    stale = time.time() - 3600

    parked = KVSession("parked", 0, is_swapped=True)
    parked.last_access = stale
    abandoned = KVSession("abandoned", 0, is_swapped=False)
    abandoned.last_access = stale
    manager._sessions["parked"] = parked
    manager._sessions["abandoned"] = abandoned

    asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        manager._cleanup_idle_sessions())

    assert "parked" in manager._sessions, "a dormant session was reaped mid-dormancy"
    assert "abandoned" not in manager._sessions, "an abandoned session must still be reclaimed"
