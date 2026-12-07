"""Clean host image (DJINN_KV_RETAIN_CLEAN_HOST=1): after a managed restore the
host image is kept, tagged with the state it equals; a park of the unchanged
state re-publishes it without a copy. Any change of the state's identity makes
the next park copy again."""
import time

import pytest
import torch

from tests.test_owned_phase_ticket_e2e import _kv, phase, rig, store_mode  # noqa: F401 - fixtures


@pytest.fixture
def retain(monkeypatch):
    monkeypatch.setenv('DJINN_KV_RETAIN_CLEAN_HOST', '1')


def _cycle(rig):
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    resumed = phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert resumed['status'] == 'ok' and resumed['kv_action'] == 'restored', resumed


def test_unchanged_state_parks_without_a_copy(rig, retain):
    _cycle(rig)
    assert set(rig.pool._clean) == {'s'}
    image = rig.pool._clean['s'][0].cpu_data
    assert rig.pool.stats['swaps_performed'] == 1
    parked = phase(rig, 'IO_WAIT')
    assert parked['status'] == 'ok' and parked['kv_action'] == 'evicted'
    assert rig.pool.stats['clean_parks'] == 1 and rig.pool.stats['swaps_performed'] == 1
    assert rig.pool.swapped_sessions['s'].cpu_data is image and not rig.pool._clean
    assert rig.session.is_swapped and rig.session.kv_cache is None
    resumed = phase(rig, 'COMPUTE', kv_ticket=parked['kv_placement']['ticket'])
    assert resumed['kv_action'] == 'restored'
    assert all(torch.equal(t, torch.ones(1, 1, 2, 2)) for pair in rig.session.kv_cache for t in pair)
    # Third round: still a drop, and the pool's accounting holds the one image.
    _cycle(rig)
    assert rig.pool.stats['clean_parks'] == 2 and rig.pool.stats['swaps_performed'] == 1
    assert rig.pool._reserved_mb() * 1024**2 == pytest.approx(32)


def test_a_changed_state_is_copied_again(rig, retain):
    _cycle(rig)
    # A committed step replaced the content (the version is the authority);
    # the device bytes differ from the retained image.
    rig.session.content_version += 1
    for pair in rig.session.kv_cache:
        for t in pair:
            t.fill_(7.0)
    ticket = phase(rig, 'IO_WAIT')['kv_placement']['ticket']
    assert rig.pool.stats['clean_mismatches'] == 1 and rig.pool.stats['clean_parks'] == 0
    assert rig.pool.stats['swaps_performed'] == 2
    phase(rig, 'COMPUTE', kv_ticket=ticket)
    assert all(torch.equal(t, torch.full((1, 1, 2, 2), 7.0))
               for pair in rig.session.kv_cache for t in pair)


def test_on_by_default_and_off_when_disabled(rig, monkeypatch):
    monkeypatch.delenv('DJINN_KV_RETAIN_CLEAN_HOST', raising=False)
    _cycle(rig)
    assert set(rig.pool._clean) == {'s'}
    rig.pool.clear()
    monkeypatch.setenv('DJINN_KV_RETAIN_CLEAN_HOST', '0')
    rig.pool.stats.update(swaps_performed=0, clean_parks=0)
    _cycle(rig)
    _cycle(rig)
    assert not rig.pool._clean and rig.pool.stats['swaps_performed'] == 2
    assert rig.pool.stats['clean_parks'] == 0


def test_release_and_clear_drop_the_image(rig, retain):
    _cycle(rig)
    assert rig.pool.release_session('s') == 0 and not rig.pool._clean
    assert rig.pool._reserved_mb() == 0
    _cycle(rig)
    rig.pool.clear()
    assert not rig.pool._clean


def test_retained_images_are_evicted_before_a_park_is_refused(rig, retain):
    from djinn.server import host_swap_pool_v2 as pools
    _cycle(rig)
    assert rig.pool._clean
    # Pretend another session's retained image fills the pool: the park of 's'
    # (a different state) must evict it rather than refuse.
    rig.session.content_version += 1
    filler = pools.SwapMapping('x', _kv(), int(rig.pool.pool_size_gb * 1024**3) - 16, 0, time.time(),
                               'tuple', managed=True)
    rig.pool._clean['x'] = (filler, ('x',))
    rig.pool._clean.move_to_end('x', last=False)
    parked = phase(rig, 'IO_WAIT')
    assert parked['status'] == 'ok' and parked['kv_action'] == 'evicted'
    assert 'x' not in rig.pool._clean and rig.pool.stats['clean_evictions'] == 1
    assert filler.cpu_data is None


def test_orphan_reconciliation_drops_the_image(rig, retain):
    _cycle(rig)
    assert rig.pool.release_idle_session('s') == 0 and not rig.pool._clean
