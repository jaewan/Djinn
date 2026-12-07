"""Shared host image of a public opening (DJINN_KV_SHARED_HOST_IMAGE=1): the first park
of an opening copies it once; every later park of exactly that opening references the
same immutable image, charged once; the image lives until its last reference goes."""
from types import SimpleNamespace

import pytest
import torch

from tests.test_owned_phase_ticket_e2e import _kv, rig, store_mode  # noqa: F401 - fixtures


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.setenv('DJINN_KV_SHARED_HOST_IMAGE', '1')
    monkeypatch.setenv('DJINN_KV_RETAIN_CLEAN_HOST', '0')


def test_parks_of_one_opening_share_one_image_charged_once(rig, shared):
    pool, cache = rig.pool, _kv(3.0)
    opening = SimpleNamespace(cache=cache)
    assert pool.allocate_and_swap('a', cache, 0, opening=opening) == 32
    assert pool.allocate_and_swap('b', cache, 0, opening=opening) == 32
    a, b = pool.swapped_sessions['a'], pool.swapped_sessions['b']
    assert pool.stats['swaps_performed'] == 1 and pool.stats['shared_parks'] == 1
    assert a.shared is b.shared and b.cpu_data is a.cpu_data
    assert pool._reserved_mb() * 1024**2 == pytest.approx(32)
    # The first owner leaves; the image (and its bytes) stays for the second.
    pool.release_session('a')
    assert pool._reserved_mb() * 1024**2 == pytest.approx(32)
    assert all(torch.equal(t, torch.full((1, 1, 2, 2), 3.0)) for pair in b.cpu_data for t in pair)
    pool.release_session('b')
    assert pool._reserved_mb() == 0 and opening.host_image() is None


def test_only_the_identical_opening_object_shares(rig, shared, monkeypatch):
    pool, cache = rig.pool, _kv(1.0)
    opening = SimpleNamespace(cache=cache)
    pool.allocate_and_swap('a', cache, 0, opening=opening)
    # Equal bytes, different object (e.g. a recomputed opening): copied, never shared.
    other = _kv(1.0)
    pool.allocate_and_swap('b', other, 0, opening=SimpleNamespace(cache=other))
    # A session whose KV is not the opening's cache (it appended privately): copied.
    pool.allocate_and_swap('c', _kv(1.0), 0, opening=opening)
    assert pool.stats['swaps_performed'] == 3 and pool.stats.get('shared_parks', 0) == 0
    monkeypatch.setenv('DJINN_KV_SHARED_HOST_IMAGE', '0')
    pool.allocate_and_swap('d', cache, 0, opening=opening)
    assert pool.stats['swaps_performed'] == 4 and pool.stats.get('shared_parks', 0) == 0
