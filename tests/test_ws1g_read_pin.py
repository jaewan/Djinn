"""WS-1g: read-pin excludes an in-flight model from eviction (H2).

The CPU-level exclusion logic is verified here without a GPU. The GPU
tail-barrier (H3) and full multi-session cross-stream verification require
the compute-sanitizer integration harness (tracked separately)."""
import inspect
import pytest

from djinn.policies.model_lru import ModelLRUPolicy
from djinn.interfaces.model_eviction_policy import ModelEvictionCandidate


def test_active_model_excluded_from_eviction():
    """A model pinned by an in-flight reader (is_active=True) must never be
    chosen as an eviction victim, even if it is the least-recently-used."""
    policy = ModelLRUPolicy()
    candidates = [
        # LRU but pinned by a reader -> must be excluded.
        ModelEvictionCandidate(model_id="pinned", last_access=1.0,
                               size_bytes=10 << 20, is_active=True),
        # More recently used but evictable.
        ModelEvictionCandidate(model_id="idle", last_access=100.0,
                               size_bytes=10 << 20, is_active=False),
    ]
    victim = policy.select_victim(candidates, bytes_needed=1 << 20)
    assert victim == "idle", f"expected 'idle', got {victim!r} (pinned model must be excluded)"


def test_all_active_returns_no_victim():
    policy = ModelLRUPolicy()
    candidates = [
        ModelEvictionCandidate(model_id="a", last_access=1.0, size_bytes=1 << 20, is_active=True),
        ModelEvictionCandidate(model_id="b", last_access=2.0, size_bytes=1 << 20, is_active=True),
    ]
    assert policy.select_victim(candidates, bytes_needed=1 << 20) is None


def test_read_pin_is_wired_at_forward_site():
    """H2 regression guard: the ring-buffer execute path must hold read_pin
    around the forward, not run ensure_model_resident + model(**inputs)
    as separate unpinned steps."""
    from djinn.server import ring_buffer_model_cache as rbmc
    # Find the execute method source.
    src = inspect.getsource(rbmc)
    assert "read_pin(fingerprint)" in src, (
        "read_pin must wrap the ring-buffer forward (H2)"
    )
    # The pinned block must contain the forward.
    assert "async with self.switch_coordinator.read_pin" in src


def test_read_pin_records_reader_event_for_writer_wait():
    """H3 guard: read_pin must record a CUDA event when the last reader drains
    (event-based handoff), and the writer path must wait on it before reusing
    the freed region -- replacing the old blocking tail stream sync. The
    compute-sanitizer reproduction lives in tests/test_ws1g_evict_reuse_event.py."""
    from djinn.server import model_switch_coordinator as msc
    src = inspect.getsource(msc)
    # Event recorded when the reader count drains to zero.
    assert "last_reader_event" in src
    # Writer path waits on it before reusing the region.
    assert "wait_event(" in src
    # The old CPU-blocking tail barrier must be gone from the forward site.
    from djinn.server import ring_buffer_model_cache as rbmc
    assert "current_stream().synchronize()" not in inspect.getsource(rbmc)
