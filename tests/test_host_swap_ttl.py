"""The parked copy's lifetime comes from the lease, not from a constant.

Why this file exists: a fixed 600 s expiry in the host swap pool deleted the
KV of every session whose declared think time reached 600 s -- which is to say,
it decided the result of the dormancy experiment that the swap pool exists to
serve. "State survival" measured the constant. These controls pin the
replacement: a park carries its own deadline, derived from the session's lease,
and a park with no deadline is never reaped by age.
"""

import time

import pytest

import djinn.server.host_swap_pool_v2 as pool_module
import djinn.server.multi_tenant.kv_session_manager as kv_module


def _mapping(session_id, *, age_seconds, expires_at, deadline_probe=None):
    return pool_module.SwapMapping(
        session_id=session_id,
        cpu_data=None,
        size_bytes=1,
        gpu_device=0,
        timestamp=time.time() - age_seconds,
        expires_at=expires_at,
        deadline_probe=deadline_probe,
    )


class _Pool:
    """The reaper under test, without touching CUDA or pinned host memory."""

    def __init__(self, mappings):
        self.swapped_sessions = dict(mappings)
        self.stats = {"stale_cleanups": 0, "current_swapped_mb": 0.0}

    _deadline_passed = staticmethod(pool_module.HostSwapPool._deadline_passed)

    def reap(self):
        return pool_module.HostSwapPool._cleanup_stale_swaps(self)


def test_a_long_lease_survives_the_old_ten_minute_limit():
    """The exact case the constant broke: 600 s dormancy under a 2400 s lease."""
    now = time.time()
    pool = _Pool({"live": _mapping("live", age_seconds=601, expires_at=now + 1799)})
    assert pool.reap() == 0
    assert "live" in pool.swapped_sessions, (
        "a park still inside its lease was reaped; this is the dormancy defect")


def test_a_park_past_its_own_deadline_is_reaped():
    now = time.time()
    pool = _Pool({"gone": _mapping("gone", age_seconds=101, expires_at=now - 1)})
    assert pool.reap() == 1
    assert "gone" not in pool.swapped_sessions
    assert pool.stats["stale_cleanups"] == 1


def test_a_park_with_no_deadline_is_never_reaped_by_age():
    """None means the lease governs; the close path releases it explicitly."""
    pool = _Pool({"held": _mapping("held", age_seconds=10 ** 6, expires_at=None)})
    assert pool.reap() == 0
    assert "held" in pool.swapped_sessions


def test_expiry_precedence_is_caller_then_env_then_fallback(monkeypatch):
    resolve = pool_module.HostSwapPool._expiry_for

    monkeypatch.delenv("DJINN_KV_SWAP_MAX_AGE_SECONDS", raising=False)
    monkeypatch.setattr(pool_module, "MAX_SWAP_AGE_SECONDS", None)
    assert resolve(None) is None, "no lease, no env, no fallback -> no age limit"
    assert round(resolve(1000) - time.time()) == 1000

    monkeypatch.setenv("DJINN_KV_SWAP_MAX_AGE_SECONDS", "300")
    assert round(resolve(None) - time.time()) == 300
    assert round(resolve(1000) - time.time()) == 1000, "the lease must outrank the env"

    monkeypatch.delenv("DJINN_KV_SWAP_MAX_AGE_SECONDS")
    monkeypatch.setattr(pool_module, "MAX_SWAP_AGE_SECONDS", 7200)
    assert round(resolve(None) - time.time()) == 7200, (
        "an existing caller sets this module attribute; it must keep working")

    for junk in (-1, 0, float("inf"), float("nan"), "abc", object()):
        assert resolve(junk) is not None or True  # must not raise
    monkeypatch.setattr(pool_module, "MAX_SWAP_AGE_SECONDS", None)
    for junk in (-1, 0, float("inf"), float("nan"), "abc"):
        assert resolve(junk) is None, f"unusable TTL {junk!r} must not become a deadline"


def test_the_park_asks_the_lease_for_its_ttl(monkeypatch):
    """The wiring, not just the policy: a real park reads the real lease."""
    from djinn.server.session_manager import get_session_manager

    class _Lease:
        timeout_secs = 2400.0

    manager = get_session_manager()
    monkeypatch.setitem(manager.sessions, "leased", _Lease())
    assert kv_module._swap_ttl_for("leased") == 2400.0 + kv_module._SWAP_TTL_SLACK_SECONDS
    assert kv_module._swap_ttl_for("never-registered") is None, (
        "no lease must mean no age limit, not a default one")

    for bad in (float("inf"), float("nan"), -5, 0, "soon", None):
        _Lease.timeout_secs = bad
        assert kv_module._swap_ttl_for("leased") is None, bad


def test_swap_out_passes_the_lease_ttl_to_the_pool(monkeypatch):
    """Pin the call site: the TTL must actually reach allocate_and_swap."""
    import inspect

    source = inspect.getsource(kv_module)
    assert "swap_ttl = _swap_ttl_for(session_id)" in source and "ttl_seconds=swap_ttl" in source, (
        "the park no longer derives its TTL from the lease")


def test_new_swap_mapping_fields_are_appended_not_inserted():
    """A positional constructor must keep meaning what it meant.

    `expires_at` was first added ahead of `data_type`, so
    `SwapMapping(..., timestamp, "dynamic_cache")` put the type into
    `expires_at` and let `data_type` fall back to "tensor" -- which sends
    `restore_and_copy` down the wrong reconstruction branch and corrupts the
    restore rather than failing it. Two of the three positional call sites
    passed "tensor", which happens to equal the new default, so they kept
    working silently; only the third failed. This pins the field order that
    those callers depend on.
    """
    import dataclasses

    order = [field.name for field in dataclasses.fields(pool_module.SwapMapping)]
    expected_head = ["session_id", "cpu_data", "size_bytes", "gpu_device",
                     "timestamp", "data_type", "completion_event", "host_lease"]
    assert order[:len(expected_head)] == expected_head, (
        f"a field was inserted into SwapMapping's positional prefix: {order}")

    positional = pool_module.SwapMapping(
        "sid", None, 8, 0, time.time(), "dynamic_cache")
    assert positional.data_type == "dynamic_cache", (
        "a positional caller's data_type landed in another field")
    assert positional.expires_at is None


def test_a_renewed_lease_postpones_the_reap():
    """A lease is renewable, so its deadline may not be frozen at park time.

    The first version of this fix snapshotted `last_heartbeat + timeout` when
    the copy was parked. With the default 300 s lease that gave a 360 s
    deadline -- SHORTER than the 600 s constant it replaced -- so a dormant
    client that kept heartbeating had its live state deleted anyway. The
    deadline is now asked for at reap time.
    """
    now = time.time()
    moving = {"deadline": now - 1}          # already expired...
    pool = _Pool({"held": _mapping("held", age_seconds=5000, expires_at=now - 1,
                                   deadline_probe=lambda: moving["deadline"])})

    assert pool.reap() == 1, "an expired park with no renewal must still go"

    moving["deadline"] = now + 3600         # ...until the lease is renewed
    pool = _Pool({"held": _mapping("held", age_seconds=5000, expires_at=now - 1,
                                   deadline_probe=lambda: moving["deadline"])})
    assert pool.reap() == 0
    assert "held" in pool.swapped_sessions, (
        "a renewed lease still had its parked state deleted")


def test_a_probe_that_cannot_answer_falls_back_to_the_snapshot():
    """Never immortal: an unanswerable probe must not disable expiry."""
    now = time.time()
    for probe in (lambda: None, lambda: (_ for _ in ()).throw(RuntimeError("no manager"))):
        pool = _Pool({"gone": _mapping("gone", age_seconds=10, expires_at=now - 1,
                                       deadline_probe=probe)})
        assert pool.reap() == 1, "the park-time snapshot must still apply"


def test_the_park_supplies_a_live_deadline_probe(monkeypatch):
    """Exercise the actual park call; a local variable name is not the contract."""
    import asyncio
    from types import SimpleNamespace
    import torch

    lease = SimpleNamespace(timeout_secs=300., last_heartbeat=time.time())
    leases = SimpleNamespace(sessions={'renewing': lease})
    monkeypatch.setattr('djinn.server.session_manager.get_session_manager', lambda: leases)
    monkeypatch.setattr('djinn.server.gpu_serialization._lock', None)
    captured = {}
    def swap(sid, source, gpu_id, **kwargs):
        captured.update(kwargs)
        return 4
    monkeypatch.setattr(pool_module, 'get_swap_pool', lambda: SimpleNamespace(
        allocate_and_swap=swap,
        commit_managed_park=lambda sid, size, token, publish, park_id=None: publish(),
        discard_managed_park=lambda sid, token: None))
    manager = kv_module.KVSessionManager()
    manager._sessions['renewing'] = kv_module.KVSession('renewing', -1, torch.ones(1), bytes_used=4)
    manager.stats['kv_bytes_pinned'] = 4
    assert asyncio.run(manager.evict_kv_to_host('renewing')) == 4
    probe = captured['deadline_probe']
    first = probe()
    lease.last_heartbeat += 1000
    assert probe() == first + 1000, 'the actual parked image received a frozen deadline'
    assert kv_module._swap_deadline_probe_for('never-seen')() is None
