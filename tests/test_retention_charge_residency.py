"""The tenant-quota charge of retained KV follows device residency (7 Dec 2026):
a park returns it, a restore takes it back before any copy, and a restore the
quota cannot hold is refused typed with the session still parked."""
import asyncio
from types import SimpleNamespace

import pytest

from djinn.server.kv_retention_charge import KVRetentionCharge, KVRetentionQuotaRefused
from djinn.server.tenant_resource_policy import TenantLimits, TenantResourcePolicy
from tests.test_owned_phase_ticket_e2e import phase, rig, store_mode  # noqa: F401 - fixtures


def _policy(quota):
    policy = TenantResourcePolicy()
    policy.configure_tenant("default", TenantLimits(max_vram_gb=quota, max_concurrent_requests=8))
    return policy


def _charge(policy, amount=1.0):
    released = []
    assert asyncio.run(policy.reserve_memory("default", amount))[0]
    return KVRetentionCharge(policy, "default", amount,
                             SimpleNamespace(release=lambda: released.append(1))), released


def used(policy):
    return policy._current_vram.get("default", 0.0)


def test_align_is_idempotent_and_close_releases_once():
    policy = _policy(2.0)
    charge, host = _charge(policy)
    asyncio.run(charge.align(False))
    asyncio.run(charge.align(False))
    assert used(policy) == 0.0 and charge.suspended
    asyncio.run(charge.align(True))
    asyncio.run(charge.align(True))
    assert used(policy) == 1.0 and not charge.suspended
    asyncio.run(charge.align(False))
    asyncio.run(charge.release())                 # suspended: no second VRAM release
    asyncio.run(charge.release())
    assert used(policy) == 0.0 and host == [1]
    asyncio.run(charge.align(True))               # released: nothing to take back
    assert used(policy) == 0.0


def test_park_returns_the_charge_and_restore_takes_it_back(rig):
    policy = _policy(1.5)
    rig.session.retained_charge, _ = _charge(policy)
    parked = phase(rig, "IO_WAIT")
    assert parked["kv_action"] == "evicted" and used(policy) == 0.0
    assert rig.session.retained_charge.suspended
    resumed = phase(rig, "COMPUTE", kv_ticket=parked["kv_placement"]["ticket"])
    assert resumed["kv_action"] == "restored" and used(policy) == 1.0
    assert not rig.session.retained_charge.suspended


def test_a_restore_over_quota_is_refused_typed_and_stays_parked(rig):
    policy = _policy(1.5)
    rig.session.retained_charge, _ = _charge(policy)
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    assert asyncio.run(policy.reserve_memory("default", 1.0))[0]   # another session took the room
    refused = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert refused["status"] == "error" and refused["code"] == "TENANT_QUOTA_EXCEEDED", refused
    assert refused["progress"]["kv_action"] == "restore_refused_quota"
    assert rig.session.is_swapped and rig.session.retained_charge.suspended and used(policy) == 1.0
    asyncio.run(policy.release_memory("default", 1.0))
    resumed = phase(rig, "COMPUTE", kv_ticket=ticket)                # same ticket still valid
    assert resumed["kv_action"] == "restored" and used(policy) == 1.0


def test_a_failed_restore_returns_the_charge(rig, monkeypatch):
    policy = _policy(1.5)
    rig.session.retained_charge, _ = _charge(policy)
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]

    async def broken(*a, **kw):
        raise RuntimeError("copy failed")
    monkeypatch.setattr(rig.kv, "_restore", broken)
    failed = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert failed["status"] == "error"
    assert rig.session.is_swapped and rig.session.retained_charge.suspended and used(policy) == 0.0


def test_a_park_committing_while_a_restore_waits_for_the_gate_leaves_the_charge_held():
    """7 Dec review: COMPUTE arrives while a background park holds the session gate. The
    restore must take the charge under the gate, after the park committed (and returned
    it), so the restored KV is charged. The old pre-gate check saw a resident session,
    skipped the charge, and the restore then published KV with its charge suspended."""
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    policy = _policy(1.5)
    charge, _ = _charge(policy)
    sess = SimpleNamespace(retained_charge=charge, is_swapped=False, kv_cache=object())

    async def restore(session_id, guard, ticket, trace, take_charge=None):
        # The gate is free: the park that held it has committed and returned the charge.
        sess.is_swapped, sess.kv_cache = True, None
        await charge.align(False)
        assert used(policy) == 0.0
        await take_charge(sess)                    # under the gate, after the checks
        sess.is_swapped, sess.kv_cache = False, object()
        return 1
    mgr = SimpleNamespace(_sessions={"s": sess}, _restore=restore)
    assert asyncio.run(KVSessionManager._restore_charged(mgr, "s", None, None, None)) == 1
    assert used(policy) == 1.0 and not charge.suspended


def test_a_restore_that_leaves_the_session_parked_returns_the_charge_taken_under_the_gate():
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    policy = _policy(1.5)
    charge, _ = _charge(policy)
    asyncio.run(charge.align(False))
    sess = SimpleNamespace(retained_charge=charge, is_swapped=True, kv_cache=None)

    async def restore(session_id, guard, ticket, trace, take_charge=None):
        await take_charge(sess)
        assert used(policy) == 1.0
        raise RuntimeError("copy failed")
    mgr = SimpleNamespace(_sessions={"s": sess}, _restore=restore)
    with pytest.raises(RuntimeError):
        asyncio.run(KVSessionManager._restore_charged(mgr, "s", None, None, None))
    assert used(policy) == 0.0 and charge.suspended
