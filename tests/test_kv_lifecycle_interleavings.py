"""Seeded interleaving search over one session's KV lifecycle (H, 7 Dec 2026).

Real SessionManager lease, real KVSessionManager, real HostSwapPool (CPU doubles for
CUDA; the rig of test_owned_phase_ticket_e2e). In each schedule, concurrent actors
drive the session:
- a client loop (IO_WAIT sync or background, then COMPUTE with its ticket);
- a server idle park (background) and a server pressure park;
- optionally an epoch fence, after which the client uses the new epoch, or a CLOSE
  (drain the owned phases, then close the KV), as the server's CLOSE path runs them,
  or a lease expiry (the lease stops being live mid-flight; the server then drains
  and closes, as its lease cleanup loop does).

Random yields are injected at the await points where the code hands control back:
the charge align, the pool-state read and the background park task. Every reply must
be ok or a typed refusal. After the schedule settles, these invariants must hold:
- I1: is_swapped iff the pool holds a committed managed mapping, and is_swapped iff
  kv_cache is None;
- I2: the quota charge is held iff the KV is resident (KVRetentionCharge.suspended
  == is_swapped);
- I3: no pool mapping is left staging, pending or pinned for restore;
- I4: no lease resource borrow is left;
- I5: the KV content is the original, bit for bit, wherever it lives.
"""
import asyncio
import random

import pytest
import torch

from tests.test_owned_phase_ticket_e2e import _kv, rig, settle, store_mode  # noqa: F401 - fixtures
from djinn.server.owned_phase import handle_owned_phase

TYPED = {"STALE_PARK_TICKET", "INVALID_KV_TICKET", "REQUEST_LIFETIME_SESSION_BUSY", "SESSION_BUSY",
         "LEASE_EPOCH_MISMATCH", "EPOCH_MISMATCH", "STALE_EPOCH", "TENANT_QUOTA_EXCEEDED",
         "PHASE_TRANSITION_PARTIAL", "RESOURCE_EXHAUSTED", "SESSION_EPOCH_MISMATCH"}
EXPIRED = {"SESSION_LEASE_INVALID", "REQUEST_ADMISSION_REFUSED", "KV_BACKGROUND_PARK_FAILED"}   # typed answers once the lease is dead


def _policy():
    from djinn.server.tenant_resource_policy import TenantLimits, TenantResourcePolicy
    policy = TenantResourcePolicy()
    policy.configure_tenant("default", TenantLimits(max_vram_gb=100.0, max_concurrent_requests=64))
    return policy


async def _schedule(rig, seed, monkeypatch, extra):
    from types import SimpleNamespace
    from djinn.server import kv_retention_charge as krc
    from djinn.server.multi_tenant import kv_session_manager as kvm
    rng = random.Random(seed)

    async def jitter():
        for _ in range(rng.randrange(4)):
            await asyncio.sleep(0)

    original_align = krc.KVRetentionCharge.align

    async def align(self, resident):
        await jitter()
        await original_align(self, resident)
        await jitter()
    monkeypatch.setattr(krc.KVRetentionCharge, "align", align)
    original_state = kvm._pool_mapping_state

    async def state(sid):
        await jitter()
        return await original_state(sid)
    monkeypatch.setattr(kvm, "_pool_mapping_state", state)

    policy = _policy()
    assert (await policy.reserve_memory("default", 1.0))[0]
    charge = krc.KVRetentionCharge(policy, "default", 1.0, SimpleNamespace(release=lambda: None))
    rig.session.retained_charge = charge
    epoch = {"now": 3}
    replies = []

    async def call(name, origin="client", **extra):
        await jitter()
        req = dict(session_id="s", epoch=epoch["now"], phase=name, **extra)
        try:
            reply = await handle_owned_phase(rig.server, req, origin=origin)
        except Exception as error:  # noqa: BLE001 - recorded, then asserted on
            reply = {"status": "raised", "error": repr(error)}
        replies.append((origin, name, reply))
        return reply

    async def client():
        ticket = None
        for _ in range(3):
            mode = rng.choice(["sync", "background"])
            parked = await call("IO_WAIT", kv_park=mode)
            if parked.get("status") == "ok":
                ticket = (parked.get("kv_placement") or {}).get("ticket") or ticket
            await jitter()
            await call("COMPUTE", **({"kv_ticket": ticket} if ticket else {}))

    async def idle():
        await jitter()
        await call("IO_WAIT", origin="idle", kv_park="background")

    async def pressure():
        await jitter()
        await call("IO_WAIT", origin="pressure")

    async def fencer():
        await jitter()
        await jitter()
        rig.manager.accept_epoch("s", 4)
        epoch["now"] = 4

    async def closer():
        from djinn.server.owned_phase import drain_owned_phases
        for _ in range(rng.randrange(12)):
            await asyncio.sleep(0)
        await drain_owned_phases(rig.server, rig.lease)
        await rig.kv.close_session("s")   # the rig's manager (close_existing_kv_session peeks the global one)

    async def expirer():
        from djinn.server.owned_phase import drain_owned_phases
        for _ in range(rng.randrange(12)):
            await asyncio.sleep(0)
        rig.lease.last_heartbeat_monotonic = float("-inf")   # timed out: no longer live
        await jitter()
        await drain_owned_phases(rig.server, rig.lease)
        await rig.kv.close_session("s")

    actors = [client(), idle(), pressure()] + {"none": [], "fence": [fencer], "close": [closer],
                                               "expire": [expirer]}[extra]
    actors = [a() if callable(a) else a for a in actors]
    rng.shuffle(actors)
    await asyncio.gather(*actors)
    await settle(rig)
    # Leave the session resident through the public path (a valid ticket if parked).
    sess = rig.session
    if extra not in ("close", "expire") and sess.is_swapped and sess.park_ticket is not None:
        await call("COMPUTE", kv_ticket=sess.park_ticket.as_dict())
    await settle(rig)
    return replies, charge, policy


@pytest.mark.parametrize("seed", range(300))
@pytest.mark.parametrize("extra", ["none", "fence", "close", "expire"])
def test_interleavings_keep_the_kv_lifecycle_invariants(rig, store_mode, monkeypatch, seed, extra):
    if store_mode != "empty_store":
        pytest.skip("background parks require the lean store interface")
    replies, charge, policy = asyncio.run(_schedule(rig, seed, monkeypatch, extra))
    import os
    if os.environ.get("KV_FUZZ_TRACE"):
        for origin, name, reply in replies:
            print("TRACE", origin, name, {k: reply.get(k) for k in ("status", "code", "message", "kv_action")})
    for origin, name, reply in replies:
        allowed = TYPED | (EXPIRED if extra == "expire" else set())
        assert reply.get("status") == "ok" or reply.get("code") in allowed, (origin, name, reply)
    sess, pool = rig.session, rig.pool
    if extra in ("close", "expire"):
        assert "s" not in rig.kv._sessions
        # Closed: nothing of the session may remain, and its charge is gone exactly once.
        assert "s" not in pool.swapped_sessions and "s" not in getattr(pool, "_clean", {})
        assert charge.released and policy._current_vram.get("default", 0.0) == 0.0
        assert not rig.lease.resource_borrows
        return
    mapping = pool.swapped_sessions.get("s")
    committed = mapping is not None and mapping.managed and not mapping.park_pending and not mapping.staging
    assert sess.is_swapped == committed, (sess.is_swapped, mapping)                           # I1
    assert sess.is_swapped == (sess.kv_cache is None)                                       # I1
    assert charge.suspended == sess.is_swapped, (charge.suspended, sess.is_swapped)         # I2
    assert policy._current_vram.get("default", 0.0) == (0.0 if sess.is_swapped else 1.0)   # I2
    for sid, m in pool.swapped_sessions.items():                                            # I3
        assert not m.staging and not m.park_pending and m.restore_token is None, (sid, m)
    assert not rig.lease.resource_borrows                                                   # I4
    if not sess.is_swapped:                                                                 # I5
        kv = sess.kv_cache
        pairs = kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv
        assert all(torch.equal(a, b) for x, y in zip(pairs, _kv()) for a, b in zip(x, y))
