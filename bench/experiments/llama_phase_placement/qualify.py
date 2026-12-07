"""Exercise exact KV placement and its next-turn reservation on actual Llama 3."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from workload.models import PINNED_LLAMA3, resolve_snapshot

from djinn.server import kv_placement_policy, public_prefix
from djinn.server.gpu_reservation import (
    GpuReservationRejected,
    get_gpu_reservation_controller,
)
from djinn.server.gpu_serialization import gpu_execution_guard
from djinn.server.host_swap_pool_v2 import get_swap_pool
from djinn.server.multi_tenant.kv_session_manager import (
    KVSessionManager,
    StaleKVParkTicket,
    kv_seq_length,
)
from djinn.server.session_manager import get_session_manager
from djinn.server.state_publication import CompletedState, StateCompletion


GIB = 1 << 30
MIB = 1 << 20
TOKENS = 512
SNAPSHOT = resolve_snapshot(os.environ.get("DJINN_LLAMA_SNAPSHOT", PINNED_LLAMA3))


def logits_digest(logits):
    return hashlib.sha256(logits.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def snapshot():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                driver_free=torch.cuda.mem_get_info()[0])


@torch.no_grad()
def step(model, tokens, previous=None, *, device="cuda"):
    # Give the app a private mutable cache wrapper. Appending can replace its
    # arrays without mutating another owner’s existing prefix tensors.
    cache = DynamicCache() if previous is None else DynamicCache.from_legacy_cache(previous.to_legacy_cache())
    return model(input_ids=tokens.to(device), past_key_values=cache, use_cache=True,
                 return_dict=True)


async def run_case(case, model, tokens, next_token, oracle, pool, manager, leases, controller):
    sid, peer = f"{case}-alice", f"{case}-bob"
    prefix = step(model, tokens)
    # Preserve neither the oracle wrapper nor raw GPU cache references beyond
    # registration. Only resident sessions, and later a borrow, own the cache.
    item = {"past_key_values": prefix.past_key_values, "logits": prefix.logits[:, -1].cpu()}
    event = torch.cuda.Event()
    event.record()
    event.synchronize()
    completion = StateCompletion.from_event(event, "cuda:0")
    opening = public_prefix.ResidentOpening(case, item, completion, TOKENS)
    del item, prefix
    kv_bytes = opening.size
    # The dense append creates a replacement while the old cache can still
    # have owners. Price the entire replacement, not just the logical token.
    next_bytes = kv_bytes + kv_bytes // TOKENS
    guard_by_id = {}
    for owner in (sid, peer) if case != "exclusive" else (sid,):
        leases.create_session(session_id=owner)
        guard = leases.capture_request_publication_guard(owner)
        guard_by_id[owner] = guard
        await manager.get_or_create(owner, 0, publication_guard=guard)
        identity = await manager.capture_publication_identity(owner, publication_guard=guard)
        # The standalone eager adapter owns its new KV; it uses no VMU arena.
        completed = CompletedState.capture(identity, opening.cache, owner=opening,
                                           completion=completion, store_owned=True)
        await manager.update_kv(owner, opening.cache, publication_guard=guard, public_opening=opening,
                                expected_identity=identity, completed_state=completed)
        del completed
        profile = controller.begin_session_step(owner, "prefill", TOKENS, TOKENS,
                                                next_kv_bytes=next_bytes, next_tokens=1,
                                                next_growth_bytes=next_bytes)
        assert controller.commit_session_step(profile)
    del opening
    alice = manager._sessions[sid]
    expect_shared = case != "exclusive"
    assert kv_placement_policy.recoverable_bytes(alice) == (0 if expect_shared else kv_bytes)
    pre = snapshot()
    demand = pre["driver_free"] - controller.safety_margin_bytes + kv_bytes // 2

    async def request_workspace():
        async with gpu_execution_guard(phase="llama_witness_workspace"):
            with controller.reservation(phase="llama_witness_workspace", required_bytes=demand):
                scratch = torch.empty(demand, dtype=torch.uint8, device="cuda")
                scratch.fill_(123)
                assert int(scratch[::MIB].sum().item()) == 123 * ((demand + MIB - 1) // MIB)

    async def check_refusal():
        try:
            await request_workspace()
        except GpuReservationRejected as error:
            return error.required_bytes == demand
        return False

    assert await check_refusal()
    parked = await manager.park_kv_to_host(sid, publication_guard=guard_by_id[sid])
    assert parked.outcome == "moved" and parked.moved_bytes == kv_bytes, parked
    after_park = snapshot()
    released = pre["allocated"] - after_park["allocated"]
    assert released == parked.freed_device_bytes == (0 if expect_shared else kv_bytes)
    peer_closed_pending = False
    original_borrow = public_prefix.borrow_parked_opening
    original_restore = pool.restore_and_copy
    host_restore_calls = 0

    def counted_restore(*args, **kwargs):
        nonlocal host_restore_calls
        host_restore_calls += 1
        return original_restore(*args, **kwargs)

    @asynccontextmanager
    async def close_during_borrow(session):
        nonlocal peer_closed_pending
        async with original_borrow(session) as alias:
            assert alias is not None and alias.owners == 1 and alias.pending == 1
            before_close = torch.cuda.memory_allocated()
            assert await manager.close_session(peer) == 0
            assert alias.owners == 0 and alias.pending == 1
            assert torch.cuda.memory_allocated() == before_close
            peer_closed_pending = True
            yield alias

    if case == "departed":
        assert await check_refusal()
        assert await manager.close_session(peer) == kv_bytes
    elif case == "held":
        assert await check_refusal()
        public_prefix.borrow_parked_opening = close_during_borrow
    if case != "held":
        # Once the exact backing is gone, the very same physical request fits.
        await request_workspace()
        snapshot()
    pool.restore_and_copy = counted_restore
    try:
        restored = await manager.restore_kv_from_host(
            sid, publication_guard=guard_by_id[sid], expected_ticket=parked.ticket)
    finally:
        public_prefix.borrow_parked_opening = original_borrow
        pool.restore_and_copy = original_restore
    assert host_restore_calls == (0 if case == "held" else 1)
    assert restored == kv_bytes
    assert (alice.content_version, kv_seq_length(alice.kv_cache)) == (1, TOKENS)
    assert alice.last_restore_source == ("resident_public" if case == "held" else "host")
    guarantee = controller.guaranteed(sid)
    assert guarantee is not None and guarantee[1:] == (next_bytes, 0, 1)
    assert peer_closed_pending == (case == "held")
    # The consumed reservation and subsequent exact publication both run
    # against the restored lease and original content version.
    identity = await manager.capture_publication_identity(sid, publication_guard=guard_by_id[sid])
    async with gpu_execution_guard(phase="llama_witness_next"):
        with controller.reservation(phase="decode", session_id=sid,
                                    required_bytes=guarantee[0], persistent_bytes=next_bytes,
                                    step_shape=(0, 1)):
            predicted = step(model, next_token, alice.kv_cache)
            digest = logits_digest(predicted.logits)
    assert digest == oracle
    await manager.update_kv(sid, predicted.past_key_values, publication_guard=guard_by_id[sid],
                            expected_identity=identity)
    assert (alice.content_version, kv_seq_length(alice.kv_cache)) == (2, TOKENS + 1)
    del predicted
    try:
        await manager.restore_kv_from_host(sid, publication_guard=guard_by_id[sid], expected_ticket=parked.ticket)
    except StaleKVParkTicket as error:
        stale = error.reason
    else:
        raise AssertionError("a consumed ticket could restore a superseded version")
    await manager.close_session(sid)
    for owner in guard_by_id:
        leases.kill_session(owner)
    assert (await manager.audit_resources())["total_sessions"] == 0
    assert not pool.swapped_sessions
    assert not manager.stats["kv_bytes_pinned"]
    return dict(case=case, kv_bytes=kv_bytes, physical_release_on_park=released,
                expected_restore_source=alice.last_restore_source,
                peer_closed_pending=peer_closed_pending, host_restore_calls=host_restore_calls,
                ticket=parked.ticket.as_dict(),
                next_turn_reservation=list(guarantee), next_version=2,
                next_seq_length=TOKENS + 1, next_logits_sha256=digest,
                demand_bytes=demand, before_park=pre, after_park=after_park, stale_ticket_reason=stale)


async def main(args):
    os.environ["DJINN_KV_PHYSICAL_PLACEMENT"] = "1"
    os.environ["DJINN_SERIALIZE_GPU_EXECUTION"] = "1"
    os.environ["DJINN_KV_HOST_POOL_GB"] = "1"
    total = torch.cuda.get_device_properties(0).total_memory
    cap = int(args.budget * GIB)
    torch.cuda.set_per_process_memory_fraction(cap / total)
    # Reservations also see the study entitlement at the driver boundary.
    os.environ["DJINN_HBM_SAFETY_MARGIN_BYTES"] = str(total - cap)
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, torch_dtype=torch.float16, attn_implementation="sdpa",
        local_files_only=True).cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    tokens = torch.arange(TOKENS, dtype=torch.long).unsqueeze(0) + 1024
    next_token = torch.tensor([[931]], dtype=torch.long)
    independent = step(model, tokens)
    oracle = logits_digest(step(model, next_token, independent.past_key_values).logits)
    del independent
    pool, manager, leases = get_swap_pool(), KVSessionManager(), get_session_manager(vmu=None)
    controller = get_gpu_reservation_controller()
    try:
        cases = [await run_case(case, model, tokens, next_token, oracle, pool, manager, leases, controller)
                 for case in ("held", "departed", "exclusive")]
        peak = torch.cuda.max_memory_reserved()
        assert peak <= cap
        return dict(gpu=torch.cuda.get_device_name(), budget_bytes=cap, peak_reserved_bytes=peak,
                    oracle_sha256=oracle, cases=cases)
    finally:
        for sid in list(manager._sessions):
            await manager.close_session(sid)
        leases.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("qualification requires invariant assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=(19.5, 24.), required=True, type=float)
    parser.add_argument("--snapshot", default=SNAPSHOT, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = asyncio.run(main(args))
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
