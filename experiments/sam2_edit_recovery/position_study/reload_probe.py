"""Exercise live, parked and drained SAM reloads in fresh A40 processes."""
import argparse
import fcntl
import gc
import json
from contextlib import ExitStack
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace
import weakref

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from benchmark import check_mask
from harness_support import Hooks
from predictor_generations import GenerationError
from reproduce import DEFAULT_ASSETS
from run_comparison import ALICE_INITIAL, ALICE_CORRECTION, BOB_INITIAL, Trial
from serve import build_worker, build_predictor_generation

sys.path.insert(0, str(DEFAULT_ASSETS / "sam2"))


def probe(cap, placement, park, drain, peer_work):
    device = "cuda:0"
    assert "A40" in torch.cuda.get_device_name(device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(cap * 2**20 / total, device)
    offload = placement == "offloaded"
    qual = EXP / "results" / ("qualified_" + placement)
    oracle = json.loads((qual / "oracle.json").read_text())["references"]
    options = SimpleNamespace(arm="djinn", device=device, assets=DEFAULT_ASSETS, inputs=qual / "inputs",
                              model_positions=True, omit_model_positions=True, inline_model_positions=False,
                              offload_video_to_cpu=offload, offload_state_to_cpu=offload, benchmark=True)
    hooks = Hooks("/dev/null", enabled=False)
    rows = []
    banks = []
    predictors = []
    created_on = torch.cuda.Stream()
    events = []
    scopes = []

    def load():
        with torch.cuda.stream(created_on):
            predictor, positions = build_predictor_generation(options, hooks)
            predictors.append(weakref.ref(predictor))
            banks.append(weakref.ref(positions))
            scopes.append(positions.scope)
            events.append(created_on.record_event())
            return predictor, positions

    def sample(label, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = monotonic()
        row = {"operation": label, "before_bytes": torch.cuda.memory_allocated()}
        rows.append(row)
        try:
            result = fn()
            row["status"] = "ok"
            return result
        except (GenerationError, torch.cuda.OutOfMemoryError) as exc:
            row.update(status="error", code=getattr(exc, "code", "allocator_oom"), message=str(exc))
        finally:
            torch.cuda.synchronize()
            row.update(elapsed_ms=(monotonic()-t0)*1000, peak_bytes=torch.cuda.max_memory_allocated(),
                       reserved_peak_bytes=torch.cuda.max_memory_reserved(), after_bytes=torch.cuda.memory_allocated())

    def start():
        worker = build_worker(options, hooks, "reload")
        predictors.append(weakref.ref(worker.predictor))
        banks.append(weakref.ref(worker.positions))
        scopes.append(worker.positions.scope)
        return worker

    worker = sample("startup", start)
    envelope = SimpleNamespace(incarnation="reload")

    def offer(user, op, attempt, base, payload, refs=(), *, label=None):
        request = Trial.envelope(envelope, op, user, attempt, base, payload)
        response = sample(label or user + "_" + attempt, lambda: worker.handle(request))
        if response["status"] != "ok":
            rows[-1].update(status="error", code=response["code"], message=response["message"])
            return False
        outputs = response.get("frames", [response])
        for frame, ref in enumerate(refs):
            check_mask(outputs[frame], oracle[user+"_single"][ref], frame, 2 if user=="alice" else 1)
        rows[-1].update(revision=response["revision"], verified_masks=len(refs))
        return True

    assert offer("alice", "open", "open", 0, {"video":"alice"})
    assert offer("alice", "edit", "initial", 0, ALICE_INITIAL, ["edit_1_preview"])
    if park:
        transfer = sample("park_alice", lambda: worker.store.park_session("alice"))
        assert transfer["moved_bytes"] > 0 and transfer["failed_states"] == 0
        rows[-1]["moved_bytes"] = transfer["moved_bytes"]
    def reload_once():
        scope = worker.reload_predictor(load)
        assert events[-1].query()
        return scope
    if drain:
        frames = ["tracked_frame_0", "tracked_frame_1"]
        assert offer("alice", "edit", "correct", 1, ALICE_CORRECTION, ["edit_2_preview"])
        assert offer("alice", "track", "track", 2, {"start_frame":0}, frames)
        assert offer("alice", "close", "close", 3, {})
        assert not worker.generation_status()["session_generations"]
        assert sample("reload_after_alice_close", reload_once) is not None
        assert banks[0]() is None and predictors[0]() is None
        assert offer("bob", "open", "open", 0, {"video":"bob"})
        assert offer("bob", "edit", "initial", 0, BOB_INITIAL, ["edit_1_preview"])
        assert offer("bob", "track", "track", 1, {"start_frame":0}, frames)
        assert offer("bob", "close", "close", 2, {})
        return dict(cap_mib=cap, placement=placement, drained=True, gpu=torch.cuda.get_device_name(),
                    old_predictor_collected=True, samples=rows)

    scope = sample("reload_with_alice_idle", reload_once)
    assert worker.generation_status()["session_generations"]["alice"] == scopes[0]
    sample("export_old_session", lambda: worker.store.export_session("alice", 1))
    assert rows[-1].get("code") == "model_generation_required"
    assert offer("alice", "edit", "initial", 0, ALICE_INITIAL, ["edit_1_preview"], label="alice_replay")
    bob_live = False
    if scope is not None:
        def unexpected_load():
            raise AssertionError("entered third loader while old generation was pinned")
        sample("third_generation_while_pinned", lambda: worker.reload_predictor(unexpected_load))
        assert rows[-1].get("code") == "generation_capacity"
        bob_live = offer("bob", "open", "open", 0, {"video":"bob"})
    assignments = worker.generation_status()
    if bob_live:
        assert assignments["session_generations"]["bob"] == scope
    frames = ["tracked_frame_0", "tracked_frame_1"]
    bob_revision = 0
    if peer_work:
        if bob_live and offer("bob", "edit", "initial", 0, BOB_INITIAL, ["edit_1_preview"], label="bob_live_preview"):
            bob_revision = 1
        elif not bob_live:
            rows.append(dict(operation="bob_live_preview", status="missing_predecessor"))
        if bob_revision == 1:
            if offer("bob", "track", "track", 1, {"start_frame":0}, frames, label="bob_live_track"):
                bob_revision = 2
        else:
            rows.append(dict(operation="bob_live_track", status="missing_predecessor"))
    if park:
        transfer = sample("restore_alice", lambda: worker.store.restore_session("alice"))
        rows[-1].update(moved_bytes=transfer["moved_bytes"], failed_states=transfer["failed_states"])
        if transfer["failed_states"]:
            rows[-1].update(status="error", failures=transfer["failures"])
            assert cap < 1536
    corrected = offer("alice", "edit", "correct", 1, ALICE_CORRECTION, ["edit_2_preview"])
    alice_revision = 2 if corrected else 1
    if peer_work:
        if corrected:
            if offer("alice", "track", "track", 2, {"start_frame":0}, frames, label="alice_live_track"):
                alice_revision = 3
        else:
            rows.append(dict(operation="alice_live_track", status="missing_predecessor"))
    # A side stream reads the retiring model while its last client closes.
    # Report whether the event was actually pending immediately before close.
    with torch.cuda.stream(created_on):
        grid = banks[0]().by_name["64x64"]
        torch.cuda._sleep(100_000_000)
        checksum = grid.sum()
        read_done = created_on.record_event()
        del grid
    pending = not read_done.query()
    # Do not use sample(): its timing pre-fence would drain the side stream.
    close_start = monotonic()
    assert worker.handle(Trial.envelope(envelope, "close", "alice", "close",
                                        alice_revision, {}))["status"] == "ok"
    done_at_close = read_done.query()
    close_ms = (monotonic() - close_start) * 1000
    if scope is not None:
        assert done_at_close
    assert torch.isfinite(checksum).item()
    allocated_at_close = torch.cuda.memory_allocated()
    if scope is not None:
        assert banks[0]() is None and predictors[0]() is None, "close kept a retired predictor alive"
    gc.collect()
    allocated_after_gc = torch.cuda.memory_allocated()
    old_bank_retired = banks[0]() is None
    if scope is not None:
        assert old_bank_retired and predictors[0]() is None
        if not bob_live:
            bob_live = offer("bob", "open", "open", 0, {"video":"bob"}, label="bob_retry_after_alice_close")
            assert bob_live
    if bob_live:
        if bob_revision == 0 and offer("bob", "edit", "initial", 0, BOB_INITIAL, ["edit_1_preview"]):
            bob_revision = 1
        if peer_work and bob_revision == 1 and offer("bob", "track", "track", 1, {"start_frame":0}, frames):
            bob_revision = 2
        assert offer("bob", "close", "close", bob_revision, {})
    assert not worker.generation_status()["session_generations"]
    return dict(cap_mib=cap, placement=placement, parked=park, close_elapsed_ms=close_ms, gpu=torch.cuda.get_device_name(),
                peer_work=peer_work, alloc_bytes_at_close=allocated_at_close, alloc_bytes_after_gc=allocated_after_gc,
                old_predictor_collected=predictors[0]() is None,
                assignments=assignments, read_pending_before_close=pending,
                read_done_at_close=done_at_close, old_bank_collected=old_bank_retired, samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("placement", choices=("resident","offloaded"))
    parser.add_argument("cap_mib", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--park", action="store_true")
    mode.add_argument("--drain", action="store_true")
    parser.add_argument("--peer-work", action="store_true", help="run Bob before Alice resumes and check both tracks")
    args = parser.parse_args()
    if args.drain and args.peer_work:
        parser.error("peer-work requires overlapping generations")
    with ExitStack() as locks:
        for key in ("host-performance", "gpu0"):
            lock = locks.enter_context(open("/tmp/djinn-resource-locks/"+key+".lock", "a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        result = probe(args.cap_mib, args.placement, args.park, args.drain, args.peer_work)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
