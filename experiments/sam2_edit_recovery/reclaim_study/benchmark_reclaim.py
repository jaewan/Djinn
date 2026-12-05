"""Run one constructed two-client episode in a fresh, allocator-capped A40 process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from functools import partial
import sys
from time import monotonic_ns
from uuid import uuid4

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from benchmark import check_mask
from cache_reclaim import CacheGrant, release_cached_features
from harness_support import Hooks
from native_worker import NativeWorker
from reproduce import DEFAULT_ASSETS, sha
from run_comparison import ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL, payload_digest
from serve import synchronize_offloaded_outputs

sys.path.insert(0, str(DEFAULT_ASSETS / "sam2"))
import torch
from sam2.build_sam import build_sam2_video_predictor

MIB = 2**20


class Probes(Hooks):
    def capture(self, frame, object_id, logits, phase):
        self.logits.append(hashlib.sha256(logits.detach().cpu().contiguous().numpy().tobytes()).hexdigest())


def memory():
    stats = torch.cuda.memory_stats()
    return dict(live=stats["allocated_bytes.all.current"], reserved=stats["reserved_bytes.all.current"],
                driver_free=torch.cuda.mem_get_info()[0], ooms=stats["num_ooms"])


class Owner:
    """The owner thread answers pressure callbacks using its most recent published grant."""
    def __init__(self):
        self.grant = None

    def approve(self, expected):
        return self.grant if self.grant == expected else None


def episode(worker, hooks, refs, arm, pool):
    owners = {name: Owner() for name in ("alice", "bob")}
    grants = {}
    rows = []
    started = monotonic_ns()

    deferred = []

    def offer(user, op, attempt, base, payload, expected, keys=(), replay=False, queued=False):
        other = "alice" if user == "bob" else "bob"
        row = dict(user=user, op=op, attempt=attempt, base=base, queued_retry=queued,
                   offered_ns=monotonic_ns()-started, attempts=[])
        rows.append(row)
        run = partial(execute, row, user, other, op, attempt, base, payload, expected, keys, replay)
        if arm == "serial" and user == "bob" and "alice" in grants:
            deferred.append(run)
        else:
            run()
        return row

    def execute(row, user, other, op, attempt, base, payload, expected, keys, replay):
        grant = grants.get(user)
        if op != "open" and (grant is None or (not replay and grant.revision != base)
                              or (replay and grant.revision < expected)):
            row["result"] = "missing_predecessor"
            row["completed_ns"] = monotonic_ns()-started
            return
        req = dict(op=op, session_id=user, session_epoch=1, attempt=attempt, base_revision=base,
                   payload=payload, payload_digest=payload_digest(payload), worker_incarnation=worker.incarnation)
        # One serial dispatcher owns the device throughout failure, release and retry.
        for index in range(2):
            hooks.logits, hooks.encoders, hooks.decoders = [], 0, 0
            torch.cuda.synchronize()
            before = memory()
            torch.cuda.reset_peak_memory_stats()
            begin = monotonic_ns()
            reply = worker.handle(req)
            torch.cuda.synchronize()
            end = monotonic_ns()
            after = memory()
            sample = dict(start_ns=begin-started, end_ns=end-started, before=before, after=after,
                          peak_live=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                          encoders=hooks.encoders, decoders=hooks.decoders)
            row["attempts"].append(sample)
            if reply["status"] == "ok":
                assert reply["revision"] == expected
                if keys:
                    entries = reply["frames"] if op in ("track", "observe") else [reply]
                    assert len(entries) == len(keys)
                    for i, (entry, key) in enumerate(zip(entries, keys)):
                        check_mask(entry, refs[user+"_single"][key], i, 2 if user == "alice" else 1)
                    expected_hashes = [refs[user+"_single"][key]["logit_sha256"] for key in keys]
                    assert hooks.logits == ([] if replay else expected_hashes), (user, op, hooks.logits)
                    if replay:
                        assert hooks.encoders == hooks.decoders == 0
                if op == "close":
                    grants.pop(user)
                    owners[user].grant = None
                elif op != "observe" and not replay:
                    grant = CacheGrant(worker.incarnation, user, 1, expected)
                    grants[user] = owners[user].grant = grant
                sample["result"] = row["result"] = "ok"
                break
            if reply.get("exception") != "OutOfMemoryError":
                raise RuntimeError(reply)
            sample["result"] = row["result"] = "allocator_oom"
            sample["detail"] = reply["message"]
            assert after["ooms"] > before["ooms"]
            session = worker.sessions.get(user)
            assert (session is None if op == "open" else
                    session.snapshot.revision == grant.revision and session.staged_attempt is None)
            if index or arm in ("keep", "queue", "serial"):
                break
            donor = user if arm == "self" else other
            target = grants.get(donor)
            if target is None:
                break
            begin = monotonic_ns()
            if arm == "callback":
                target = pool.submit(owners[donor].approve, target).result()
            assert target is not None
            pre = memory()
            release = release_cached_features(worker, target)
            post = memory()
            sample["reclaim"] = dict(donor=donor, revision=target.revision, result=release,
                                     before=pre, after=post, start_ns=begin-started,
                                     end_ns=monotonic_ns()-started)
            if release != "released":
                break
        row["completed_ns"] = monotonic_ns()-started

    frames = ("tracked_frame_0", "tracked_frame_1")
    for name in owners:
        offer(name, "open", "open", 0, {"video": name}, 0)
    offer("alice", "edit", "initial", 0, ALICE_INITIAL, 1, ["edit_1_preview"])
    offer("bob", "edit", "initial", 0, BOB_INITIAL, 1, ["edit_1_preview"])
    bob_track = offer("bob", "track", "track", 1, {"start_frame": 0}, 2, frames)
    offer("alice", "edit", "initial", 0, ALICE_INITIAL, 1, ["edit_1_preview"], replay=True)
    offer("alice", "edit", "correction", 1, ALICE_CORRECTION, 2, ["edit_2_preview"])
    offer("alice", "track", "track", 2, {"start_frame": 0}, 3, frames)
    revision = grants["alice"].revision if "alice" in grants else 0
    offer("alice", "close", "close", revision, {}, revision)
    for run in deferred:
        run()
    if arm == "queue" and bob_track["result"] == "allocator_oom":
        drained = offer("bob", "track", "track", 1, {"start_frame": 0}, 2, frames, queued=True)
        bob_track["queue_result"] = drained["result"]
        bob_track["queue_elapsed_ns"] = drained["completed_ns"] - bob_track["offered_ns"]
    offer("bob", "track", "track", 1, {"start_frame": 0}, 2, frames, replay=True)
    # Observe requires a committed track here to qualify the returned path.
    offer("bob", "observe", "return", 2, {}, 2, frames)
    revision = grants["bob"].revision if "bob" in grants else 0
    offer("bob", "close", "close", revision, {}, revision)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["callback", "delegated", "keep", "self", "queue", "serial"], required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--placement", choices=["resident", "offloaded"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    assert "A40" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.cap_mib*MIB/torch.cuda.get_device_properties(0).total_memory)
    qual = EXP / "results" / ("qualified_"+args.placement)
    oracle = qual / "oracle.json"
    model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
        str(DEFAULT_ASSETS / "checkpoints/sam2.1_hiera_tiny.pt"), device="cuda:0")
    offload = args.placement == "offloaded"
    if offload:
        synchronize_offloaded_outputs(model, "cuda:0")
    hooks = Probes(os.devnull, enabled=False)

    def encode(*_):
        hooks.encoders += 1

    def decode(*_):
        hooks.decoders += 1

    model.image_encoder.register_forward_pre_hook(encode)
    model.sam_mask_decoder.register_forward_pre_hook(decode)
    worker = NativeWorker(model, {u: str(qual/"inputs"/u) for u in ("alice", "bob")},
                          incarnation=uuid4().hex, reply_budget=32*MIB, hooks=hooks,
                          device="cuda:0", offload_video_to_cpu=offload, offload_state_to_cpu=offload)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: None).result()
        start_memory = memory()
        rows = episode(worker, hooks, json.loads(oracle.read_text())["references"], args.arm, pool)
    end_memory = memory()
    assert all(s.snapshot.closed for s in worker.sessions.values())
    result = dict(arm=args.arm, cap_mib=args.cap_mib, placement=args.placement, device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), oracle_sha256=sha(oracle), start_memory=start_memory,
                  end_memory=end_memory, offers=rows,
                  source_sha256={p.name:sha(p) for p in (Path(__file__), HERE/"cache_reclaim.py", EXP/"native_worker.py")})
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
