"""Measure three serial loopback workers against a qualified same-placement GPU oracle."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time
import uuid

from reproduce import DEFAULT_ASSETS, sha, source_identity
from run_comparison import ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL, Trial


class DirectWorker:
    """Serial upstream baseline for successful offers, without staging or replay."""
    def __init__(self, predictor, videos, *, offload_video_to_cpu, offload_state_to_cpu, **kwargs):
        self.predictor, self.videos = predictor, videos
        self.placement = dict(offload_video_to_cpu=offload_video_to_cpu,
                              offload_state_to_cpu=offload_state_to_cpu)
        self.states = {}

    @staticmethod
    def mask(frame, ids, logits):
        value = (logits[0, 0] > 0).byte().cpu().contiguous()
        return dict(frame=int(frame), object_id=int(ids[0]), shape=list(value.shape),
                    mask_b64=base64.b64encode(value.numpy().tobytes()).decode("ascii"))

    def handle(self, request):
        op, sid, p = request["op"], request["session_id"], request["payload"]
        revision = request["base_revision"]
        if op == "open":
            self.states[sid] = self.predictor.init_state(self.videos[p["video"]], **self.placement)
            return dict(status="ok", revision=0, session_epoch=request["session_epoch"])
        state = self.states[sid]
        if op == "edit":
            frame, ids, values = self.predictor.add_new_points_or_box(
                state, p["frame"], p["object_id"], points=p["points"], labels=p["labels"],
                clear_old_points=p["clear_old_points"])
            return dict(status="ok", revision=revision + 1, **self.mask(frame, ids, values))
        if op == "track":
            frames = [self.mask(frame, ids, values) for frame, ids, values in
                      self.predictor.propagate_in_video(state, start_frame_idx=p["start_frame"])]
            return dict(status="ok", revision=revision + 1, frames=frames)
        if op == "close":
            del self.states[sid]
            return dict(status="ok", revision=revision)
        raise ValueError(op)


def check_mask(entry, expected, frame, obj):
    raw = base64.b64decode(entry["mask_b64"], validate=True)
    digest = hashlib.sha256(raw).hexdigest()
    if (entry["frame"] != frame or entry["object_id"] != obj or entry["shape"] != expected["shape"]
            or len(raw) != expected["mask_bytes"]
            or digest != expected["mask_sha256"]):
        raise ValueError("delivered mask differs from qualified same-device oracle")
    return digest


def episode(trial, index, reference, samples, warmup):
    alice, bob = f"alice-{index}", f"bob-{index}"

    def offer(label, op, sid, attempt, base, payload, expected_revision, episode_name=None, preview=None):
        offer_id = uuid.uuid4().hex
        req = trial.envelope(op, sid, attempt, base, payload, offer_id=offer_id)
        start = time.perf_counter_ns()
        result = trial.rpc(req)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        # Verification is outside the timed interval. Persist failures with their offer.
        row = dict(arm=trial.arm, process=trial.number, episode=index, warmup=warmup,
                   label=label, offer_id=offer_id, latency_ms=elapsed, verified=False)
        try:
            if not result or result.get("status") != "ok" or result.get("revision") != expected_revision:
                raise ValueError(f"unexpected reply for {label}: {str(result)[:150]}")
            if episode_name:
                ref = reference[episode_name]
                obj = 1 if sid == bob else 2
                if preview:
                    check_mask(result, ref[preview], 0, obj)
                else:
                    if len(result["frames"]) != 2:
                        raise ValueError("expected two frames")
                    for i, frame in enumerate(result["frames"]):
                        check_mask(frame, ref[f"tracked_frame_{i}"], i, obj)
            row["verified"] = True
        finally:
            samples.write(json.dumps(row) + "\n")
            samples.flush()

    offer("alice_open", "open", alice, "open", 0, {"video": "alice"}, 0)
    offer("bob_open", "open", bob, "open", 0, {"video": "bob"}, 0)
    offer("alice_initial", "edit", alice, "initial", 0, ALICE_INITIAL, 1, "alice_single", "edit_1_preview")
    offer("alice_correction", "edit", alice, "correct", 1, ALICE_CORRECTION, 2, "alice_single", "edit_2_preview")
    offer("bob_edit", "edit", bob, "initial", 0, BOB_INITIAL, 1, "bob_single", "edit_1_preview")
    offer("bob_track", "track", bob, "track", 1, {"start_frame": 0}, 2, "bob_single")
    if trial.arm != "direct":
        offer("alice_replay", "edit", alice, "correct", 1, ALICE_CORRECTION, 2, "alice_single", "edit_2_preview")
    offer("alice_track", "track", alice, "track", 2, {"start_frame": 0}, 3, "alice_single")
    offer("alice_close", "close", alice, "close", 3, {}, 3)
    offer("bob_close", "close", bob, "close", 2, {}, 2)


def run(args):
    qualified = args.qualification.resolve()
    oracle = json.loads((qualified / "oracle.json").read_text())
    manifest = json.loads((qualified / "run_manifest.json").read_text())
    source = source_identity()
    if (not json.loads((qualified / "audit.json").read_text())["passed"] or
            manifest["audit_exit_code"] or manifest["comparison_exit_code"] or
            not manifest["baseline_byte_identical"] or sha(qualified / "oracle.json") != manifest["oracle_sha256"]
            or manifest["source_sha256"] != source["source_sha256"] or oracle["device"] != "cuda:0"):
        raise ValueError("benchmark requires matching, successful cuda:0 qualification")
    args.inputs = qualified / "inputs"
    args.device = oracle["device"]
    args.benchmark = True
    args.offload_video_to_cpu = oracle.get("placement", {}).get("offload_video_to_cpu", False)
    args.offload_state_to_cpu = oracle.get("placement", {}).get("offload_state_to_cpu", False)
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False, parents=True)
    schedule = ["direct", "native", "djinn"]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total,power.limit",
                                   "--format=csv"], text=True).strip()
    meta = dict(**source, gpu=gpu, torch=oracle["torch"], oracle_sha256=sha(qualified / "oracle.json"),
                qualification=str(qualified), placement=oracle.get("placement", {}),
                warmup=args.warmup, measured=args.measured, process_blocks=args.blocks,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING", "0"))
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    groups = defaultdict(list)
    order = []
    for block in range(args.blocks):
        for arm in schedule:
            order.append(arm)
            trial = Trial(arm, block + 1, args)
            sample_file = trial.out / "samples.jsonl"
            try:
                trial.start()
                ready = json.loads(trial.ready.read_text())
                if ready["arm"] != arm or not ready["benchmark"] or ready["device"] != args.device:
                    raise RuntimeError("unexpected benchmark worker")
                with sample_file.open("x") as samples:
                    for i in range(args.warmup + args.measured):
                        episode(trial, i, oracle["references"], samples, i < args.warmup)
            finally:
                trial.stop()
            events = [json.loads(line) for line in trial.events.read_text().splitlines()]
            rows = [json.loads(line) for line in sample_file.read_text().splitlines()]
            allocations = {e["offer_id"]: e for e in events if e["event"] == "benchmark_gpu_allocation"}
            if len(events) != len(rows) or set(allocations) != {r["offer_id"] for r in rows}:
                raise RuntimeError("missing or unexpected per-offer allocation records")
            for row in rows:
                e = allocations[row["offer_id"]]
                if not (e["device"] == args.device and e["peak_allocated_bytes"] >=
                        max(e["allocated_before_bytes"], e["allocated_after_bytes"]) > 0 and row["verified"]):
                    raise RuntimeError("invalid GPU measurement")
                if not row["warmup"]:
                    groups[arm, row["label"]].append((row["latency_ms"], e["peak_allocated_bytes"]))
        schedule = schedule[1:] + schedule[:1]
    summary = {}
    for (arm, label), values in groups.items():
        ms, peaks = zip(*values)
        summary.setdefault(arm, {})[label] = dict(
            n=len(ms), median_ms=median(ms), min_ms=min(ms), max_ms=max(ms),
            peak_allocated_bytes=max(peaks))
    (args.out / "summary.json").write_text(json.dumps(dict(order=order, arms=summary), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--measured", type=int, default=4)
    args = parser.parse_args()
    if min(args.blocks, args.warmup, args.measured) < 1:
        parser.error("blocks, warmup and measured must all be positive")
    run(args)


if __name__ == "__main__":
    main()
