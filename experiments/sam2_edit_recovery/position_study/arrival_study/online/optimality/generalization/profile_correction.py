"""Measure worker wall spans for the same qualified A40 correction in two arms."""

import argparse
from collections import defaultdict
from functools import wraps
import json
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter_ns
from types import SimpleNamespace

from slot_qualification import CHECKPOINT, configure, cpu_weights, worker_options
from run import (ALICE_CORRECTION, ALICE_INITIAL, EXP, Hooks, Trial, build_worker,
                 check_mask, source_identity, torch)
from serve import Handler, Server


MIB = 1 << 20


class Spans:
    """Record existing call boundaries without adding a fence to the RPC path."""

    def __init__(self):
        self.records = None
        self.stream_events = []

    def patch(self, owner, name, label, *, event=False, inspect=None):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            records = self.records
            if records is None:
                return original(*args, **kwargs)
            start = perf_counter_ns()
            if event:
                before = torch.cuda.Event(enable_timing=True)
                after = torch.cuda.Event(enable_timing=True)
                before.record()
            output = original(*args, **kwargs)
            if event:
                after.record()
                self.stream_events.append((before, after))
            end = perf_counter_ns()
            extra = {} if inspect is None else inspect(output, args, kwargs)
            records.append(dict(stage=label, start_ns=start, finish_ns=end, **extra))
            return output

        setattr(owner, name, measured)

    def begin(self, instrumented):
        self.records = [] if instrumented else None
        self.stream_events = []

    def end(self, start, finish, verify_end):
        if self.records is None:
            return {"instrumented": False, "rpc_ms": (finish-start)/1e6}
        records, self.records = self.records, None
        torch.cuda.synchronize()  # Outside the timed client RPC and verification.
        intervals = defaultdict(list)
        for row in records:
            phase = row["stage"]
            intervals[phase].append((row["finish_ns"] - row["start_ns"])/1e6)
            row["start_ns"] -= start
            row["finish_ns"] -= start
        worker, = [r for r in records if r["stage"] == "worker"]
        intervals["ingress_to_worker"].append(worker["start_ns"]/1e6)
        intervals["worker_to_client_json_decoded"].append((finish-start-worker["finish_ns"])/1e6)
        intervals["client_oracle_verification"].append((verify_end-finish)/1e6)
        intervals["model_stream_elapsed"].extend(a.elapsed_time(b) for a,b in self.stream_events)
        return {"instrumented": True, "rpc_ms": (finish-start)/1e6,
                "phases_ms": {k:sum(v) for k,v in intervals.items()}, "spans": records}


def instrument(worker, arm):
    spans = Spans()
    spans.patch(worker, "handle", "worker")
    spans.patch(worker.predictor, "add_new_points_or_box", "predictor_cpu_call", event=True)
    if arm == "djinn":
        import djinn_worker
        from djinn.server import registered_transition as rt

        spans.patch(rt, "_state_tensor_to_bytes", "read_state_bytes",
                    inspect=lambda output,args,kw: {"bytes":len(output)})
        spans.patch(rt, "join_continuation", "manifest_and_payload_validation")
        spans.patch(rt, "materialize_continuation", "restore_private_tensors")
        spans.patch(djinn_worker, "_unpack", "unpack_state_tree")
        spans.patch(djinn_worker, "_mask", "wait_copy_and_encode_mask")
        spans.patch(djinn_worker, "_pack", "pack_state_tree")
        spans.patch(rt, "_build_with_header", "build_continuation",
                    inspect=lambda output,args,kw: {"payload_bytes":len(output[0].payload),
                                                    "manifest_bytes":len(output[1])})
        spans.patch(rt, "continuation_state_values", "build_store_values")
        spans.patch(worker.store, "compare_and_swap_many", "stage_and_commit")
    else:
        spans.patch(worker, "_stage", "stage_state_containers")
        spans.patch(worker, "_mask", "wait_copy_and_encode_mask")
        spans.patch(worker, "_receipt", "serialize_reply_receipt")
    return spans


def account(samples):
    modes = {m:[s for s in samples if s["instrumented"] == m] for m in (False,True)}
    traced = modes[True]
    phase_samples = {k:[s["phases_ms"][k] for s in traced] for k in traced[0]["phases_ms"]}
    return {
        "instrumented_rpc_median_ms": median(s["rpc_ms"] for s in traced),
        "uninstrumented_rpc_median_ms": median(s["rpc_ms"] for s in modes[False]),
        "instrumented_phase_median_ms": {k:median(v) for k,v in phase_samples.items()},
    }


def run(arm, pairs):
    configure(860)
    opts = worker_options(arm)
    references = json.loads((EXP/"results/qualified_resident/oracle.json").read_text())
    expected = references["references"]["alice_single"]["edit_2_preview"]
    hooks = Hooks("/dev/null", enabled=False)
    worker = build_worker(opts, hooks, "profile")
    worker.generations.enable_single_slot(cpu_weights(CHECKPOINT))
    spans = instrument(worker, arm)
    with Server(("127.0.0.1", 0), Handler) as server:
        server.worker, server.hooks, server.device, server.benchmark = worker, hooks, "cuda:0", False
        scheduler = server.enable_workflows(860)
        assert scheduler.allow_overlap
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        client = SimpleNamespace(incarnation="profile", port=server.server_address[1])
        samples = []
        # Reverse each pair's toggle order across blocks. Drop two warm-up
        # episodes before collecting data and use fresh session IDs throughout.
        toggles = [m for i in range(pairs) for m in ((True, False) if i % 2 else (False, True))]
        try:
            for i, traced in enumerate((False, False, *toggles)):
                sid = f"profile-{i}"
                start = Trial.envelope(client,"open",sid,"open",0,{"video":"alice"})
                initial = Trial.envelope(client,"edit",sid,"initial",0,ALICE_INITIAL)
                correction = Trial.envelope(client,"edit",sid,"correct",1,ALICE_CORRECTION)
                close = Trial.envelope(client,"close",sid,"close",2,{})
                assert Trial.rpc(client,start)["revision"] == 0
                assert Trial.rpc(client,initial)["revision"] == 1
                spans.begin(traced)
                begin = perf_counter_ns()
                answer = Trial.rpc(client,correction)
                finish = perf_counter_ns()
                assert answer["status"] == "ok" and answer["revision"] == 2
                check_mask(answer,expected,0,2)
                sample = spans.end(begin,finish,perf_counter_ns())
                assert Trial.rpc(client,close)["status"] == "ok"
                if i >= 2:
                    samples.append(sample)
        finally:
            server.shutdown()
            listener.join()
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    assert not stats["num_ooms"] and stats["reserved_bytes.all.peak"] <= 860*MIB
    assert not worker.generation_status()["session_generations"]
    return dict(arm=arm, cap_mib=860, correction_mask_sha256=expected["mask_sha256"],
                gpu=torch.cuda.get_device_name(), pairs=pairs, samples=samples,
                summary=account(samples), peak_reserved_mib=stats["reserved_bytes.all.peak"]/MIB,
                source=source_identity()["source_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("djinn", "native"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("pairs must be positive")
    with args.output.open("x") as f:
        json.dump(run(args.arm, args.pairs), f, indent=2)
        f.write("\n")
