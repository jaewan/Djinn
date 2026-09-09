#!/usr/bin/env python3
"""One paired process repetition for the frozen transaction causal ablation."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from djinn.frontend.core.storage_graph_session import StorageGraphCompiledSession
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client, StorageGraphM0Server
from experiments.lt import programs as P


def summary(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {
        "median_ns": int(statistics.median(values)),
        "p95_ns": ordered[min(len(ordered) - 1, math.ceil(.95 * len(ordered)) - 1)],
        "min_ns": min(values), "max_ns": max(values),
    }


def make_state(size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(size, size, generator=generator),
            torch.randn(2, size, generator=generator))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--size", type=int, choices=(512, 1024), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup != 3 or args.trials != 30:
        raise SystemExit("frozen protocol requires 3 warmups and 30 measured pairs")

    worker = StorageGraphM0Worker(device=args.device, worker_generation=33)
    server = StorageGraphM0Server(worker)
    server.start()
    arms = {}
    try:
        for label, engine in (("legacy", "legacy_control"), ("optimized", "optimized")):
            client = StorageGraphM0Client(*server.address, timeout=60, persistent=True)
            runtime = StorageGraphCompiledSession(
                worker=worker, client=client, session_id=f"causal-{label}-{args.seed}",
                epoch=1, publication_mode="storage_native",
                native_transaction_engine=engine,
            )
            base, delta = make_state(args.size, args.seed)
            program = runtime.compile(
                name=f"causal-p2-{label}", implementation=P.p2_view_mutation,
                example_args=(base, delta, 2), tensor_argument_names=("base", "delta"),
                scalar_argument_names=("k",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
            )
            state = runtime.bind(
                {"base": base, "delta": delta}, continuation_id=f"causal-{label}",
            )
            arms[label] = (client, runtime, program, state)

        rng = random.Random(args.seed)
        raw = []
        for pair in range(args.warmup + args.trials):
            order = ["legacy", "optimized"]
            rng.shuffle(order)
            for label in order:
                client, runtime, program, state = arms[label]
                req0, rep0 = client.wire_request_bytes, client.wire_reply_bytes
                runtime.run_resident(program, state, scalars={"k": 2})
                if pair >= args.warmup:
                    receipt = state.last_receipt
                    raw.append({
                        "pair": pair - args.warmup, "order": order, "arm": label,
                        "boundary_ns": int(state.last_metrics_ns["total_boundary"]),
                        "request_bytes": client.wire_request_bytes - req0,
                        "reply_bytes": client.wire_reply_bytes - rep0,
                        "authority_validations": receipt["native_authority_validations"],
                        "digest_primitive": receipt["native_digest_primitive"],
                        "staged_unique_bytes": receipt["staged_unique_bytes"],
                        "hashed_unique_bytes": receipt["hashed_unique_bytes"],
                        "output_payload_bytes": len(receipt["output_payload"]),
                        "phases_ns": {key: int(receipt[key]) for key in (
                            "native_authority_ns", "native_clone_ns",
                            "native_execution_ns", "native_digest_ns",
                            "native_output_ns", "state_staging_ns",
                            "state_publication_ns")},
                    })

        materialized = {}
        storage_digests = {}
        commit_digests = {}
        logical_versions = {}
        for label, (_client, runtime, _program, state) in arms.items():
            runtime.materialize(state)
            materialized[label] = {k: v.clone() for k, v in state.local_tensors.items()}
            graph = worker._graph(state.description["graph_id"], runtime.session_id)
            storage_digests[label] = dict(graph.live_storage_digests or {})
            commit_digests[label] = str(graph.live_commit_digest)
            logical_versions[label] = sorted((graph.live_logical_versions or {}).values())
        values_equal = all(torch.equal(materialized["legacy"][name],
                                       materialized["optimized"][name])
                           for name in materialized["legacy"])
        summaries = {label: summary([r["boundary_ns"] for r in raw if r["arm"] == label])
                     for label in ("legacy", "optimized")}
        reduction = ((summaries["legacy"]["median_ns"] -
                      summaries["optimized"]["median_ns"]) /
                     summaries["legacy"]["median_ns"])
        report = {
            "schema": "djinn.storage-native-causal-ablation/run-v1",
            "device": args.device, "size": args.size, "seed": args.seed,
            "torch_version": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
            "summaries": summaries, "optimized_reduction_fraction": reduction,
            "values_equal": values_equal,
            "storage_digests_equal": (
                sorted(storage_digests["legacy"].values())
                == sorted(storage_digests["optimized"].values())
            ),
            "logical_versions_equal": logical_versions["legacy"] == logical_versions["optimized"],
            "commit_digests_distinct": commit_digests["legacy"] != commit_digests["optimized"],
            "raw": raw,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        return 0
    finally:
        for client, *_ in arms.values():
            client.close()
        server.close()
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
