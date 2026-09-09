#!/usr/bin/env python3
"""One raw-sample process repetition for storage-native publication v2."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from djinn.frontend.core.storage_graph_session import StorageGraphCompiledSession
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client, StorageGraphM0Server
from experiments.lt import programs as P


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def _summary(values: list[int]) -> dict[str, int]:
    return {
        "median_ns": int(statistics.median(values)),
        "p95_ns": _percentile(values, 0.95),
        "minimum_ns": min(values),
        "maximum_ns": max(values),
    }


def _make_state(rows: int, cols: int, k: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rows, cols, generator=generator),
        torch.randn(k, rows, generator=generator),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--materialization-campaign", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.trials < 30:
        raise SystemExit("v2 requires at least one warmup and 30 measured pairs")
    if not (args.rows > 0 and args.cols > 0 and 0 < args.k <= args.cols):
        raise SystemExit("rows/cols must be positive and k must be in [1, cols]")

    worker = StorageGraphM0Worker(device=args.device, worker_generation=29)
    server = StorageGraphM0Server(worker)
    server.start()
    arms = {}
    try:
        labels = ("canonical", "storage_native")
        if args.materialization_campaign:
            labels = ("storage_native",)
        for label in labels:
            client = StorageGraphM0Client(*server.address, timeout=30, persistent=True)
            runtime = StorageGraphCompiledSession(
                worker=worker, client=client,
                session_id=f"v2-{label}-{args.seed}", epoch=1,
                publication_mode=("storage_native" if label == "storage_native"
                                  else "canonical"),
            )
            base, delta = _make_state(args.rows, args.cols, args.k, args.seed)
            program = runtime.compile(
                name=f"v2-p2-{label}", implementation=P.p2_view_mutation,
                example_args=(base, delta, args.k),
                tensor_argument_names=("base", "delta"),
                scalar_argument_names=("k",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
            )
            state = runtime.bind(
                {"base": base, "delta": delta}, continuation_id=f"v2-{label}",
            )
            arms[label] = (client, runtime, program, state)

        rng = random.Random(args.seed)
        raw: list[dict] = []
        total_pairs = args.warmup + args.trials
        for pair_index in range(total_pairs):
            order = list(labels)
            rng.shuffle(order)
            for label in order:
                client, runtime, program, state = arms[label]
                request_before = client.wire_request_bytes
                reply_before = client.wire_reply_bytes
                runtime.run_resident(program, state, scalars={"k": args.k})
                metrics = dict(state.last_metrics_ns)
                materialize_ns = None
                if args.materialization_campaign:
                    resident_metrics = metrics
                    runtime.materialize(state)
                    materialize_ns = int(state.last_metrics_ns["materialize"])
                    metrics = resident_metrics
                if pair_index >= args.warmup:
                    raw.append({
                        "pair_index": pair_index - args.warmup,
                        "order": order,
                        "arm": label,
                        "boundary_ns": int(metrics["total_boundary"]),
                        "materialize_ns": materialize_ns,
                        "request_bytes": client.wire_request_bytes - request_before,
                        "reply_bytes": client.wire_reply_bytes - reply_before,
                        "output_manifest_bytes": len(
                            state.last_receipt.get("output_manifest", b"")
                        ),
                        "output_payload_bytes": len(
                            state.last_receipt.get("output_payload", b"")
                        ),
                        "replayed": bool(state.last_receipt.get("replayed", False)),
                        "metrics": {
                            key: int(value) for key, value in sorted(metrics.items())
                            if isinstance(value, int)
                        },
                    })

        # Correctness is checked outside the measured region. Every arm began
        # byte-identically and executed the same number of P2 transitions.
        materialized = {}
        for label, (_client, runtime, _program, state) in arms.items():
            if not state.local_synchronized:
                runtime.materialize(state)
            materialized[label] = {
                name: tensor.detach().cpu().clone()
                for name, tensor in state.local_tensors.items()
            }
        arms_equal = True
        if len(materialized) == 2:
            arms_equal = all(
                torch.equal(materialized["canonical"][name],
                            materialized["storage_native"][name])
                for name in materialized["canonical"]
            )
        expected_base, expected_delta = _make_state(
            args.rows, args.cols, args.k, args.seed,
        )
        expected_base = expected_base.to(worker.device)
        expected_delta = expected_delta.to(worker.device)
        for _ in range(total_pairs):
            P.p2_view_mutation(expected_base, expected_delta, args.k)
        expected = {
            "base": expected_base.cpu(), "delta": expected_delta.cpu(),
        }
        arms_match_native = all(
            torch.equal(tensors[name], expected[name])
            for tensors in materialized.values() for name in expected
        )

        summaries = {}
        for label in labels:
            boundary = [row["boundary_ns"] for row in raw if row["arm"] == label]
            summaries[label] = _summary(boundary)
            materialize = [
                row["materialize_ns"] for row in raw
                if row["arm"] == label and row["materialize_ns"] is not None
            ]
            if materialize:
                summaries[label]["materialize"] = _summary(materialize)
        reduction = None
        if len(labels) == 2:
            canonical = summaries["canonical"]["median_ns"]
            native = summaries["storage_native"]["median_ns"]
            reduction = (canonical - native) / canonical

        base, delta = _make_state(args.rows, args.cols, args.k, args.seed)
        report = {
            "schema": "djinn.storage-native-publication-v2/run-v1",
            "device": args.device,
            "seed": args.seed,
            "shape": {"rows": args.rows, "cols": args.cols, "k": args.k},
            "state_unique_bytes": (
                base.untyped_storage().nbytes() + delta.untyped_storage().nbytes()
            ),
            "warmup_pairs": args.warmup,
            "measured_pairs": args.trials,
            "materialization_campaign": bool(args.materialization_campaign),
            "torch_version": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda),
            "arms_equal_after_run": bool(arms_equal),
            "arms_match_native_after_run": bool(arms_match_native),
            "summaries": summaries,
            "native_reduction_fraction": reduction,
            "raw": raw,
            "scope": "single-host persistent loopback; process run is replication unit",
        }
        encoded = json.dumps(report, sort_keys=True, indent=2) + "\n"
        if args.output is None:
            print(encoded, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded, encoding="utf-8")
        return 0
    finally:
        for client, *_ in arms.values():
            client.close()
        server.close()
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
