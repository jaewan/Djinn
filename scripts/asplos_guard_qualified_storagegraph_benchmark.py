#!/usr/bin/env python3
"""Diagnostic StorageGraph transport and resident-state boundary benchmark."""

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
from experiments.lt import inputs as I
from experiments.lt import programs as P


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--k", type=int, default=I.P2_K)
    parser.add_argument("--include-native-materialize", action="store_true")
    args = parser.parse_args()
    if args.warmup < 1 or args.trials < 30:
        raise SystemExit("protocol requires >=1 warmup and >=30 trials")
    if not (args.rows > 0 and args.cols > 0 and 0 < args.k <= args.cols):
        raise SystemExit("rows/cols must be positive and k must be in [1, cols]")

    worker = StorageGraphM0Worker(device=args.device, worker_generation=23)
    server = StorageGraphM0Server(worker)
    server.start()
    arms = {}
    try:
        arm_specs = {
            "reconnect": {"persistent": False, "resident": False,
                          "publication_mode": "canonical"},
            "persistent": {"persistent": True, "resident": False,
                           "publication_mode": "canonical"},
            "resident": {"persistent": True, "resident": True,
                         "publication_mode": "canonical"},
            "storage_native": {"persistent": True, "resident": True,
                               "publication_mode": "storage_native",
                               "materialize_after": False},
        }
        for spec in arm_specs.values():
            spec.setdefault("materialize_after", False)
        if args.include_native_materialize:
            arm_specs["storage_native_materialized"] = {
                "persistent": True, "resident": True,
                "publication_mode": "storage_native", "materialize_after": True,
            }
        for label, arm_spec in arm_specs.items():
            persistent = arm_spec["persistent"]
            client = StorageGraphM0Client(
                *server.address, timeout=30, persistent=persistent,
            )
            runtime = StorageGraphCompiledSession(
                worker=worker, client=client, session_id=f"bench-{label}", epoch=1,
                publication_mode=arm_spec["publication_mode"],
            )
            generator = torch.Generator().manual_seed(args.seed)
            base = torch.randn(args.rows, args.cols, generator=generator)
            delta = torch.randn(args.k, args.rows, generator=generator)
            program = runtime.compile(
                name=f"bench-p2-{label}", implementation=P.p2_view_mutation,
                example_args=(base, delta, args.k),
                tensor_argument_names=("base", "delta"),
                scalar_argument_names=("k",), stack_upper_bound_bytes=0, certified_no_external_effects=True,
            )
            state = runtime.bind(
                {"base": base, "delta": delta}, continuation_id=f"bench-{label}",
            )
            arms[label] = (
                client, runtime, program, state, state.last_metrics_ns["seed"],
                arm_spec["resident"],
            )

        order = [label for _ in range(args.warmup + args.trials)
                 for label in arm_specs]
        random.Random(args.seed).shuffle(order)
        seen = {label: 0 for label in arm_specs}
        samples = {label: [] for label in arm_specs}
        phases = {label: {} for label in arm_specs}
        for label in order:
            client, runtime, program, state, _seed_ns, resident = arms[label]
            request_before = client.wire_request_bytes
            reply_before = client.wire_reply_bytes
            if resident:
                runtime.run_resident(program, state, scalars={"k": args.k})
            else:
                runtime.run(program, state, scalars={"k": args.k})
            if arm_specs[label]["materialize_after"]:
                resident_metrics = dict(state.last_metrics_ns)
                runtime.materialize(state)
                materialize_ns = state.last_metrics_ns["materialize"]
                state.last_metrics_ns = {
                    **resident_metrics,
                    "materialize": materialize_ns,
                    "total_boundary": resident_metrics["total_boundary"] + materialize_ns,
                }
            boundary_request_bytes = client.wire_request_bytes - request_before
            boundary_reply_bytes = client.wire_reply_bytes - reply_before
            seen[label] += 1
            if seen[label] <= args.warmup:
                continue
            samples[label].append(state.last_metrics_ns["total_boundary"])
            phases[label].setdefault("encoded_request_bytes", []).append(
                boundary_request_bytes)
            phases[label].setdefault("encoded_reply_bytes", []).append(
                boundary_reply_bytes)
            for key, value in state.last_metrics_ns.items():
                if key.endswith("required_unique"):
                    continue
                phases[label].setdefault(key, []).append(value)

        report = {
            "schema": "djinn.gqa-boundary-benchmark/v2",
            "device": args.device,
            "state_shape": {"rows": args.rows, "cols": args.cols, "k": args.k},
            "state_unique_bytes": int(base.numel() * base.element_size()
                                      + delta.numel() * delta.element_size()),
            "warmup": args.warmup, "trials": args.trials, "seed": args.seed,
            "torch_version": str(torch.__version__),
            "arms": {},
            "scope": "single-host loopback diagnostic; not physical-network evidence",
        }
        for label in arm_specs:
            client, program_runtime, program, state, seed_ns, resident = arms[label]
            report["arms"][label] = {
                "registration_ns": program.registration_ns,
                "seed_ns": seed_ns,
                "connection_count": client.connection_count,
                "boundary_median_ns": int(statistics.median(samples[label])),
                "boundary_p95_ns": _percentile(samples[label], 0.95),
                "median_metrics": {
                    key: int(statistics.median(values))
                    for key, values in sorted(phases[label].items())
                },
                "resident_state": resident,
                "publication_mode": arm_specs[label]["publication_mode"],
            }
        reconnect = report["arms"]["reconnect"]["boundary_median_ns"]
        persistent = report["arms"]["persistent"]["boundary_median_ns"]
        report["persistent_median_reduction_fraction"] = (reconnect - persistent) / reconnect
        resident = report["arms"]["resident"]["boundary_median_ns"]
        report["resident_vs_materialized_median_reduction_fraction"] = \
            (persistent - resident) / persistent
        storage_native = report["arms"]["storage_native"]["boundary_median_ns"]
        report["storage_native_vs_canonical_resident_median_reduction_fraction"] = \
            (resident - storage_native) / resident
        print(json.dumps(report, sort_keys=True, indent=2))
        return 0
    finally:
        for client, *_ in arms.values():
            client.close()
        server.close()
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
