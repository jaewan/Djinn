#!/usr/bin/env python3
"""One raw process repetition for the frozen word-LM application gate."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "experiments" / "g4"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.frontend.core.storage_graph_session import ResidentTensorView, StorageGraphCompiledSession
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client, StorageGraphM0Server
from experiments.word_lm_storagegraph_transition import (
    configure_word_lm_transition,
    word_lm_storage_step,
)
from workloads import BPTT, CLIP, LR, build_word_lm


def _state(live) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    names = tuple(name for name, _ in live.model.named_parameters())
    index = BPTT  # post-warm-up boundary
    data = live.train_data[index:index + BPTT]
    target = live.train_data[index + 1:index + 1 + BPTT].reshape(-1)
    tensors = {
        **{f"param.{name}": parameter.detach().requires_grad_(True)
           for name, parameter in live.model.named_parameters()},
        "hidden.h": live.hidden[0].detach(), "hidden.c": live.hidden[1].detach(),
        "batch.data": data.detach(), "batch.target": target.detach(),
    }
    return tensors, names


def _topology(tensors: dict[str, torch.Tensor]) -> list[dict]:
    groups = {}
    result = []
    for name in sorted(tensors):
        tensor = tensors[name]
        token = int(tensor.untyped_storage()._cdata)
        group = groups.setdefault(token, len(groups))
        result.append({
            "name": name, "group": group, "shape": list(tensor.shape),
            "stride": list(tensor.stride()), "offset": tensor.storage_offset(),
            "requires_grad": tensor.requires_grad,
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup != 2 or args.trials != 10:
        raise SystemExit("frozen protocol requires 2 warmups and 10 trials")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    worker = StorageGraphM0Worker(device=args.device, worker_generation=61)
    server = StorageGraphM0Server(worker)
    server.start()
    arms = {}
    try:
        live = build_word_lm(worker.device, warm_up=True)
        initial_device, parameter_names = _state(live)
        configure_word_lm_transition(
            live.model, live.criterion, parameter_names, lr=LR, clip=CLIP,
        )
        initial_bundle = build_continuation(
            session_id="word-lm-source", continuation_id="word-lm-initial",
            tensors=initial_device,
        )
        initial_topology = _topology(initial_device)
        initial_cpu, _ = restore_continuation(initial_bundle, device="cpu")

        # Compile once; both publication arms execute the exact same admitted graph.
        compiler_client = StorageGraphM0Client(*server.address, timeout=120, persistent=True)
        compiler = StorageGraphCompiledSession(
            worker=worker, client=compiler_client, session_id=f"word-compiler-{args.seed}",
            epoch=1, publication_mode="storage_native",
        )
        argument_names = (
            *(f"param.{name}" for name in parameter_names),
            "hidden.h", "hidden.c", "batch.data", "batch.target",
        )
        try:
            program = compiler.compile(
                name="word-lm-storage-step", implementation=word_lm_storage_step,
                example_args=tuple(initial_cpu[name] for name in argument_names),
                tensor_argument_names=argument_names, stack_upper_bound_bytes=0, certified_no_external_effects=True,
            )
        except Exception as exc:
            report = {
                "schema": "djinn.word-lm-storagegraph/run-v1",
                "seed": args.seed, "device": args.device,
                "terminal_status": "REFUSED_COVERAGE",
                "phase": "captured_program_registration",
                "error_type": type(exc).__name__, "error": str(exc),
                "cudnn_enabled": bool(torch.backends.cudnn.enabled),
                "torch_version": str(torch.__version__),
                "timing_produced": False,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
            compiler.close()
            compiler_client.close()
            return 0
        compiler.close()
        compiler_client.close()

        for label, mode in (("canonical", "canonical"), ("storage_native", "storage_native")):
            client = StorageGraphM0Client(*server.address, timeout=120, persistent=True)
            runtime = StorageGraphCompiledSession(
                worker=worker, client=client, session_id=f"word-{label}-{args.seed}",
                epoch=1, publication_mode=mode,
            )
            local, _ = restore_continuation(initial_bundle, device="cpu")
            state = runtime.bind(local, continuation_id=f"word-{label}")
            arms[label] = (client, runtime, state)

        native, _ = restore_continuation(initial_bundle, device=worker.device)
        total = args.warmup + args.trials
        rng = random.Random(args.seed)
        raw = []
        losses = {"native": [], "canonical": [], "storage_native": []}
        for pair in range(total):
            native_started = time.perf_counter_ns()
            native_result = word_lm_storage_step(*(native[name] for name in argument_names))
            if worker.device.type == "cuda":
                torch.cuda.synchronize(worker.device)
            native_ns = time.perf_counter_ns() - native_started
            losses["native"].append(float(native_result[0].cpu()))
            order = ["canonical", "storage_native"]
            rng.shuffle(order)
            for label in order:
                client, runtime, state = arms[label]
                req0, rep0 = client.wire_request_bytes, client.wire_reply_bytes
                result = runtime.run_resident(program, state)
                loss, parameter_view = result.values
                if not isinstance(parameter_view, ResidentTensorView):
                    raise RuntimeError("authoritative parameter unexpectedly egressed")
                losses[label].append(float(loss))
                if pair >= args.warmup:
                    raw.append({
                        "pair": pair - args.warmup, "order": order, "arm": label,
                        "boundary_ns": int(state.last_metrics_ns["total_boundary"]),
                        "native_compute_ns": native_ns,
                        "loss": float(loss),
                        "request_bytes": client.wire_request_bytes - req0,
                        "reply_bytes": client.wire_reply_bytes - rep0,
                        "output_payload_bytes": len(state.last_receipt["output_payload"]),
                        "output_payload_names": state.last_receipt["output_payload_names"],
                        "writes": len(state.last_receipt["writes"]),
                        "staged_unique_bytes": state.last_receipt.get("staged_unique_bytes"),
                        "hashed_unique_bytes": state.last_receipt.get("hashed_unique_bytes"),
                    })

        final = {}
        for label, (_client, runtime, state) in arms.items():
            runtime.materialize(state)
            final[label] = state.local_tensors
        correctness = {}
        for label in ("canonical", "storage_native"):
            values_ok = all(
                torch.allclose(final[label][name], native[name].cpu(), rtol=1e-5, atol=1e-6)
                for name in argument_names
            )
            loss_ok = all(abs(a - b) <= 1e-5 * max(1.0, abs(b)) + 1e-6
                          for a, b in zip(losses[label], losses["native"]))
            correctness[label] = {
                "values": values_ok, "losses": loss_ok,
                "topology": _topology(final[label]) == initial_topology,
                "no_grad_state": all(tensor.grad is None for tensor in final[label].values()),
            }
        summaries = {}
        for label in ("canonical", "storage_native"):
            values = [row["boundary_ns"] for row in raw if row["arm"] == label]
            summaries[label] = {"median_ns": int(statistics.median(values)),
                                "min_ns": min(values), "max_ns": max(values)}
        report = {
            "schema": "djinn.word-lm-storagegraph/run-v1",
            "seed": args.seed, "device": args.device,
            "torch_version": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
            "parameter_count": len(parameter_names),
            "state_unique_bytes": initial_bundle.charged_bytes,
            "initial_topology": initial_topology,
            "correctness": correctness, "losses": losses,
            "summaries": summaries,
            "reduction_fraction": ((summaries["canonical"]["median_ns"] -
                                    summaries["storage_native"]["median_ns"]) /
                                   summaries["canonical"]["median_ns"]),
            "raw": raw,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        return 0
    finally:
        for client, runtime, bound_state in arms.values():
            try:
                runtime.close()
            except Exception:
                pass
            client.close()
        server.close()
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
