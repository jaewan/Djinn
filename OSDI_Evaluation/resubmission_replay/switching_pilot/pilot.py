"""New-profile entrypoint around unchanged qualified switching algorithms."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
from OSDI_Evaluation.resubmission_replay.switching_pilot import ledger, protocol as scope
from OSDI_Evaluation.resubmission_replay.switching_compare import public


def sources():
    paths = list(Path(__file__).parent.glob("*.py")) + list(Path(__file__).parent.glob("*.md"))
    paths += list((Path(__file__).parent.parent / "switching_compare").glob("*.py"))
    paths += list((Path(__file__).parent.parent / "switching_policy").glob("*.py"))
    return paths


@contextmanager
def public_profile():
    original = public.load_protocol
    public.load_protocol = scope.load_protocol
    try:
        yield
    finally:
        public.load_protocol = original


class JsonView:
    def dumps(self, value, *args, **kwargs):
        return json.dumps(ledger.normalize(value), *args, **kwargs)
    def __getattr__(self, name):
        return getattr(json, name)


async def client(out):
    decoder = ledger.Decoder()
    failure, serialization_ns = None, 0
    originals = public.Client, public.json, public.write_json
    public.Client = lambda *args, **kwargs: ledger.ReceivingConnection(originals[0](*args, **kwargs), decoder)
    public.json = JsonView()
    def save(path, value):
        nonlocal serialization_ns
        begin = time.monotonic_ns()
        if Path(path) == out / "result.json":
            value = {**value, "schema": scope.SCHEMA, "evidence_profile": "lossless_copy_ledger_prefixes"}
        try:
            return write_json(path, ledger.normalize(value))
        finally:
            serialization_ns += time.monotonic_ns() - begin
    public.write_json = save
    try:
        with public_profile():
            return await public.client(out)
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        public.Client, public.json, public.write_json = originals
        begin = time.monotonic_ns()
        try:
            write_json(out / "copy_ledger.json", decoder.artifact())
        except BaseException as exc:
            failure = repr(exc)
            raise
        finally:
            memory = public.process_memory()
            write_json(out / "client_tail.json", {"failure": failure, "memory": memory,
                "monotonic_ns": time.monotonic_ns(), "result_serialization_ns": serialization_ns,
                "ledger_serialization_ns": time.monotonic_ns() - begin,
                "scope": "client VmHWM sampled after result and ledger serialization"})
            if memory["peak_rss_bytes"] > scope.protocol()["host_budget_bytes"]:
                raise RuntimeError("client serialization peak exceeded observed host cap")


async def worker(out):
    scope.load_protocol(out / "protocol.json")
    encoder, original = ledger.Encoder(), public.Listener
    public.Listener = lambda *args, **kwargs: ledger.SendingListener(original(*args, **kwargs), encoder)
    try:
        await public.worker(out)
    finally:
        public.Listener = original
        write_json(out / "observer_delta_sender.json", {"schema": ledger.DELTA,
            "worker": list(encoder.identity) if encoder.identity else None,
            "frames": encoder.frames, "transmitted_copy_events": encoder.delta_events,
            "final_count": len(encoder.signatures), "sha256": encoder.hash.hexdigest(),
            "logical_full_history_events_without_delta": encoder.logical_history_events,
            "listener_restored": public.Listener is original})


def run_public(out, protocol):
    # Old run() uses its module __file__ for child entrypoints. Only this harness
    # process substitutes it, so both children enter this explicit new profile.
    original_file, original_snapshot = public.__file__, public.snapshot
    public.__file__ = __file__
    public.snapshot = lambda destination, extra=(): original_snapshot(destination, extra=list(extra) + sources())
    try:
        with public_profile():
            return public.run(out, protocol)
    finally:
        public.__file__, public.snapshot = original_file, original_snapshot


def run_baseline(out, protocol):
    import torch
    from OSDI_Evaluation.resubmission_replay.switching_compare import baseline
    spec = scope.load_protocol(protocol)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    snapshot(out, extra=sources() + [protocol])
    write_json(out / "spec.json", spec)
    torch.set_num_threads(1)
    status = {"schema": scope.SCHEMA, "completed": False, "start_ns": time.monotonic_ns()}
    try:
        baseline.run_baseline(spec, out)
        status["completed"] = True
    except BaseException as exc:
        status["error"] = repr(exc)
        raise
    finally:
        status["end_ns"] = time.monotonic_ns()
        public.capture_source_boundary(out)
        rows = json.loads((out / "source_manifest.json").read_text())["files"]
        boundary = json.loads((out / "source_boundary.json").read_text())["files"]
        status["source_unchanged"] = all(a["sha256"] == b["live_sha256"] for a, b in zip(rows, boundary))
        write_json(out / "status.json", status)
        seal(out)
    return 0 if status["completed"] and status["source_unchanged"] else 2


def prepare(out, native):
    from OSDI_Evaluation.resubmission_replay.switching_policy.policy import plan_lru, audit_lru_history
    from OSDI_Evaluation.resubmission_replay.switching_compare import contract
    verify(native)
    scope.native_compatible(json.loads((native / "spec.json").read_text()))
    snapshot(out, extra=sources())
    spec = scope.protocol()
    write_json(out / "protocol.json", spec)
    predictions = {}
    for name, placement in (("djinn", "contiguous"), ("baseline", "packed")):
        rows = plan_lru(spec["trace"], contract.footprints(name), contract.GPU_WEIGHT_BUDGET, placement)
        predictions[name] = {"predicted_not_observed": True, "rows": rows,
            "summary": audit_lru_history(spec["trace"], contract.footprints(name), contract.GPU_WEIGHT_BUDGET, rows, placement)}
    write_json(out / "predicted_policy.json", predictions)
    write_json(out / "native_identity.json", {"directory": str(native.resolve()),
        "manifest_sha256": digest(native / "manifest.json"), "task_compatible": True,
        "reason": "same_A_B_C_revisions_P23_G50_FP16_eager_full_endpoints; only request history changes"})
    public.capture_source_boundary(out)
    seal(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("prepare", "public", "baseline", "worker", "client", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        print(json.dumps({"gpu_executed": False, "protocol": scope.protocol()}))
        return 0
    if args.role == "prepare":
        if args.native is None:
            raise RuntimeError("prepare needs an existing sealed --native reference")
        prepare(args.out, args.native)
        return 0
    if args.role in {"public", "baseline"}:
        if not args.i_have_gpu_approval or args.protocol is None:
            raise RuntimeError("requires --i-have-gpu-approval, --protocol and external GPU guard")
        return (run_public if args.role == "public" else run_baseline)(args.out, args.protocol)
    if args.role == "worker":
        asyncio.run(worker(args.out))
        return 0
    return asyncio.run(client(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
