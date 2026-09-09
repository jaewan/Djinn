"""One warmup and one saved-full-output CPU diagnostic; never starts a model."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time

from . import protocol
from .tracing import Recorder, component_tracing
from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.support import resource_row


def check_resources(row, limit):
    if (row.get("cuda_initialized") is not False
            or not 0 < row["rss_bytes"] <= row["peak_rss_bytes"] <= limit):
        raise RuntimeError("CPU-only process RSS/high-water contract failed")
    return row


def selected_input(spec):
    """Verify the selected archived input, not every unrelated model output."""
    protocol.validate(spec)
    row = spec["input"]
    root = Path(row["capture"]).resolve(strict=True)
    if protocol.make_spec(root) != spec:
        raise ValueError("source report/manifest/selected-response binding differs")
    manifest = support.read_json(root / "manifest.json")
    names = [entry["file"] for entry in manifest["files"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("source manifest has no unique entries")
    expected = {entry["file"]: entry for entry in manifest["files"]}
    for name, sha in (("report.json", row["report_sha256"]),
                      (row["tensor_file"], row["tensor_sha256"])):
        path = (root / name).resolve(strict=True)
        entry = expected.get(name)
        if (not path.is_relative_to(root) or not entry or entry["sha256"] != sha
                or path.stat().st_size != entry["bytes"] or protocol.digest(path) != sha):
            raise ValueError("selected archived artifact differs: " + name)
    return root / row["tensor_file"]


def roundtrip(value, metrics, *, name, out, host_limit_bytes):
    """Calls unchanged dynamically looked-up components; evidence I/O is later."""
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.wire import traffic_accounting

    before = check_resources(resource_row(), host_limit_bytes)
    recorder = Recorder("cpu-component")
    # Setup imports, source hashing, and restoration are outside the root span.
    try:
        with component_tracing(recorder):
            with recorder.span("component_roundtrip", bytes=value.numel()*value.element_size()):
                frame = ModelExecutionSerializer.serialize_execute_response(
                    value, metrics, status="success")
                traffic_digest = traffic_accounting.frame_payload_sha256(frame)
                decoded, returned_metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(frame)
    except BaseException as exc:
        # Preserve a failed diagnostic too; do not turn an exception into an
        # empty round that loses its original timing/restoration observations.
        support.write_json(Path(out) / (name + "_failed_trace.json"), {
            "name": name, "events": recorder.events, "sources": recorder.sources,
            "restoration": recorder.restoration, "resources_before": before,
            "failure_type": type(exc).__module__ + "." + type(exc).__qualname__,
            "evidence_started_ns": time.monotonic_ns()})
        raise
    after = check_resources(resource_row(), host_limit_bytes)
    row = {"name": name, "frame_file": name + ".bin", "tensor_file": name + ".pt",
        "traffic_digest": traffic_digest,
        "returned": {"metrics": returned_metrics, "status": status, "message": message},
        "events": recorder.events, "sources": recorder.sources,
        "restoration": recorder.restoration, "resources_before": before, "resources_after": after,
        "input_storage_pointer": value.untyped_storage().data_ptr(),
        "output_storage_pointer": decoded.untyped_storage().data_ptr()}
    row["evidence_started_ns"] = time.monotonic_ns()
    with (Path(out) / row["frame_file"]).open("xb") as stream:
        stream.write(frame)
        stream.flush()
        os.fsync(stream.fileno())
    with (Path(out) / row["tensor_file"]).open("xb") as stream:
        torch.save(decoded, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    row["evidence_completed_ns"] = time.monotonic_ns()
    # The process cap includes evidence persistence, even though those costs
    # are correctly excluded from the component timing span.
    row["resources_after"] = check_resources(resource_row(), host_limit_bytes)
    return row


def acquire(spec, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode:
        raise RuntimeError("fresh CPU-only invocation requires hidden CUDA and -B")
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("component diagnostic cannot inherit CUDA initialization")
    torch.set_num_threads(1)
    input_path = selected_input(spec)
    package = Path(__file__).parent
    timing = package.parent / "whitebox_13b_timing"
    component_sources = [package / name for name in ("protocol.py", "run.py", "tracing.py", "reduce.py",
        "test_main.py", "test_tracing.py", "test_reduce.py", "WORK_ORDER.md")]
    support.snapshot(out, extra=[*component_sources, *timing.glob("*.py")])
    support.write_json(Path(out) / "spec.json", spec)
    report = {"schema": "r9ah-component-report/1", "spec": spec, "rounds": [],
              "completed": False, "failure": None, "source_unchanged": False}
    try:
        value = torch.load(input_path, map_location="cpu", weights_only=True)
        if (not torch.is_tensor(value) or value.device.type != "cpu" or value.dtype != torch.float32
                or list(value.shape) != protocol.SHAPE or not value.is_contiguous()):
            raise ValueError("selected archived tensor geometry/precision differs")
        for name in spec["rounds"]:
            gc.collect()
            report["rounds"].append(roundtrip(value, spec["input"]["metrics"], name=name, out=out,
                host_limit_bytes=spec["host_limit_bytes"]))
        if protocol.digest(input_path) != spec["input"]["tensor_sha256"]:
            raise ValueError("selected input changed during diagnostic")
        report["completed"] = True
    except Exception as exc:
        report["failure"] = {"type": type(exc).__module__ + "." + type(exc).__qualname__,
                             "message": str(exc)}
    finally:
        boundary = support.source_boundary(out)
        support.write_json(Path(out) / "source_boundary.json", boundary)
        report["source_unchanged"] = boundary["unchanged"]
        if not boundary["unchanged"]:
            report["completed"] = False
        support.write_json(Path(out) / "report.json", report)
        evidence.seal(out)
    print({"capture": str(out), "completed": report["completed"], "failure": report["failure"],
           "source_unchanged": report["source_unchanged"]})
    return 0 if report["completed"] and report["source_unchanged"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["prepare", "components", "audit"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--spec", type=Path)
    args = parser.parse_args()
    if args.role == "prepare":
        if args.capture is None:
            parser.error("prepare requires --capture")
        spec = protocol.make_spec(args.capture)
        selected_input(spec)
        args.out.mkdir(parents=True, exist_ok=False)
        support.write_json(args.out / "spec.json", spec)
        evidence.seal(args.out)
        return 0
    if args.role == "audit":
        if args.capture is None:
            parser.error("audit requires --capture")
        from .reduce import evaluate
        support.snapshot(args.out, extra=[Path(__file__), Path(__file__).with_name("reduce.py")])
        try:
            result = evaluate(args.capture)
        except Exception as exc:
            result = {"accepted": False, "failure_type": type(exc).__module__ + "." + type(exc).__qualname__,
                      "failure": str(exc), "capture": str(args.capture.resolve())}
        boundary = support.source_boundary(args.out)
        support.write_json(args.out / "source_boundary.json", boundary)
        if not boundary["unchanged"]:
            result.update(accepted=False, source_changed_during_audit=True)
        support.write_json(args.out / "reduction.json", result)
        evidence.seal(args.out)
        print(result)
        return 0 if result.get("accepted") is True else 1
    if args.spec is None:
        parser.error("components requires --spec")
    return acquire(protocol.validate(support.read_json(args.spec)), args.out)


if __name__ == "__main__":
    raise SystemExit(main())
