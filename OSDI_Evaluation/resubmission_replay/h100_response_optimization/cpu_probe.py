"""Two-round full-output CPU loopback controls; no model or GPU execution.

The sender is explicitly a component model of response production, not a Djinn
service. Coordinator framing/receipts and the response codec are real. The
bounded variant also calls the actual production response-writing helper.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from contextlib import contextmanager
import gc
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import struct
import sys
import time

from OSDI_Evaluation.resubmission_continuation import evidence
from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import (
    Recorder, component_tracing,
)
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import support
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.support import resource_row


VARIANTS = ("original", "digest_only", "bounded_response")
SHAPE = (1, 2048, 32000)
TENSOR_BYTES = math.prod(SHAPE) * 4
ROUNDS = ("warmup", "observed")
HOST_LIMIT_BYTES = 4 * 1024 ** 3
DEADLINE_SECONDS = 120
METRICS = {"duration_ms": 0.0}
MESSAGE_TYPE = 0x06
MAX_WRITES = 1024
SOURCE_NAMES = (
    "djinn/core/coordinator.py", "djinn/server/server.py",
    "djinn/core/model_execution_serializer.py", "djinn/core/dtype_registry.py",
    "djinn/wire/traffic_accounting.py",
)


def fixture(shape=SHAPE):
    """Deterministic CPU FP32 values; this fixture is not checkpoint logits."""
    import torch
    value = torch.arange(math.prod(shape), dtype=torch.int32, device="cpu")
    value.remainder_(65521).sub_(32760)
    return value.to(torch.float32).div_(128).reshape(shape)


def check_resources():
    row = resource_row()
    if (row["cuda_initialized"] is not False
            or not 0 < row["rss_bytes"] <= row["peak_rss_bytes"] <= HOST_LIMIT_BYTES):
        raise RuntimeError("CPU-only component process exceeded its 4 GiB RSS/HWM contract")
    return row


def _method_ast(path):
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "DjinnCoordinator"]
    if len(classes) != 1:
        raise ValueError("one DjinnCoordinator class is required")
    methods = [node for node in classes[0].body if isinstance(node, ast.AsyncFunctionDef)
               and node.name == "_send_tcp_request"]
    if len(methods) != 1 or methods[0].decorator_list:
        raise ValueError("one undecorated async TCP request method is required")
    return methods[0]


def _without_receipt_guards(node):
    class Guards(ast.NodeTransformer):
        count = 0

        def visit_If(self, item):
            self.generic_visit(item)
            names = {alias.name for child in item.body if isinstance(child, ast.ImportFrom)
                     and child.module == "djinn.wire.traffic_accounting"
                     for alias in child.names}
            if names == {"frame_payload_sha256", "record_application_frame"}:
                if (not isinstance(item.test, ast.BoolOp) or not isinstance(item.test.op, ast.And)
                        or len(item.test.values) != 2
                        or ast.dump(item.test.values[1]) != ast.dump(ast.parse(
                            'os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")', mode="eval").body)):
                    raise ValueError("receipt guard is not the exact opt-in condition")
                item.test = item.test.values[0]
                self.count += 1
            return item

    transform = Guards()
    result = transform.visit(node)
    if transform.count != 2:
        raise ValueError("exactly two receipt construction guards are required")
    return result


def coordinator_method(variant, original_repo):
    """Load only the old method body; never patch the production class/module."""
    import djinn.core.coordinator as module
    if variant not in VARIANTS:
        raise ValueError("unknown component variant")
    old_path = Path(original_repo).resolve(strict=True) / SOURCE_NAMES[0]
    new_path = Path(module.__file__).resolve(strict=True)
    old_method, new_method = _method_ast(old_path), _method_ast(new_path)
    if ast.dump(old_method) != ast.dump(_without_receipt_guards(new_method)):
        raise ValueError("coordinator control differs beyond the two receipt guards")
    if variant == "original":
        namespace = dict(module.__dict__)
        code = compile(ast.Module(body=[old_method], type_ignores=[]), str(old_path), "exec")
        exec(code, namespace)
        method = namespace["_send_tcp_request"]
    else:
        method = module.DjinnCoordinator._send_tcp_request
    identity = {
        "selected": "original_method_ast" if variant == "original" else "current_method",
        "original_file": str(old_path), "original_sha256": evidence.digest(old_path),
        "current_file": str(new_path), "current_sha256": evidence.digest(new_path),
        "only_two_receipt_guards_differ": True, "production_class_patched": False,
        "selected_code_filename": method.__code__.co_filename,
    }
    return method, identity


class ObservedWriter:
    """Bounded scalar counters; delegates the exact views to StreamWriter."""
    def __init__(self, writer):
        self.writer = writer
        self.writes = self.drains = self.bytes = self.max_write_bytes = self.peak_queue_bytes = 0
        self.write_ns = self.drain_ns = self.write_cpu_ns = self.drain_cpu_ns = 0
        self.first_write_started_ns = self.last_write_completed_ns = None

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def write(self, data):
        if self.writes >= MAX_WRITES:
            raise RuntimeError("component write counter exceeded its fixed bound")
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        if self.first_write_started_ns is None:
            self.first_write_started_ns = start
        self.writer.write(data)
        end = time.monotonic_ns()
        self.write_ns += end - start
        self.write_cpu_ns += time.process_time_ns() - cpu
        self.last_write_completed_ns = end
        self.writes += 1
        self.bytes += len(data)
        self.max_write_bytes = max(self.max_write_bytes, len(data))
        self.peak_queue_bytes = max(self.peak_queue_bytes, self.transport.get_write_buffer_size())

    async def drain(self):
        if self.drains >= MAX_WRITES + 4:
            raise RuntimeError("component drain counter exceeded its fixed bound")
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        await self.writer.drain()
        self.drain_ns += time.monotonic_ns() - start
        self.drain_cpu_ns += time.process_time_ns() - cpu
        self.drains += 1

    def report(self):
        return {key: value for key, value in vars(self).items() if key != "writer"}


async def modeled_legacy_send(writer, message_type, body, recorder):
    """Explicit historical outer-framing model, not the complete server path."""
    with recorder.span("modeled_outer_frame_copies", bytes=len(body)):
        combined = bytearray()
        combined.extend(bytes([message_type]))
        combined.extend(len(body).to_bytes(8, "big"))
        combined.extend(body)
        framed = bytes(combined)
    writer.write(framed)
    del framed
    await writer.drain()


async def send_body(variant, writer, body, recorder):
    if variant == "bounded_response":
        # The original-control worktree intentionally does not have this file.
        from djinn.wire.response_framing import write_bounded_response
        await write_bounded_response(writer, MESSAGE_TYPE, body)
    elif variant in {"original", "digest_only"}:
        await modeled_legacy_send(writer, MESSAGE_TYPE, body, recorder)
    else:
        raise ValueError("unknown component variant")


def exact_file_bytes(path, body):
    """Compare every received byte with the sender's saved immutable frame."""
    view = memoryview(body)
    offset = 0
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            if block != view[offset:offset + len(block)]:
                raise ValueError("received serialized body differs from sender bytes")
            digest.update(block)
            offset += len(block)
    if offset != len(body):
        raise ValueError("received serialized body length differs from sender bytes")
    return {"exact_equal": True, "compared_bytes": offset, "sha256": digest.hexdigest()}


def validate_output(value, expected, body, *, shape=SHAPE):
    """Validate complete values and owning reconstruction after timed return."""
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    if (not torch.is_tensor(value) or value.dtype != torch.float32 or value.device.type != "cpu"
            or tuple(value.shape) != tuple(shape) or not value.is_contiguous()
            or value.numel() * value.element_size() != math.prod(shape) * 4
            or not torch.equal(value, expected)):
        raise ValueError("complete CPU FP32 output geometry or values differ")
    # A second owning decode must be independent of the returned tensor and
    # the immutable wire bytes. No full output is reused as scratch storage.
    second, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(body)
    if (metrics != METRICS or status != "success" or message is not None
            or second.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
            or value.untyped_storage().data_ptr() == expected.untyped_storage().data_ptr()):
        raise ValueError("decoded output ownership/metadata differs")
    old = float(value.reshape(-1)[0])
    value.reshape(-1)[0] = old + 1.0
    independent = torch.equal(second, expected)
    value.reshape(-1)[0] = old
    if not independent or not torch.equal(value, expected):
        raise ValueError("output mutation leaked into another decode or reference")
    return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
            "bytes": value.numel() * value.element_size(), "complete_equal": True,
            "independent_owning_decode": True, "mutation_probe_restored": True}


def _save_bytes(path, body):
    with Path(path).open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())


async def _sender_async(variant, out, pipe, shape):
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    torch.set_num_threads(1)
    value = fixture(shape)
    input_sha256 = hashlib.sha256(memoryview(value.numpy()).cast("B")).hexdigest()
    ready = check_resources()
    recorder = Recorder("cpu-loopback-sender", max_events=4096)
    complete = asyncio.Event()
    rows = []
    failures = []
    active = False

    async def handle(reader, underlying_writer):
        nonlocal active
        if active or len(rows) >= len(ROUNDS):
            underlying_writer.close()
            await underlying_writer.wait_closed()
            failures.append("unexpected concurrent or extra connection")
            complete.set()
            return
        active = True
        name = ROUNDS[len(rows)]
        writer = ObservedWriter(underlying_writer)
        index = len(recorder.events)
        try:
            request_type = (await reader.readexactly(1))[0]
            request_length = struct.unpack(">Q", await reader.readexactly(8))[0]
            if request_type != MESSAGE_TYPE or request_length > 128:
                raise ValueError("unexpected bounded component request")
            if await reader.readexactly(request_length) != name.encode("ascii"):
                raise ValueError("component request round differs")
            cpu = time.process_time_ns()
            with recorder.span("sender_response", round_name=name):
                body = ModelExecutionSerializer.serialize_execute_response(value, METRICS, status="success")
                with recorder.span("outer_framing_and_send", bytes=len(body), round_name=name):
                    await send_body(variant, writer, body, recorder)
                underlying_writer.close()
                await underlying_writer.wait_closed()
            elapsed_cpu = time.process_time_ns() - cpu
            # No frame writes or validation hashes overlap the client's timing.
            if pipe.recv() != ("persist", name):
                raise ValueError("client completion/persistence handshake differs")
            file_name = name + "_sender_frame.bin"
            _save_bytes(Path(out) / file_name, body)
            row = {"name": name, "events": recorder.events[index:], "transport": writer.report(),
                   "sender_cpu_ns": elapsed_cpu, "frame_file": file_name,
                   "frame_bytes": len(body), "resources": check_resources(),
                   "client_timing_finished_before_evidence": True}
            if writer.bytes != len(body) + 9:
                raise ValueError("sender did not write exactly one complete frame")
            rows.append(row)
            pipe.send(("saved", row))
            del body
        except BaseException as exc:
            failures.append(type(exc).__name__ + ": " + str(exc))
            underlying_writer.close()
            try:
                await underlying_writer.wait_closed()
            except Exception:
                pass
            complete.set()
        finally:
            active = False
            if len(rows) == len(ROUNDS):
                complete.set()

    with component_tracing(recorder):
        server = await asyncio.start_server(handle, "127.0.0.1", 0, limit=65536)
        address = server.sockets[0].getsockname()
        pipe.send(("ready", {"address": f"{address[0]}:{address[1]}", "resources": ready,
                              "tensor_bytes": value.numel() * value.element_size(),
                              "input_sha256": input_sha256, "cpu_value_complete": True}))
        async with server:
            await asyncio.wait_for(complete.wait(), timeout=DEADLINE_SECONDS - 5)
    support.write_json(Path(out) / "sender_trace.json", {
        "events": recorder.events, "sources": recorder.sources, "restoration": recorder.restoration,
        "rows": rows, "failures": failures, "resources_final": check_resources(),
        "completed": len(rows) == len(ROUNDS) and not failures,
    })
    if failures:
        raise RuntimeError("; ".join(failures))
    pipe.send(("complete", {"rounds": len(rows), "resources": check_resources()}))


def _sender_entry(variant, out, pipe, shape):
    try:
        asyncio.run(_sender_async(variant, out, pipe, shape))
    except BaseException as exc:
        pipe.send(("failed", {"type": type(exc).__name__, "message": str(exc)}))
        raise
    finally:
        pipe.close()


def _receive(pipe, expected):
    kind, row = pipe.recv()
    if kind != expected:
        raise RuntimeError(f"expected sender {expected}, got {kind}: {row}")
    return row


async def _client_round(method, address, name, recorder):
    from djinn.core.coordinator import DjinnCoordinator
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    coordinator = object.__new__(DjinnCoordinator)
    cpu = time.process_time_ns()
    with recorder.span("loopback_roundtrip", round_name=name):
        with recorder.span("coordinator_request", round_name=name):
            message_type, body = await method(coordinator, address, MESSAGE_TYPE, name.encode("ascii"))
        value, metrics, status, message = ModelExecutionSerializer.deserialize_execute_response(body)
    cpu_ns = time.process_time_ns() - cpu
    if message_type != MESSAGE_TYPE or metrics != METRICS or status != "success" or message is not None:
        raise ValueError("component response metadata differs")
    return body, value, cpu_ns


@contextmanager
def deadline(seconds=DEADLINE_SECONDS):
    def expired(signum, frame):
        raise TimeoutError("CPU component variant exceeded its fixed deadline")
    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _validate_source_pair(original_repo):
    original_repo = Path(original_repo).resolve(strict=True)
    for name in SOURCE_NAMES[2:]:
        if evidence.digest(original_repo / name) != evidence.digest(support.REPO / name):
            raise ValueError("component codec/accounting body changed: " + name)
    return original_repo


def acquire(variant, out, original_repo):
    if variant not in VARIANTS:
        raise ValueError("unknown component variant")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode
            or os.environ.get("DJINN_TRAFFIC_RECEIPTS_PATH")):
        raise RuntimeError("fresh CPU-only -B invocation with disabled accounting is required")
    import torch
    torch.set_num_threads(1)
    before = check_resources()
    original_repo = _validate_source_pair(original_repo)
    method, method_identity = coordinator_method(variant, original_repo)
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    mem_available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
    free_disk = shutil.disk_usage(out.parent).free
    if mem_available < 2 * HOST_LIMIT_BYTES or free_disk < 4 * 1024 ** 3:
        raise RuntimeError("component requires 8 GiB available RAM and 4 GiB free artifact disk")
    support.snapshot(out, extra=[*Path(__file__).parent.glob("*.py"),
        *[original_repo / name for name in SOURCE_NAMES], Path(asyncio.streams.__file__),
        Path(sys.modules[Recorder.__module__].__file__)])
    report = {"schema": "h100-response-optimization-cpu-component/1", "variant": variant,
        "shape": list(SHAPE), "tensor_bytes": TENSOR_BYTES, "dtype": "torch.float32", "device": "cpu",
        "fixture": "arange_int32_remainder_65521_minus_32760_fp32_divide_128",
        "real_model_execution": False, "modeled_sender": True, "real_loopback_socket": True,
        "real_coordinator_method": True, "real_unchanged_codec": True,
        "production_bounded_sender_helper": variant == "bounded_response",
        "receipt_recording_enabled": False, "clean_service_timing": False,
        "host_limit_bytes_per_process": HOST_LIMIT_BYTES, "deadline_seconds": DEADLINE_SECONDS,
        "method": method_identity, "resources_before": before, "mem_available_before": mem_available,
        "disk_free_before": free_disk, "rounds": [], "completed": False, "failure": None}
    recorder = Recorder("cpu-loopback-client", max_events=4096)
    process = None
    parent_pipe = child_pipe = None
    try:
        with deadline():
            expected = fixture()
            report["input_sha256"] = hashlib.sha256(memoryview(expected.numpy()).cast("B")).hexdigest()
            context = multiprocessing.get_context("spawn")
            parent_pipe, child_pipe = context.Pipe(duplex=True)
            process = context.Process(target=_sender_entry, args=(variant, str(out), child_pipe, SHAPE), daemon=True)
            process.start()
            child_pipe.close()
            report["sender_pid"] = process.pid
            ready = _receive(parent_pipe, "ready")
            if (ready["tensor_bytes"] != TENSOR_BYTES or ready["input_sha256"] != report["input_sha256"]
                    or ready["cpu_value_complete"] is not True):
                raise ValueError("sender fixture geometry differs")
            report["sender_ready"] = ready
            with component_tracing(recorder):
                for name in ROUNDS:
                    gc.collect()
                    event_index = len(recorder.events)
                    body, value, cpu_ns = asyncio.run(_client_round(method, ready["address"], name, recorder))
                    timed_events = recorder.events[event_index:]
                    timing_finished_ns = time.monotonic_ns()
                    parent_pipe.send(("persist", name))
                    sender = _receive(parent_pipe, "saved")
                    if sender["name"] != name:
                        raise ValueError("sender persisted another round")
                    equality = exact_file_bytes(out / sender["frame_file"], body)
                    output = validate_output(value, expected, body)
                    output_file = name + "_output.pt"
                    with (out / output_file).open("xb") as stream:
                        torch.save(value, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    report["rounds"].append({"name": name, "events": timed_events,
                        "client_cpu_ns": cpu_ns, "sender": sender, "frame_equality": equality,
                        "output": output, "output_file": output_file, "resources_after": check_resources(),
                        "timing_finished_ns": timing_finished_ns,
                        "validation_and_persistence_finished_ns": time.monotonic_ns()})
                    del body, value
            report["sender_completion"] = _receive(parent_pipe, "complete")
            process.join(timeout=5)
            if process.is_alive() or process.exitcode != 0:
                raise RuntimeError("component sender did not exit cleanly")
            report["completed"] = len(report["rounds"]) == len(ROUNDS)
    except BaseException as exc:
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            report["own_sender_terminated_after_failure"] = True
        report["sender_exit_code"] = process.exitcode if process is not None else None
        for connection in (parent_pipe, child_pipe):
            if connection is not None:
                connection.close()
        support.write_json(out / "client_trace.json", {"events": recorder.events,
            "sources": recorder.sources, "restoration": recorder.restoration})
        try:
            report["resources_final"] = check_resources()
        except Exception as exc:
            # A resource rejection must leave a sealed failed capture too.
            report["resources_final"] = resource_row()
            report["completed"] = False
            report["resource_failure"] = {"type": type(exc).__name__, "message": str(exc)}
        boundary = support.source_boundary(out)
        support.write_json(out / "source_boundary.json", boundary)
        report["source_unchanged"] = boundary["unchanged"]
        report["completed"] = report["completed"] and boundary["unchanged"]
        support.write_json(out / "report.json", report)
        evidence.seal(out)
    print({"capture": str(out), "variant": variant, "completed": report["completed"],
           "failure": report["failure"]})
    return 0 if report["completed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-repo", type=Path, required=True)
    args = parser.parse_args()
    return acquire(args.variant, args.out, args.original_repo)


if __name__ == "__main__":
    raise SystemExit(main())
