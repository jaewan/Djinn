#!/usr/bin/env python3
"""Prospective loopback harness for binary transport protocol v1.2.

This file produces raw paired-process records only.  It deliberately computes
no cross-arm median, threshold, decision, or paper claim.  The campaign must be
reviewed and committed before ``run`` or ``campaign`` is invoked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil
import torch

from djinn.server.guarded_capsule_binary_rpc import (
    GuardedCapsuleBinaryRPCClient,
    GuardedCapsuleBinaryRPCServer,
)
from djinn.server.guarded_capsule_rpc import (
    GuardedCapsuleRPCClient,
    GuardedCapsuleRPCServer,
    _bundle_tree,
)


PROTOCOL_COMMIT = "985c202d751e9296cd71d9ed9e6e6c10ccdd3713"
PAYLOAD_SIZES = (1024, 1024**2, 16 * 1024**2, 64 * 1024**2)
MIN_PROCESS_RUNS = 5
MIN_MEASURED_TRANSFERS = 20
DEFAULT_WARMUPS = 3
ARMS = ("binary", "json_base64")
PHASE_TIMINGS = (
    "encode_ns", "send_ns", "receive_ns", "parse_ns", "validation_ns",
    "h2d_or_d2d_ns", "execution_ns", "output_snapshot_ns", "d2h_ns",
    "client_rebuild_ns",
)


@dataclass(frozen=True)
class _EchoReceipt:
    request_id: str
    replayed: bool = False
    evidence_class: str = "SYNCHRONOUS_READ_ONLY_NO_RETENTION"


class ReadOnlyEchoCapsule:
    """Identical non-retaining capsule used by both transport arms.

    Every request is fresh in the timed campaign.  The body is read-only and
    stores neither request IDs, receipts, tensor handles nor outputs.  Production
    retry semantics are tested outside this microbenchmark.
    """

    program_digest = "binary-v1.2-read-only-echo"
    runtime_digest = "cpu-codec-loopback"
    device = torch.device("cpu")

    def execute(self, *inputs, request_id: str):
        return inputs, _EchoReceipt(request_id=request_id)


def validate_run_config(
    *, payload_bytes: int, run_index: int, warmups: int, transfers: int,
) -> None:
    if payload_bytes not in PAYLOAD_SIZES:
        raise ValueError(f"payload size must be one of {PAYLOAD_SIZES}")
    if run_index < 0:
        raise ValueError("run_index must be non-negative")
    if warmups < 1:
        raise ValueError("at least one warm-up is required")
    if transfers < MIN_MEASURED_TRANSFERS:
        raise ValueError(
            f"protocol requires at least {MIN_MEASURED_TRANSFERS} transfers"
        )


def paired_arm_order(run_index: int) -> tuple[str, str]:
    return ARMS if run_index % 2 == 0 else tuple(reversed(ARMS))


def _request_id(run_index: int, transfer_index: int) -> str:
    return f"run-{run_index:04d}-transfer-{transfer_index:04d}"


def _payload_graph(payload_bytes: int, fill: int) -> tuple[torch.Tensor, torch.Tensor]:
    base = torch.full((payload_bytes,), fill % 251, dtype=torch.uint8)
    # A non-contiguous, nonzero-offset view makes the alias/layout oracle
    # load-bearing while unique raw storage remains exactly payload_bytes.
    return base, base[1::2]


def _tensor_bytes_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().to("cpu")
    if not value.is_contiguous():
        value = value.contiguous()
    return hashlib.sha256(memoryview(value.numpy())).hexdigest()


def graph_fingerprint(value: Sequence[torch.Tensor]) -> dict[str, Any]:
    storage_indices: dict[int, int] = {}
    entries = []
    for tensor in value:
        storage_key = int(tensor.untyped_storage()._cdata)
        if storage_key not in storage_indices:
            storage_indices[storage_key] = len(storage_indices)
        entries.append({
            "alias_group": storage_indices[storage_key],
            "device": str(tensor.device),
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "value_sha256": _tensor_bytes_digest(tensor),
        })
    return {"storage_count": len(storage_indices), "tensors": entries}


def unavailable_phase_timings() -> dict[str, str]:
    return {name: "UNAVAILABLE" for name in PHASE_TIMINGS}


def _continuation_prefixes(arm: str) -> tuple[str, str]:
    if arm == "binary":
        return "binary-input-", "binary-output-"
    if arm == "json_base64":
        return "rpc-input-", "rpc-output-"
    raise ValueError(f"unknown arm {arm!r}")


def direction_denominators(
    *, arm: str, request_id: str, graph: Sequence[torch.Tensor],
) -> dict[str, int]:
    input_prefix, output_prefix = _continuation_prefixes(arm)
    _, request_manifest, request_payload = _bundle_tree(
        tuple(graph), continuation_id=input_prefix + request_id,
    )
    # ReadOnlyEchoCapsule returns the input tuple unchanged.
    _, reply_manifest, reply_payload = _bundle_tree(
        tuple(graph), continuation_id=output_prefix + request_id,
    )
    request_raw = len(request_payload or b"")
    reply_raw = len(reply_payload or b"")
    request_manifest_bytes = len(request_manifest or b"")
    reply_manifest_bytes = len(reply_manifest or b"")
    return {
        "request_raw_tensor_bytes": request_raw,
        "request_manifest_bytes": request_manifest_bytes,
        "request_denominator_bytes": request_raw + request_manifest_bytes,
        "reply_raw_tensor_bytes": reply_raw,
        "reply_manifest_bytes": reply_manifest_bytes,
        "reply_denominator_bytes": reply_raw + reply_manifest_bytes,
        "combined_denominator_bytes": (
            request_raw + request_manifest_bytes + reply_raw + reply_manifest_bytes
        ),
    }


def validate_arm_record(record: Mapping[str, Any], *, expected_transfers: int) -> None:
    samples = record.get("samples")
    if not isinstance(samples, list) or len(samples) != expected_transfers:
        raise ValueError("arm record has the wrong measured-transfer count")
    ids = [sample.get("request_id") for sample in samples]
    if len(set(ids)) != len(ids) or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("measured request IDs must be fresh and non-empty")
    for sample in samples:
        if sample.get("correct") is not True or sample.get("receipt_replayed") is not False:
            raise ValueError("sample failed correctness or entered replay")
        request = sample.get("request")
        reply = sample.get("reply")
        combined = sample.get("combined")
        if not all(isinstance(item, Mapping) for item in (request, reply, combined)):
            raise ValueError("sample lacks directional wire accounting")
        if combined["framed_bytes"] != request["framed_bytes"] + reply["framed_bytes"]:
            raise ValueError("combined framed bytes do not sum both directions")
        if combined["denominator_bytes"] != (
            request["denominator_bytes"] + reply["denominator_bytes"]
        ):
            raise ValueError("combined denominator does not sum both directions")


def _proc_hwm_bytes(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, PermissionError):
        return None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return None


def _listener_closed(address: tuple[str, int]) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.25)
        return probe.connect_ex(address) != 0


def _server_mode(arm: str, port: int) -> int:
    if torch.cuda.is_available():
        raise RuntimeError("codec server must run with CUDA hidden")
    capsule = ReadOnlyEchoCapsule()
    server_class = (
        GuardedCapsuleBinaryRPCServer if arm == "binary" else GuardedCapsuleRPCServer
    )
    server = server_class({"echo": capsule}, port=port)
    stopped = threading.Event()
    signal_wakeup = threading.Event()
    start_measurement = threading.Event()
    stop_measurement = threading.Event()
    measurement_cpu_start: int | None = None
    measurement_cpu_ns: int | None = None
    measurement_rss_before: int | None = None
    measurement_rss_after: int | None = None
    process_uuid = str(uuid.uuid4())
    thread_count_before = threading.active_count()

    def stop(_signum, _frame):
        stopped.set()
        signal_wakeup.set()

    def start_cpu(_signum, _frame):
        start_measurement.set()
        signal_wakeup.set()

    def stop_cpu(_signum, _frame):
        stop_measurement.set()
        signal_wakeup.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGUSR1, start_cpu)
    signal.signal(signal.SIGUSR2, stop_cpu)
    server.start()
    print(json.dumps({
        "address": list(server.address), "arm": arm, "pid": os.getpid(),
        "process_uuid": process_uuid, "ready": True,
    }, sort_keys=True), flush=True)
    while not stopped.is_set():
        signal_wakeup.wait()
        signal_wakeup.clear()
        if start_measurement.is_set():
            if measurement_cpu_start is not None:
                raise RuntimeError("server measurement CPU window started twice")
            measurement_rss_before = psutil.Process().memory_info().rss
            measurement_cpu_start = time.process_time_ns()
            start_measurement.clear()
            print(json.dumps({
                "arm": arm, "measurement_started": True,
            }, sort_keys=True), flush=True)
        if stop_measurement.is_set():
            if measurement_cpu_start is None or measurement_cpu_ns is not None:
                raise RuntimeError("server measurement CPU window stop is invalid")
            measurement_cpu_ns = time.process_time_ns() - measurement_cpu_start
            measurement_rss_after = psutil.Process().memory_info().rss
            stop_measurement.clear()
            print(json.dumps({
                "arm": arm, "measurement_process_cpu_ns": measurement_cpu_ns,
                "measurement_rss_after_bytes": measurement_rss_after,
                "measurement_rss_before_bytes": measurement_rss_before,
                "measurement_stopped": True,
            }, sort_keys=True), flush=True)
    server.close()
    print(json.dumps({
        "active_connections_after_close": server.active_connections,
        "arm": arm, "inflight_raw_bytes_after_close": server.inflight_raw_bytes,
        "measurement_process_cpu_ns": measurement_cpu_ns,
        "measurement_rss_after_bytes": measurement_rss_after,
        "measurement_rss_before_bytes": measurement_rss_before,
        "process_uuid": process_uuid,
        "process_high_water_rss_bytes": _proc_hwm_bytes(os.getpid()),
        "thread_count_before": thread_count_before,
        "thread_count_after_close": threading.active_count(),
    }, sort_keys=True), flush=True)
    return 0


def _make_client(arm: str, host: str, port: int):
    client_class = (
        GuardedCapsuleBinaryRPCClient if arm == "binary" else GuardedCapsuleRPCClient
    )
    return client_class(host, port, persistent=True, timeout=120)


def _client_mode(
    *, arm: str, host: str, port: int, payload_bytes: int, run_index: int,
    warmups: int, transfers: int, server_pid: int,
) -> int:
    validate_run_config(
        payload_bytes=payload_bytes, run_index=run_index,
        warmups=warmups, transfers=transfers,
    )
    if torch.cuda.is_available():
        raise RuntimeError("codec client must run with CUDA hidden")
    graph = _payload_graph(payload_bytes, fill=run_index)
    expected = graph_fingerprint(graph)
    representative_id = _request_id(run_index, 0)
    denominators = direction_denominators(
        arm=arm, request_id=representative_id, graph=graph,
    )
    samples = []
    seen_ids: set[str] = set()
    thread_count_before = threading.active_count()
    rss_before: int | None = None
    process_uuid = str(uuid.uuid4())
    with _make_client(arm, host, port) as client:
        for index in range(warmups):
            output, receipt = client.execute(
                "echo", graph, request_id=f"warmup-{run_index:04d}-{index:04d}",
            )
            if graph_fingerprint(output) != expected or receipt.get("replayed") is not False:
                raise RuntimeError("warm-up failed correctness or entered replay")
        rss_before = psutil.Process().memory_info().rss
        print(json.dumps({
            "arm": arm, "pid": os.getpid(), "warmup_complete": True,
        }, sort_keys=True), flush=True)
        if sys.stdin.readline().strip() != "MEASURE":
            raise RuntimeError("measurement release token missing")

        block_cpu_start = time.process_time_ns()
        for index in range(transfers):
            request_id = _request_id(run_index, index)
            if request_id in seen_ids:
                raise RuntimeError("measurement attempted to reuse a request ID")
            seen_ids.add(request_id)
            request_before = client.wire_request_bytes
            reply_before = client.wire_reply_bytes
            execute_cpu_start = time.process_time_ns()
            wall_start = time.perf_counter_ns()
            output, receipt = client.execute("echo", graph, request_id=request_id)
            wall_ns = time.perf_counter_ns() - wall_start
            execute_cpu_ns = time.process_time_ns() - execute_cpu_start
            if index == transfers - 1:
                # Close the server CPU window directly, immediately after the
                # final response and before this process runs the correctness
                # oracle, serialises its record, or closes its connection.
                os.kill(server_pid, signal.SIGUSR2)
                print(json.dumps({
                    "arm": arm, "measurement_transport_complete": True,
                }, sort_keys=True), flush=True)
                if sys.stdin.readline().strip() != "FINALIZE":
                    raise RuntimeError("finalization release token missing")
            actual = graph_fingerprint(output)
            request_framed = client.wire_request_bytes - request_before
            reply_framed = client.wire_reply_bytes - reply_before
            request_record = {
                "denominator_bytes": denominators["request_denominator_bytes"],
                "framed_bytes": request_framed,
                "manifest_bytes": denominators["request_manifest_bytes"],
                "raw_tensor_bytes": denominators["request_raw_tensor_bytes"],
            }
            reply_record = {
                "denominator_bytes": denominators["reply_denominator_bytes"],
                "framed_bytes": reply_framed,
                "manifest_bytes": denominators["reply_manifest_bytes"],
                "raw_tensor_bytes": denominators["reply_raw_tensor_bytes"],
            }
            samples.append({
                "combined": {
                    "denominator_bytes": denominators["combined_denominator_bytes"],
                    "framed_bytes": request_framed + reply_framed,
                },
                "correct": actual == expected,
                "execute_interval_process_cpu_ns": execute_cpu_ns,
                "internal_phase_timings": unavailable_phase_timings(),
                "reply": reply_record,
                "receipt_replayed": bool(receipt.get("replayed")),
                "request": request_record,
                "request_id": request_id,
                "wall_latency_ns": wall_ns,
            })
        block_cpu_ns = time.process_time_ns() - block_cpu_start
        execute_cpu_ns_sum = sum(
            int(sample["execute_interval_process_cpu_ns"]) for sample in samples
        )
        connection_count = client.connection_count
    record = {
        "arm": arm,
        "client_block_process_cpu_ns": block_cpu_ns,
        "client_execute_process_cpu_ns": execute_cpu_ns_sum,
        "client_connection_count": connection_count,
        "client_pid": os.getpid(),
        "client_process_uuid": process_uuid,
        "cuda_metrics": {
            "allocated_bytes": 0, "basis": "CPU_CODEC_RUN_CUDA_HIDDEN",
            "reserved_bytes": 0,
        },
        "payload_bytes": payload_bytes,
        "pinned_host_bytes": 0,
        "pinned_host_bytes_basis": "CPU_CODEC_RUN_NO_PINNED_ALLOCATION",
        "process_high_water_rss_bytes": _proc_hwm_bytes(os.getpid()),
        "rss_before_measured_bytes": rss_before,
        "rss_after_measured_bytes": psutil.Process().memory_info().rss,
        "run_index": run_index,
        "samples": samples,
        "thread_count_before": thread_count_before,
        "thread_count_after": threading.active_count(),
        "unavailable_network_metrics": [
            "tcp_ip_bytes", "retransmission_bytes", "kernel_stack_bytes",
        ],
    }
    validate_arm_record(record, expected_transfers=transfers)
    print(json.dumps({"arm_record": record}, sort_keys=True), flush=True)
    return 0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_json_line(process: subprocess.Popen[str], key: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    assert process.stdout is not None
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], 0.1)
        if ready:
            line = process.stdout.readline()
            if line:
                value = json.loads(line)
                if key in value:
                    return value
        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr else ""
            raise RuntimeError(f"process exited before {key}: {stderr}")
    raise TimeoutError(f"timed out waiting for {key}")


def _run_one_arm(
    *, arm: str, payload_bytes: int, run_index: int, warmups: int, transfers: int,
) -> dict[str, Any]:
    port = _free_port()
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONPATH"] = str(ROOT)
    script = str(Path(__file__).resolve())
    server = subprocess.Popen(
        [sys.executable, script, "server", "--arm", arm, "--port", str(port)],
        cwd=ROOT, env=environment, text=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    client = None
    try:
        ready = _read_json_line(server, "ready", timeout=30)
        client = subprocess.Popen(
            [sys.executable, script, "client", "--arm", arm,
             "--host", "127.0.0.1", "--port", str(port),
             "--payload-bytes", str(payload_bytes), "--run-index", str(run_index),
             "--warmups", str(warmups), "--transfers", str(transfers),
             "--server-pid", str(server.pid)],
            cwd=ROOT, env=environment, text=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        warm = _read_json_line(client, "warmup_complete", timeout=120)
        if warm.get("arm") != arm:
            raise RuntimeError("client warm-up arm mismatch")
        server.send_signal(signal.SIGUSR1)
        started = _read_json_line(server, "measurement_started", timeout=10)
        if started.get("arm") != arm:
            raise RuntimeError("server CPU start arm mismatch")
        assert client.stdin is not None
        client.stdin.write("MEASURE\n")
        client.stdin.flush()
        completed = _read_json_line(
            client, "measurement_transport_complete", timeout=600,
        )
        if completed.get("arm") != arm:
            raise RuntimeError("client measurement-complete arm mismatch")
        stopped = _read_json_line(server, "measurement_stopped", timeout=10)
        server_cpu_ns = int(stopped["measurement_process_cpu_ns"])
        client.stdin.write("FINALIZE\n")
        client.stdin.flush()
        client_record = _read_json_line(client, "arm_record", timeout=120)["arm_record"]
        client.wait(timeout=10)
        if client.returncode:
            raise RuntimeError(client.stderr.read() if client.stderr else "client failed")
        server_hwm = _proc_hwm_bytes(server.pid)
        server.terminate()
        shutdown = _read_json_line(
            server, "active_connections_after_close", timeout=30,
        )
        server.wait(timeout=10)
        address = (str(ready["address"][0]), int(ready["address"][1]))
        record = {
            **client_record,
            "client_server_pids_distinct": client_record["client_pid"] != ready["pid"],
            "client_server_uuids_distinct": (
                client_record["client_process_uuid"] != ready["process_uuid"]
            ),
            "endpoint_process_cpu_ns": {
                # Primary client CPU ends before graph_fingerprint. The whole
                # block timer remains disclosed as an oracle-inclusive secondary.
                "client": client_record["client_execute_process_cpu_ns"],
                "server": server_cpu_ns,
                "summed": (
                    client_record["client_execute_process_cpu_ns"]
                    + server_cpu_ns
                ),
            },
            "listener_closed_after_stop": _listener_closed(address),
            "server_pid": ready["pid"],
            "server_process_uuid": ready["process_uuid"],
            "server_process_high_water_rss_bytes": server_hwm,
            "server_shutdown": shutdown,
        }
        validate_arm_record(record, expected_transfers=transfers)
        return record
    finally:
        if client is not None and client.poll() is None:
            client.kill()
            client.wait(timeout=5)
        if server.poll() is None:
            server.kill()
            server.wait(timeout=5)


def _run_mode(args) -> int:
    validate_run_config(
        payload_bytes=args.payload_bytes, run_index=args.run_index,
        warmups=args.warmups, transfers=args.transfers,
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing raw record {args.output}")
    run_uuid = str(uuid.uuid4())
    order = paired_arm_order(args.run_index)
    arms = [
        _run_one_arm(
            arm=arm, payload_bytes=args.payload_bytes, run_index=args.run_index,
            warmups=args.warmups, transfers=args.transfers,
        )
        for arm in order
    ]
    report = {
        "arm_order": list(order),
        "arms": arms,
        "environment": {
            "placement": "SEPARATE_FRESH_PROCESSES_LOOPBACK",
            "python": sys.version,
            "torch": torch.__version__,
        },
        "interpretation": "RAW_PROSPECTIVE_RECORD_NO_COMPARATIVE_VERDICT",
        "payload_bytes": args.payload_bytes,
        "protocol_commit": PROTOCOL_COMMIT,
        "provenance": {
            "hostname": platform.node(), "pid": os.getpid(),
            "python_executable": sys.executable,
        },
        "run_index": args.run_index,
        "run_uuid": run_uuid,
        "schema": "djinn.guarded-capsule-binary-transport/process-run-v1.2",
        "transfers": args.transfers,
        "warmups": args.warmups,
    }
    atomic_write_new(args.output, report)
    return 0


def atomic_write_new(path: Path, value: Mapping[str, Any]) -> None:
    """Publish one raw record atomically and never replace prior evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing raw record {path}")
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4()}")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link publication is atomic and refuses EEXIST in the kernel;
        # unlike exists()+replace it has no check/use overwrite race.
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _campaign_mode(args) -> int:
    if args.runs < MIN_PROCESS_RUNS:
        raise ValueError(f"campaign requires at least {MIN_PROCESS_RUNS} process runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    for payload_bytes in args.sizes:
        if payload_bytes not in PAYLOAD_SIZES:
            raise ValueError(f"unsupported campaign payload size {payload_bytes}")
        for run_index in range(args.runs):
            output = args.output_dir / f"raw_{payload_bytes}_run_{run_index:02d}.json"
            subprocess.run(
                [sys.executable, script, "run", "--payload-bytes", str(payload_bytes),
                 "--run-index", str(run_index), "--warmups", str(args.warmups),
                 "--transfers", str(args.transfers), "--output", str(output)],
                cwd=ROOT, check=True,
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("server")
    server.add_argument("--arm", choices=ARMS, required=True)
    server.add_argument("--port", type=int, required=True)
    client = sub.add_parser("client")
    client.add_argument("--arm", choices=ARMS, required=True)
    client.add_argument("--host", required=True)
    client.add_argument("--port", type=int, required=True)
    for child in (client,):
        child.add_argument("--payload-bytes", type=int, required=True)
        child.add_argument("--run-index", type=int, required=True)
        child.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
        child.add_argument("--transfers", type=int, default=MIN_MEASURED_TRANSFERS)
        child.add_argument("--server-pid", type=int, required=True)
    run = sub.add_parser("run")
    run.add_argument("--payload-bytes", type=int, required=True)
    run.add_argument("--run-index", type=int, required=True)
    run.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    run.add_argument("--transfers", type=int, default=MIN_MEASURED_TRANSFERS)
    run.add_argument("--output", type=Path, required=True)
    campaign = sub.add_parser("campaign")
    campaign.add_argument("--output-dir", type=Path, required=True)
    campaign.add_argument("--runs", type=int, default=MIN_PROCESS_RUNS)
    campaign.add_argument("--sizes", type=int, nargs="+", default=list(PAYLOAD_SIZES))
    campaign.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    campaign.add_argument("--transfers", type=int, default=MIN_MEASURED_TRANSFERS)
    args = parser.parse_args()
    if args.mode == "server":
        return _server_mode(args.arm, args.port)
    if args.mode == "client":
        return _client_mode(
            arm=args.arm, host=args.host, port=args.port,
            payload_bytes=args.payload_bytes, run_index=args.run_index,
            warmups=args.warmups, transfers=args.transfers,
            server_pid=args.server_pid,
        )
    if args.mode == "run":
        return _run_mode(args)
    return _campaign_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
