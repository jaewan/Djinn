"""Source-frozen external worker launcher for cross-host qualification."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import psutil

from OSDI_Evaluation.shared_tensor.pressure import physical_pressure, usable_bytes
from OSDI_Evaluation.shared_tensor.memory_observer import observe_process_memory
from OSDI_Evaluation.shared_tensor.run import (
    freeze_source, network_snapshot, source_manifest_sha256,
    worker_contract_sha256,
)


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def listener_owned_by(process, host, port):
    """A TCP response alone does not identify our launched supervisor."""
    if process.poll() is not None:
        return False
    try:
        return any(connection.status == psutil.CONN_LISTEN
                   and connection.laddr.port == port
                   and connection.laddr.ip == host
                   for connection in psutil.Process(process.pid).net_connections(kind="tcp"))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def negotiated_profile(host, port, timeout):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.frontend.core.remote_tensor_rpc import _exchange
    from djinn.wire.transport.protocol import MessageType

    reply, _, _ = _exchange(
        f"{host}:{port}", SecureSerializer.serialize_request({}), timeout,
        max_response=4 * 1024**2, message_type=MessageType.GET_CAPABILITIES)
    manifest = reply.get("deployment_profile", {})
    if reply.get("status") != "success" or manifest.get("name") != "managed-tensor-v1":
        raise RuntimeError("owned listener did not negotiate managed-tensor-v1")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--session-bytes", type=positive, default=16 * 1024**2)
    parser.add_argument("--worker-bytes", type=positive, default=64 * 1024**2)
    parser.add_argument("--host-bytes", type=positive, default=64 * 1024**2)
    parser.add_argument("--lease-seconds", type=float, default=30.0)
    parser.add_argument("--lease-monitor-seconds", type=float, default=5.0)
    parser.add_argument("--lazy-vmu-text", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--gpu-budget-mib", type=int, default=0)
    parser.add_argument("--gpu-reserve-mib", type=int, default=64)
    args = parser.parse_args()
    if (not 0 < args.port < 65536 or args.lease_seconds <= 0
            or args.lease_monitor_seconds <= 0):
        parser.error("port and lease must be positive and valid")
    if args.gpu_budget_mib:
        try:
            usable_bytes(args.gpu_budget_mib, args.gpu_reserve_mib)
        except ValueError as error:
            parser.error(str(error))

    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    hashes = freeze_source(root, output)
    manifest_sha256 = source_manifest_sha256(output)
    contract_config = dict(
        deployment_profile="managed-tensor-v1",
        device=f"cuda:{args.gpu}", session_bytes=args.session_bytes,
        worker_bytes=args.worker_bytes,
        host_bytes=args.host_bytes, gpu_budget_mib=args.gpu_budget_mib,
        gpu_reserve_mib=args.gpu_reserve_mib,
        lazy_vmu_text=args.lazy_vmu_text, profile=args.profile,
        lease_seconds=args.lease_seconds,
        lease_monitor_seconds=args.lease_monitor_seconds,
    )
    contract_sha256 = worker_contract_sha256(contract_config)
    marker = str(output)
    env = dict(
        os.environ,
        DJINN_REMOTE_TENSOR="1",
        DJINN_REQUEST_LIFETIME_V1="1",
        DJINN_SERIALIZE_GPU_EXECUTION="1",
        DJINN_REMOTE_TENSOR_DIAGNOSTICS="0",
        DJINN_REMOTE_TENSOR_MAX_BYTES=str(args.session_bytes),
        DJINN_REMOTE_TENSOR_WORKER_BYTES=str(args.worker_bytes),
        DJINN_REMOTE_TENSOR_HOST_BYTES=str(args.host_bytes),
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(args.host_bytes),
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS=str(args.lease_seconds),
        DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS=str(args.lease_monitor_seconds),
        GENIE_VMU_TEXT_CAP_GB="0.25",
        DJINN_OWNED_QUALIFICATION=marker,
        PYTHONPATH=str(root),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if args.lazy_vmu_text:
        env["GENIE_VMU_LAZY_TEXT_BACKING"] = "true"
    if args.gpu_budget_mib:
        env.update(DJINN_HBM_SAFETY_MARGIN_BYTES="0",
                   GENIE_VMU_MIN_VIABLE_GB="0.25",
                   GENIE_VMU_SAFETY_MARGIN_GB="0")
    if args.profile:
        env["DJINN_REMOTE_TENSOR_PROFILE_DIR"] = str((output / "profile").resolve())
    command = [
        sys.executable, "-B", "-m", "djinn.server.server_main",
        "--host", args.host, "--port", str(args.port), "--gpu", str(args.gpu),
        "--profile", "managed-tensor-v1",
    ]
    selected = {key: value for key, value in env.items()
                if key.startswith(("DJINN_", "GENIE_", "CUDA_", "PYTORCH_"))}
    (output / "worker_config.json").write_text(json.dumps(dict(
        command=command, environment=selected, host=args.host, port=args.port,
        hostname=socket.gethostname(), fqdn=socket.getfqdn(),
        source_manifest_sha256=manifest_sha256,
        contract=contract_config, contract_sha256=contract_sha256,
        started_unix_s=time.time(), python=sys.version, executable=sys.executable,
    ), indent=2) + "\n")
    (output / "network.json").write_text(json.dumps(network_snapshot(), indent=2) + "\n")
    log = (output / "worker.log").open("w")
    stack = ExitStack()
    process = None
    stopping = False

    def stop(_signum=None, _frame=None):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, stop)
    status = dict(ready=False, source_unchanged=False, returncode=None)
    try:
        stack.enter_context(physical_pressure(
            output, args.gpu_budget_mib, args.gpu_reserve_mib, gpu=args.gpu
        ))
        process = subprocess.Popen(
            command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        stack.enter_context(observe_process_memory(
            output / "rss.json", process.pid, descendants=True
        ))
        probe_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
        deadline = time.monotonic() + 90
        while process.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("external worker startup")
            try:
                with socket.create_connection((probe_host, args.port), timeout=.2):
                    if listener_owned_by(process, args.host, args.port):
                        status["deployment_profile"] = negotiated_profile(
                            probe_host, args.port, min(5, deadline - time.monotonic()))
                        status["ready"] = True
                        status["listener_supervisor_pid"] = process.pid
                        break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("external worker startup")
                time.sleep(.1)
        if not status["ready"]:
            raise RuntimeError("external worker exited during startup")
        print(json.dumps(dict(status="ready", host=args.host, port=args.port,
                              deployment_profile="managed-tensor-v1",
                              source_manifest_sha256=manifest_sha256,
                              contract_sha256=contract_sha256,
                              output=str(output))), flush=True)
        try:
            status["returncode"] = process.wait()
        except KeyboardInterrupt:
            status["interrupted"] = True
            stop()
    finally:
        stop()
        if process is not None:
            try:
                status["returncode"] = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                status["returncode"] = process.wait(timeout=5)
        stack.close()
        log.close()
        status["source_unchanged"] = all(
            (root / name).exists()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
            for name, digest in hashes.items()
        )
        status["finished_unix_s"] = time.time()
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
