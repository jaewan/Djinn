"""External fixed-program native TCP control for the sharing experiment."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import signal
import socket
import sys
import time

from OSDI_Evaluation.shared_tensor.run import (
    central, central_contract_sha256, freeze_source, network_snapshot,
    source_manifest_sha256,
)
from OSDI_Evaluation.shared_tensor.pressure import physical_pressure, usable_bytes
from OSDI_Evaluation.shared_tensor.memory_observer import observe_process_memory


class EventSink:
    def __init__(self, output):
        self.path = output / "service_events.jsonl"

    def send(self, value):
        with self.path.open("a") as stream:
            stream.write(json.dumps(value) + "\n")


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--clients", type=positive, required=True)
    parser.add_argument("--size", type=positive, required=True)
    parser.add_argument("--kind", choices=["elementwise", "inplace_add", "mm"],
                        required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--host-bytes", type=positive, default=64 * 1024**2)
    parser.add_argument("--private-weights", action="store_true")
    parser.add_argument("--matched-onboarding", action="store_true")
    parser.add_argument("--shared-capability-onboarding", action="store_true")
    parser.add_argument("--gpu-budget-mib", type=int, default=0)
    parser.add_argument("--gpu-reserve-mib", type=int, default=64)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("port must be valid")
    if args.shared_capability_onboarding and (
            not args.matched_onboarding or args.private_weights):
        parser.error("shared capability onboarding requires matched shared weights")
    if args.gpu_budget_mib:
        if args.device == "cpu":
            parser.error("physical GPU pressure requires CUDA")
        try:
            usable_bytes(args.gpu_budget_mib, args.gpu_reserve_mib)
        except ValueError as error:
            parser.error(str(error))

    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    hashes = freeze_source(root, output)
    manifest = source_manifest_sha256(output)
    config = dict(clients=args.clients, size=args.size, kind=args.kind,
                  device=args.device, host_bytes=args.host_bytes,
                  private_weights=args.private_weights,
                  matched_onboarding=args.matched_onboarding,
                  shared_capability_onboarding=args.shared_capability_onboarding,
                  gpu_budget_mib=args.gpu_budget_mib,
                  gpu_reserve_mib=args.gpu_reserve_mib)
    contract = central_contract_sha256(config)
    (output / "server_config.json").write_text(json.dumps(dict(
        config=config, host=args.host, port=args.port, hostname=socket.gethostname(),
        fqdn=socket.getfqdn(), source_manifest_sha256=manifest,
        contract_sha256=contract, started_unix_s=time.time(), python=sys.version,
        executable=sys.executable,
    ), indent=2) + "\n")
    (output / "network.json").write_text(json.dumps(network_snapshot(), indent=2) + "\n")

    stack = ExitStack()
    listener = None
    connections = []
    stopping = False

    def stop(_signum=None, _frame=None):
        nonlocal stopping
        stopping = True
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        for connection in connections:
            try:
                connection.close()
            except OSError:
                pass

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, stop)
    status = dict(ready=False, completed=False, source_unchanged=False)
    try:
        stack.enter_context(physical_pressure(
            output, args.gpu_budget_mib, args.gpu_reserve_mib, gpu=0
        ))
        # The central executor runs in this process. Exclude the pressure
        # fixture child so the common GPU ballast is not misreported as service RSS.
        stack.enter_context(observe_process_memory(
            output / "rss.json", os.getpid(), descendants=False
        ))
        # The default multiprocessing Listener backlog is one.  A burst of
        # independent cross-host clients can then remain queued during the
        # authenticated accept handshake even though the declared cohort is
        # fully supported.  Size admission to the exact fixed cohort.
        listener = Listener((args.host, args.port), backlog=args.clients,
                            authkey=b"djinn-evaluation-v1")
        status["ready"] = True
        print(json.dumps(dict(status="ready", host=args.host, port=args.port,
                              source_manifest_sha256=manifest,
                              contract_sha256=contract, output=str(output))), flush=True)
        while len(connections) < args.clients and not stopping:
            connections.append(listener.accept())
        if not stopping:
            central(connections, config, EventSink(output))
            status["completed"] = True
    except (KeyboardInterrupt, EOFError, OSError):
        if not stopping:
            raise
        status["interrupted"] = True
    finally:
        stop()
        stack.close()
        status["source_unchanged"] = all(
            (root / name).exists()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
            for name, digest in hashes.items()
        )
        status["finished_unix_s"] = time.time()
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
