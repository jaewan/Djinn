#!/usr/bin/env python3
"""Real separate-process TCP test with a CUDA-hidden CPU client."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch

from djinn.server.guarded_capsule_rpc import GuardedCapsuleRPCClient, GuardedCapsuleRPCServer
from djinn.server.guarded_compiled_capsule import GuardedCompiledReadOnlyCapsule

REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
INPUT_IDS = [[35, 73, 3732, 42985, 8850, 9485, 15884, 354, 319, 257, 6569, 44219, 13]]
ATTENTION_MASK = [[1] * 13]


class _CausalLMLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=False,
        )[0]


def _server(port: int) -> int:
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("server process cannot see CUDA")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "distilbert/distilgpt2", revision=REVISION, local_files_only=True,
        torch_dtype=torch.float16,
    ).to("cuda:0").eval()
    wrapper = _CausalLMLogits(model)
    examples = (
        torch.tensor(INPUT_IDS, dtype=torch.long, device="cuda:0"),
        torch.tensor(ATTENTION_MASK, dtype=torch.long, device="cuda:0"),
    )
    with torch.no_grad():
        native_output = wrapper(*examples).detach().to("cpu").contiguous()
    native_output_sha256 = hashlib.sha256(
        native_output.view(torch.uint8).numpy().tobytes()
    ).hexdigest()
    capsule = GuardedCompiledReadOnlyCapsule(
        module=wrapper, example_inputs=examples,
        certified_no_external_effects=True, carry_rng=True,
    )
    del wrapper, model
    torch.cuda.empty_cache()
    server = GuardedCapsuleRPCServer({"distilgpt2": capsule}, port=port)
    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    server.start()
    print(json.dumps({
        "ready": True, "pid": os.getpid(), "address": server.address,
        "cuda_device": torch.cuda.get_device_name(0),
        "program_digest": capsule.program_digest,
        "native_output_sha256": native_output_sha256,
    }, sort_keys=True), flush=True)
    try:
        while not stop:
            time.sleep(0.05)
    finally:
        server.close()
    return 0


def _client(port: int, request_id: str) -> int:
    if torch.cuda.is_available():
        raise RuntimeError("client must run with CUDA unavailable")
    inputs = (
        torch.tensor(INPUT_IDS, dtype=torch.long),
        torch.tensor(ATTENTION_MASK, dtype=torch.long),
    )
    with GuardedCapsuleRPCClient(
        "127.0.0.1", port, persistent=True, timeout=60,
    ) as client:
        description = client.describe()
        output, receipt = client.execute(
            "distilgpt2", inputs, request_id=request_id, output_device="cpu",
        )
        raw = output.contiguous().view(torch.uint8).numpy().tobytes()
        report = {
            "pid": os.getpid(), "gpu_free": not torch.cuda.is_available(),
            "torch": torch.__version__, "input_device": str(inputs[0].device),
            "output_device": str(output.device), "output_shape": list(output.shape),
            "output_finite": bool(torch.isfinite(output).all()),
            "output_sha256": hashlib.sha256(raw).hexdigest(),
            "receipt_replayed": bool(receipt["replayed"]),
            "evidence_class": receipt["evidence_class"],
            "program_digest": description["capsules"]["distilgpt2"]["program_digest"],
            "wire_request_bytes": client.wire_request_bytes,
            "wire_reply_bytes": client.wire_reply_bytes,
        }
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_ready(process: subprocess.Popen[str], timeout: float = 120) -> dict:
    deadline = time.monotonic() + timeout
    assert process.stdout is not None
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], 0.25)
        if ready:
            line = process.stdout.readline()
            if line:
                value = json.loads(line)
                if value.get("ready"):
                    return value
        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr else ""
            raise RuntimeError(f"server exited before readiness: {stderr}")
    raise TimeoutError("server readiness timed out")


def _orchestrate() -> int:
    root = Path(__file__).resolve().parents[1]
    port = _free_port()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    server = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "server", "--port", str(port)],
        cwd=root, env=environment, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    report = None
    try:
        server_report = _read_ready(server)
        # Use the matched dependency environment but hide CUDA before process
        # start. The older CPU-only venv cannot import the repository's server
        # package because it lacks psutil; changing its packages would destroy
        # its existing provenance.
        client_python = Path(sys.executable)
        client_environment = environment.copy()
        client_environment["CUDA_VISIBLE_DEVICES"] = ""
        clients = []
        for _ in range(2):
            completed = subprocess.run(
                [str(client_python), str(Path(__file__).resolve()), "client",
                 "--port", str(port), "--request-id", "process-replay"],
                cwd=root, env=client_environment, text=True,
                capture_output=True, timeout=120, check=False,
            )
            if completed.returncode:
                raise RuntimeError(
                    f"CPU client failed ({completed.returncode}): {completed.stderr}"
                )
            clients.append(json.loads(completed.stdout.strip().splitlines()[-1]))
        report = {
            "status": "SEPARATE_PROCESS_LOOPBACK_CORRECTNESS",
            "protocol_commit": "3bff293",
            "wire_format": "canonical JSON + base64 typed continuation; no pickle",
            "server": server_report, "clients": clients,
            "server_client_pids_distinct": all(
                client["pid"] != server_report["pid"] for client in clients
            ),
            "fresh_client_pids_distinct": clients[0]["pid"] != clients[1]["pid"],
            "all_clients_gpu_free": all(client["gpu_free"] for client in clients),
            "output_digest_equal": (
                clients[0]["output_sha256"] == clients[1]["output_sha256"]
            ),
            "outputs_match_native_reference": all(
                client["output_sha256"] == server_report["native_output_sha256"]
                for client in clients
            ),
            "first_executed_second_replayed": (
                not clients[0]["receipt_replayed"] and clients[1]["receipt_replayed"]
            ),
            "limitations": [
                "loopback TCP on one host; not a physical network result",
                "single registered read-only application and no concurrency",
                "application framing bytes exclude TCP/IP and retransmission",
            ],
        }
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
    if report is None:
        raise RuntimeError("process report was not constructed")
    with socket.socket() as probe:
        probe.settimeout(1)
        report["listener_closed_after_stop"] = (
            probe.connect_ex(("127.0.0.1", port)) != 0
        )
    gpu_processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    ).stdout.splitlines()
    report["server_absent_from_gpu_after_stop"] = str(
        report["server"]["pid"]
    ) not in {line.strip() for line in gpu_processes}
    report["overall_pass"] = all((
        report["server_client_pids_distinct"],
        report["fresh_client_pids_distinct"],
        report["all_clients_gpu_free"], report["output_digest_equal"],
        report["outputs_match_native_reference"],
        report["first_executed_second_replayed"],
        report["listener_closed_after_stop"],
        report["server_absent_from_gpu_after_stop"],
        all(client["output_finite"] for client in report["clients"]),
        all(client["output_device"] == "cpu" for client in report["clients"]),
    ))
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("server", "client", "orchestrate"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--request-id", default="process-replay")
    args = parser.parse_args()
    if args.mode == "server":
        return _server(args.port)
    if args.mode == "client":
        return _client(args.port, args.request_id)
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
