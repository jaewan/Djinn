"""Plant: transport-matched EI TCP substitute speaks and preserves inventory.

Not a paper result. Requires CUDA (spawned worker).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tp.equal_information_tcp import TensorProcessTcpClient


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ei_tcp_adopt_execute_shared_text(tmp_path: Path):
    ready = tmp_path / "tcp.ready"
    worker = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "experiments/tp/spawned_ei_tcp_worker.py"),
            "--ready-file", str(ready),
            "--program", "tiny",
            "--seed", "7",
        ],
        cwd=str(ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")},
    )
    try:
        for _ in range(300):
            if ready.exists():
                break
            if worker.poll() is not None:
                raise AssertionError(f"worker exited {worker.returncode}")
            time.sleep(0.1)
        else:
            raise AssertionError("ready timeout")
        meta = dict(
            line.split("=", 1) for line in ready.read_text().splitlines() if line
        )
        client = TensorProcessTcpClient(meta["address"])
        try:
            a0 = client.adopt("s0")
            a1 = client.adopt("s1")
            assert a0["text_storage_tokens"] == a1["text_storage_tokens"]
            inputs = torch.randn(8, 4)
            target = torch.randint(0, 2, (8,))
            out = client.execute("s0", (inputs,), target)
            assert out["status"] == "success"
            assert torch.is_tensor(out["loss"])
            inv = client.physical_inventory()
            assert inv["unique_text_tokens"] == len(set(a0["text_storage_tokens"].values()))
            assert inv["physical_state_bytes"] == inv["expected_steady_bytes"]
            assert inv["N_sessions"] == 2
            assert client.wire_request_bytes > 0
            assert client.wire_response_bytes > 0
        finally:
            client.close()
    finally:
        if ready.exists():
            ready.unlink()
        worker.wait(timeout=60)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ei_tcp_cuda_graph_replay_after_capture(tmp_path: Path):
    ready = tmp_path / "tcpg.ready"
    worker = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "experiments/tp/spawned_ei_tcp_worker.py"),
            "--ready-file", str(ready),
            "--program", "tiny",
            "--seed", "7",
            "--cuda-graphs",
        ],
        cwd=str(ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")},
    )
    try:
        for _ in range(300):
            if ready.exists():
                break
            if worker.poll() is not None:
                raise AssertionError(f"worker exited {worker.returncode}")
            time.sleep(0.1)
        else:
            raise AssertionError("ready timeout")
        meta = dict(
            line.split("=", 1) for line in ready.read_text().splitlines() if line
        )
        assert meta["channel"] == "ei_tcp_cuda_graph"
        client = TensorProcessTcpClient(meta["address"])
        try:
            client.adopt("s0")
            inputs = torch.randn(8, 4)
            target = torch.randint(0, 2, (8,))
            executors = []
            for _ in range(4):
                out = client.execute("s0", (inputs,), target)
                executors.append(out.get("executor"))
            assert executors[0] == "cuda_graph_capture"
            assert executors[1] == "cuda_graph_capture"
            assert executors[2] == "cuda_graph_replay"
            assert executors[3] == "cuda_graph_replay"
            inv = client.physical_inventory()
            assert inv["physical_state_bytes"] == inv["expected_steady_bytes"]
        finally:
            client.close()
    finally:
        if ready.exists():
            ready.unlink()
        worker.wait(timeout=60)
