"""Spawned CUDA Tensor Process worker for LOCAL_LOOPBACK campaigns.

Speaks production MessageType 0x1E/0x1F on a keep-alive TCP listener.
Not a paper result.
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.server.flow_control import get_flow_controller
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.resource_report import ResourceReporter
from djinn.server.server import DjinnServer
from djinn.server.session_manager import AUTO_VMU, SessionManager
from djinn.server.tensor_process_runtime import TensorProcessRuntime
from tests.test_compiler_selective_capsule import TinyFrozenBackbone
from tests.test_tensor_process_vertical_slice import TensorProcessLoopback


def _make_cuda_server(device: torch.device, *, node_id: str = "tp-local"):
    import djinn.server.server as server_module

    sessions = SessionManager(
        # AUTO_VMU keeps the historical behaviour (attach a global VMU if one
        # exists); vmu=None now means "no VMU" and would drop arena accounting.
        vmu=AUTO_VMU, heartbeat_timeout_secs=600, monitor_interval_secs=600,
    )
    store = PersistentStateStore(device=device, session_manager=sessions)
    server_module.get_session_manager = lambda: sessions  # type: ignore[assignment]

    class _KvStub:
        async def close_session(self, session_id):
            del session_id
            return 0

    server_module.get_kv_session_manager = lambda: _KvStub()  # type: ignore[assignment]
    import djinn.server.persistent_state_store as store_module
    store_module.get_persistent_state_store = lambda: store  # type: ignore[assignment]

    server = DjinnServer.__new__(DjinnServer)
    server.node_id = node_id
    server.capabilities = None
    server.flow_controller = get_flow_controller()
    server._resource_reporter = ResourceReporter(node_id)
    server._pending_tasks = {}
    server._tensor_process_runtime = TensorProcessRuntime(
        device=device,
        sessions=sessions,
        store=store,
        worker_generation=1,
        worker_process_epoch=server._resource_reporter.process_epoch,
        worker_id=node_id,
    )
    return server, sessions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--program", choices=("tiny", "resnet18"), default="tiny")
    parser.add_argument("--seed", type=int, default=20260821)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    server, sessions = _make_cuda_server(device)
    runtime = server._tensor_process_runtime
    if args.program == "tiny":
        module = TinyFrozenBackbone().to(device).train()
        inputs = torch.randn(8, 4, device=device)
        target = torch.randint(0, 2, (8,), device=device)
    else:
        if "lzma" not in sys.modules:
            import types
            stub = types.ModuleType("lzma")
            stub.open = lambda *a, **k: None
            sys.modules["lzma"] = stub
        import torchvision
        module = torchvision.models.resnet18(weights=None).to(device).train()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.fc = torch.nn.Linear(module.fc.in_features, 10, device=device)
        inputs = torch.randn(2, 3, 64, 64, device=device)
        target = torch.tensor([2, 7], device=device)

    deployed = runtime.deploy_module(module, (inputs,), target)
    loopback = TensorProcessLoopback(server)
    address = loopback.start()
    ready = Path(args.ready_file)
    ready.write_text(
        "\n".join([
            f"address={address}",
            f"certificate_identity_digest={deployed['certificate_identity_digest']}",
            f"text_artifact_digest={deployed['text_artifact_digest']}",
            f"worker_process_epoch={server._resource_reporter.process_epoch}",
            f"worker_id={server.node_id}",
            f"R_bytes={deployed['r_bytes']}",
            f"D_bytes={deployed['d_bytes']}",
        ]),
        encoding="utf-8",
    )
    try:
        while ready.exists():
            threading.Event().wait(0.5)
    finally:
        loopback.stop()
        runtime.close()
        sessions.cleanup_all()
        sessions.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
