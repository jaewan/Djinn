"""Spawned CUDA worker for the transport-matched EI TCP substitute.

Not a paper result. LOCAL_LOOPBACK only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from experiments.tp.equal_information_tcp import serve_worker
from tests.test_compiler_selective_capsule import TinyFrozenBackbone


def _build(program: str, device: torch.device, seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if program == "tiny":
        module = TinyFrozenBackbone().to(device).train()
        inputs = torch.randn(8, 4, device=device)
        target = torch.randint(0, 2, (8,), device=device)
        return module, inputs, target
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
    return module, inputs, target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--program", choices=("tiny", "resnet18"), default="tiny")
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--cuda-graphs", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    device = torch.device("cuda:0")
    arm = ExplicitTensorProcessArm(device=device, enable_cuda_graphs=args.cuda_graphs)
    module, inputs, target = _build(args.program, device, args.seed)
    deployed = arm.deploy_module(module, (inputs,), target)
    channel = (
        "ei_tcp_cuda_graph" if args.cuda_graphs else "ei_tcp_secure_serializer"
    )
    serve_worker(
        arm,
        ready_path=Path(args.ready_file),
        r_bytes=int(deployed["R_bytes"]),
        d_bytes=int(deployed["D_bytes"]),
        channel=channel,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
