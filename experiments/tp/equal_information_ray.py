"""Ray packaging of the equal-information Tensor Process substitute.

Same shared-Text / two-version Data core as ExplicitTensorProcessArm.
Client is CPU-only; the actor owns the GPU. LOCAL_LOOPBACK only.
Not a paper result. Not a reuse of StorageGraph Ray P2.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import ray
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tp.equal_information_explicit import ExplicitTensorProcessArm
from tests.test_compiler_selective_capsule import TinyFrozenBackbone


def _build_program(program: str, device: torch.device, seed: int):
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


@ray.remote(num_gpus=1)
class TensorProcessRayActor:
    """One GPU owner: deploy once, adopt N sessions, execute native steps."""

    def __init__(self, learning_rate: float = 0.01):
        if not torch.cuda.is_available():
            raise RuntimeError("TensorProcessRayActor requires CUDA")
        self.device = torch.device("cuda:0")
        self.arm = ExplicitTensorProcessArm(
            device=self.device, learning_rate=learning_rate,
        )
        self._program = None

    def deploy(self, program: str, seed: int = 20260821) -> dict[str, Any]:
        module, inputs, target = _build_program(program, self.device, seed)
        self._program = program
        return self.arm.deploy_module(module, (inputs,), target)

    def adopt(self, session_id: str) -> dict[str, Any]:
        return self.arm.adopt(session_id)

    def execute(
        self,
        session_id: str,
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
    ) -> dict[str, Any]:
        # Ray deserializes CPU tensors; move on the actor.
        device_inputs = tuple(t.to(self.device) for t in inputs)
        device_target = target.to(self.device)
        return self.arm.execute(session_id, device_inputs, device_target)

    def physical_inventory(self) -> dict[str, Any]:
        return self.arm.physical_inventory()

    def close_session(self, session_id: str) -> None:
        self.arm.close_session(session_id)


class TensorProcessRayClient:
    """CPU-side facade over TensorProcessRayActor."""

    def __init__(self, learning_rate: float = 0.01):
        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                logging_level="ERROR",
            )
        self._actor = TensorProcessRayActor.remote(learning_rate=learning_rate)

    def deploy(self, program: str, seed: int = 20260821) -> dict[str, Any]:
        return ray.get(self._actor.deploy.remote(program, seed))

    def adopt(self, session_id: str) -> dict[str, Any]:
        return ray.get(self._actor.adopt.remote(session_id))

    def execute(
        self,
        session_id: str,
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
    ) -> dict[str, Any]:
        host_inputs = tuple(t.detach().to("cpu").contiguous() for t in inputs)
        host_target = target.detach().to("cpu").contiguous()
        return ray.get(
            self._actor.execute.remote(session_id, host_inputs, host_target)
        )

    def physical_inventory(self) -> dict[str, Any]:
        return ray.get(self._actor.physical_inventory.remote())

    def shutdown(self) -> None:
        try:
            ray.kill(self._actor)
        except Exception:
            pass
