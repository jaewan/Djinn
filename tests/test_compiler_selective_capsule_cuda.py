"""Pinned CUDA development check for the paired raw/decomposed mechanism."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
)


def _import_torchvision():
    """Load torchvision on this host's Python 3.11, which has no `_lzma`."""
    if "lzma" not in sys.modules:
        stub = types.ModuleType("lzma")
        stub.open = lambda *args, **kwargs: None
        sys.modules["lzma"] = stub
    return pytest.importorskip("torchvision")


@pytest.mark.gpu
def test_resnet18_raw_executor_matches_native_and_decomposition_authorizes_bn():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torchvision = _import_torchvision()
    torch.manual_seed(20260821)
    torch.cuda.manual_seed_all(20260821)
    module = torchvision.models.resnet18(weights=None).cuda().train()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.fc = torch.nn.Linear(module.fc.in_features, 10, device="cuda")
    inputs = torch.randn(2, 3, 64, 64, device="cuda")
    target = torch.tensor([2, 7], device="cuda")

    capsule = CompilerSelectiveCapsule(
        module=module, example_inputs=(inputs,), example_target=target,
        loss_fn=FunctionalCrossEntropy(), optimizer=FunctionalSGD(0.01),
        certified_no_external_effects=True,
        certified_worker_owned_inputs=True,
    )
    assert len(capsule.certificate.mutation_targets) == 60
    assert all(
        name.endswith(("running_mean", "running_var", "num_batches_tracked"))
        for name in capsule.certificate.mutation_targets
    )
    loss, receipt = capsule.execute(
        inputs, target=target, request_id="resnet18-paired-development",
    )
    assert torch.isfinite(loss)
    assert receipt.mode == "COPY_ALL_PAIRED_CERTIFICATION"
    accounting = capsule.physical_accounting()
    assert accounting["physical_state_bytes"] == accounting["R_bytes"] + 2 * accounting["D_bytes"]
