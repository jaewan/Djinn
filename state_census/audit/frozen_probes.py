"""Executable probes of lifecycle decisions at the frozen Djinn commit.

These probes intentionally exercise Djinn without modifying it. Their results
are evidence for the audit inventory, not desired behavior to preserve after a
fix. Each result carries an explicit unsafe predicate for the decision memo.
"""

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch

from .inventory import verify_frozen_sources


def _require_frozen_tree() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    mismatches = verify_frozen_sources(repository_root)
    if mismatches:
        raise RuntimeError(
            "frozen probe refused mutable source mismatch: {}".format(
                ", ".join(mismatches)
            )
        )


@dataclass(frozen=True)
class TextAliasProbeResult:
    parameter_storage_shared: bool
    buffer_storage_shared: bool
    second_parameter_overwritten: bool
    second_buffer_overwritten: bool

    @property
    def unsafe(self) -> bool:
        return self.second_parameter_overwritten or self.second_buffer_overwritten


@dataclass(frozen=True)
class FingerprintProbeResult:
    first_fingerprint: str
    second_fingerprint: str

    @property
    def collision(self) -> bool:
        return self.first_fingerprint == self.second_fingerprint


@dataclass(frozen=True)
class DormantLifecycleProbeResult:
    operation: str
    reported_lifecycle: str
    allocation_action: str

    @property
    def unsafe_drop_candidate(self) -> bool:
        return self.allocation_action == "stack"


class _ProbeModel(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2, 2), value))
        self.register_buffer("running_state", torch.tensor([value]))


def probe_text_model_id_collision() -> TextAliasProbeResult:
    """Register unequal models under one Text model ID and inspect placement."""

    _require_frozen_tree()
    from djinn.backend.runtime.unified_vmu import TextSegment
    from djinn.server.model_cache_v23 import ModelCacheV23

    class TinyVMU:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.text_segment = TextSegment(4096, self.device)

        def load_model_to_text(self, model_id, state_dict):
            return self.text_segment.load_model_weights(model_id, state_dict)

    cache = ModelCacheV23(TinyVMU())
    first = _ProbeModel(1.0)
    second = _ProbeModel(2.0)
    with patch("torch.cuda.is_available", return_value=False):
        cache.register_model("fingerprint-first", first, model_id="shared-model-id")
        cache.register_model("fingerprint-second", second, model_id="shared-model-id")

    return TextAliasProbeResult(
        parameter_storage_shared=(
            first.weight.untyped_storage()._cdata
            == second.weight.untyped_storage()._cdata
        ),
        buffer_storage_shared=(
            first.running_state.untyped_storage()._cdata
            == second.running_state.untyped_storage()._cdata
        ),
        second_parameter_overwritten=bool(torch.equal(second.weight, torch.ones_like(second.weight))),
        second_buffer_overwritten=bool(
            torch.equal(second.running_state, torch.ones_like(second.running_state))
        ),
    )


def probe_public_model_value_fingerprint() -> FingerprintProbeResult:
    """Compare public-model fingerprints for same shape and unequal values."""

    _require_frozen_tree()
    from djinn.core.fingerprint_policy import FingerprintConfig, FingerprintPolicy

    policy = FingerprintPolicy(FingerprintConfig(verify_hf_weights=False))
    first = _ProbeModel(1.0)
    second = _ProbeModel(2.0)
    with patch.object(policy, "_get_hf_revision", return_value="main"):
        first_fp, _ = policy.compute_fingerprint(first, model_id="gpt2")
        second_fp, _ = policy.compute_fingerprint(second, model_id="gpt2")
    return FingerprintProbeResult(first_fp, second_fp)


def probe_mutated_model_cached_fingerprint() -> FingerprintProbeResult:
    """Compare one private model's fingerprint before and after mutation."""

    _require_frozen_tree()
    from djinn.core.fingerprint_policy import FingerprintPolicy

    policy = FingerprintPolicy()
    model = _ProbeModel(1.0)
    first_fp, _ = policy.compute_fingerprint(model, tenant_id="audit")
    with torch.no_grad():
        model.weight.add_(1.0)
    second_fp, _ = policy.compute_fingerprint(model, tenant_id="audit")
    return FingerprintProbeResult(first_fp, second_fp)


def probe_dormant_lifecycle_allocation(operation: str) -> DormantLifecycleProbeResult:
    """Exercise the optional SRG enrichment and allocation helpers as written."""

    _require_frozen_tree()
    from djinn.frontend.core.srg_enrichment import (
        allocate_tensor_with_srg,
        enrich_lazy_tensor_with_srg,
    )

    class DummyTensor:
        def __init__(self) -> None:
            self._operation = operation
            self._inputs = ()
            self._kwargs = {}
            self._semantic_class = None
            self._lifecycle = None
            self._compute_cost = None
            self.nbytes = 16

    class RecordingVMU:
        def __init__(self) -> None:
            self.action = "none"

        def allocate_session_data(self, session_id, size_bytes, name):
            self.action = "data"
            return 0

        def allocate_volatile(self, size_bytes, name):
            self.action = "stack"
            return 0, None

    tensor = DummyTensor()
    vmu = RecordingVMU()
    enrich_lazy_tensor_with_srg(tensor)
    reported_lifecycle = tensor.lifecycle()
    allocate_tensor_with_srg(tensor, vmu)
    return DormantLifecycleProbeResult(
        operation=operation,
        reported_lifecycle=reported_lifecycle,
        allocation_action=vmu.action,
    )
