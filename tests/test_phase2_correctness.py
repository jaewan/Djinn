"""Phase 2a correctness regression tests (WS-2a, WS-2h, WS-2i, WS-2j, WS-2k, WS-6b)."""
import inspect
import pytest
import torch


# ===== WS-2a: reduction shape inference must not collapse to [1] =====

def test_ws2a_reduction_shape_fast_path_removed():
    """The buggy fast path returned torch.Size([1]) for sum/mean/max/min.
    After removal, _cached_shape_inference falls through to the fallback."""
    from djinn.frontend.core import lazy_tensor as lt
    src = inspect.getsource(lt._cached_shape_inference)
    assert "return torch.Size([1])" not in src, (
        "WS-2a: the [1] reduction fast path must be removed"
    )

    def fallback():
        return torch.empty([4, 8, 16], device='meta').sum(dim=0).shape
    shape = lt._cached_shape_inference(torch.sum, (torch.empty(4, 8, 16),), fallback)
    assert shape == torch.Size([8, 16]), f"expected [8,16], got {shape}"


# ===== WS-2i: shape metadata queries are not materialization triggers =====

def test_ws2i_size_dim_numel_not_materialization_triggers():
    from djinn.frontend.core.operation_classifier import OperationClassifier
    triggers = OperationClassifier.MATERIALIZATION_TRIGGERS
    for op in ('size', 'numel', 'dim'):
        assert op not in triggers, (
            f"WS-2i: '{op}' is a shape-metadata query, not a materialization trigger"
        )


# ===== WS-2j: placement references valid ExecutionPhase members =====

def test_ws2j_placement_uses_valid_enum_members():
    from djinn.core.types import ExecutionPhase
    assert hasattr(ExecutionPhase, 'LLM_DECODE')
    assert hasattr(ExecutionPhase, 'VISION_ENCODING')
    assert not hasattr(ExecutionPhase, 'DECODE')
    assert not hasattr(ExecutionPhase, 'VISION_BACKBONE')
    from djinn.scheduler.strategies import placement
    src = inspect.getsource(placement)
    assert "ExecutionPhase.DECODE" not in src
    assert "ExecutionPhase.VISION_BACKBONE" not in src


# ===== WS-2k: annotator save_cache/clear_cache don't raise AttributeError =====

def test_ws2k_annotator_cache_api():
    from djinn.frontend.semantic import annotator
    src = inspect.getsource(annotator.SemanticAnnotator.save_cache)
    src += inspect.getsource(annotator.SemanticAnnotator.clear_cache)
    assert "self.cache" not in src, "WS-2k: should reference self.legacy_cache"
    assert "self.legacy_cache" in src


# ===== WS-6b: scheduling imports real network_topology, logs on failure =====

def test_ws6b_network_topology_import_resolves():
    from djinn.core.network_topology import get_network_topology, NetworkDevice
    assert get_network_topology is not None and NetworkDevice is not None
    from djinn.scheduler.core import scheduling
    src = inspect.getsource(scheduling)
    assert "pass  # Network topology manager not available" not in src


# ===== WS-2h: VRAM estimation fails closed (rejects, not tiny default) =====

def test_ws2h_estimation_error_type_exists():
    from djinn.server.meta_simulator import MemoryEstimationError
    assert issubclass(MemoryEstimationError, Exception)


def test_ws2h_estimate_vram_fails_closed():
    from djinn.server import server as server_mod
    src = inspect.getsource(server_mod.DjinnServer._estimate_vram_usage)
    assert "return 1.0" not in src, "WS-2h: must not fail open with a 1GB default"
    assert "MemoryEstimationError" in src

    sim_src = inspect.getsource(
        __import__('djinn.server.meta_simulator', fromlist=['x'])
    )
    assert "peak_memory_bytes=1024*1024" not in sim_src, (
        "WS-2h: meta-simulator must not fall back to a 1MB minimal plan"
    )


# ===== M5: ExecutionPhase is unified to one canonical enum =====

def test_m5_execution_phase_unified():
    from djinn.core.types import ExecutionPhase as Canon
    from djinn.server.performance_profile import ExecutionPhase as PP
    from djinn.server.multi_tenant.fairness_manager import ExecutionPhase as FM
    from djinn.server.multi_tenant.semantic_batch_executor import ExecutionPhase as SBE
    from djinn.server.multi_tenant.multi_tenant_coordinator import ExecutionPhase as MTC
    assert PP is Canon and FM is Canon and SBE is Canon and MTC is Canon
    # Canonical members present (the plain-Enum subset used to miss these).
    for m in ('UNKNOWN', 'FORWARD', 'LLM_PREFILL', 'LLM_DECODE',
              'VISION_ENCODING', 'VISION_DECODING', 'MULTIMODAL_FUSION', 'TRAINING'):
        assert hasattr(Canon, m)
