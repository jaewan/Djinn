"""Oracle for structured Hugging Face outputs across the wire.

The real worker reduces a model output to a bare tensor and keeps KV
server-side, so `outputs.logits` used to raise `AttributeError` on the client --
the wire-execution double had hidden this by returning a dict. The worker now
also sends a descriptor naming the class and field it reduced, and the client
rebuilds that class.

These are CPU-only tests of the reconstruction contract itself. The end-to-end
proof against the production worker lives in
`tests/test_asplos_m0_real_worker_gpu.py`.
"""

import torch
import transformers
from transformers.modeling_outputs import CausalLMOutputWithPast

from djinn.frontend.core.model_loader_interceptor import _restore_structured_output


def _descriptor(**overrides):
    descriptor = {
        "output_class": "CausalLMOutputWithPast",
        "output_module": "transformers.modeling_outputs",
        "payload_field": "logits",
    }
    descriptor.update(overrides)
    return {"output_descriptor": descriptor}


def test_bare_tensor_is_restored_to_the_declared_output_class():
    """`outputs.logits` must work, and stay the same tensor."""
    logits = torch.randn(1, 3, 7)

    restored = _restore_structured_output(logits, _descriptor())

    assert isinstance(restored, CausalLMOutputWithPast)
    assert restored.logits is logits
    # ModelOutput keeps mapping and tuple access, so older call styles survive.
    assert restored["logits"] is logits
    assert restored[0] is logits
    # A field the worker owns reads as None rather than being invented.
    assert restored.past_key_values is None


def test_withheld_fields_do_not_block_reconstruction():
    """KV stays on the worker; the rest of the output is still usable."""
    logits = torch.randn(1, 2, 5)

    restored = _restore_structured_output(
        logits, _descriptor(withheld_fields=["past_key_values"])
    )

    assert isinstance(restored, CausalLMOutputWithPast)
    assert restored.logits is logits
    assert restored.past_key_values is None


def test_payload_is_returned_unchanged_when_the_descriptor_is_unusable():
    """Any uncertainty must yield the honest tensor, not a guessed wrapper."""
    logits = torch.randn(1, 2, 3)

    # No descriptor at all (an older worker).
    assert _restore_structured_output(logits, {}) is logits
    assert _restore_structured_output(logits, None) is logits
    # Descriptor missing the field it reduced.
    assert _restore_structured_output(logits, _descriptor(payload_field=None)) is logits
    # Class that does not exist in the allowlisted module.
    assert (
        _restore_structured_output(logits, _descriptor(output_class="NoSuchOutput"))
        is logits
    )


def test_output_module_allowlist_refuses_arbitrary_imports():
    """A response is untrusted input: it must not choose what the client imports."""
    logits = torch.randn(1, 1, 2)

    for module_name in ("os", "subprocess", "djinn.server.server", "builtins"):
        restored = _restore_structured_output(
            logits, _descriptor(output_module=module_name, output_class="system")
        )
        assert restored is logits, module_name


def test_cpu_materialization_preserves_the_output_class():
    """The GPU path must not silently downgrade a ModelOutput to a plain dict.

    ``_materialize_to_cpu`` rebuilt mappings as plain dicts while preserving
    list/tuple types, and only when CUDA was available -- so the CPU and GPU
    paths returned different types for the same model, and the class the client
    needs was destroyed before the response was described.
    """
    from djinn.server.hybrid_executor import HybridExecutor

    output = CausalLMOutputWithPast(logits=torch.randn(1, 2, 3))

    materialized = HybridExecutor._materialize_to_cpu(None, output)

    assert type(materialized) is type(output), type(materialized)
    assert torch.equal(materialized.logits, output.logits)

    # A genuine plain dict must stay a plain dict.
    plain = {"logits": torch.randn(1, 2, 3)}
    assert type(HybridExecutor._materialize_to_cpu(None, plain)) is dict
    # And sequence types keep their existing behaviour.
    assert type(HybridExecutor._materialize_to_cpu(None, (torch.zeros(1),))) is tuple


def test_descriptor_matches_what_the_server_would_send():
    """Pin the server's descriptor against a real Hugging Face output object.

    Guards the two halves against drifting apart: the field name and class the
    server reports must be the ones the client reconstruction expects.
    """
    from djinn.server.server import DjinnServer

    logits = torch.randn(1, 4, 6)
    output = CausalLMOutputWithPast(
        logits=logits,
        past_key_values=((torch.zeros(1), torch.zeros(1)),),
    )

    payload = DjinnServer._sanitize_result_payload(None, output)
    descriptor = DjinnServer._describe_result_payload(None, output, payload)

    # The server still reduces to a bare tensor; only the description is new.
    assert payload is logits
    assert descriptor["payload_field"] == "logits"
    assert descriptor["output_class"] == "CausalLMOutputWithPast"
    assert descriptor["output_module"] == CausalLMOutputWithPast.__module__
    assert descriptor["withheld_fields"] == ["past_key_values"]
    # And that description is sufficient for the client to rebuild the output.
    restored = _restore_structured_output(payload, {"output_descriptor": descriptor})
    assert isinstance(restored, CausalLMOutputWithPast)
    assert restored.logits is logits
    assert transformers is not None  # import kept meaningful for the reader


def test_cuda_allocator_window_reports_peak_above_baseline(monkeypatch):
    """Job 2 telemetry must report the real allocator delta, not VMU offset."""
    from djinn.server import hybrid_executor

    reset_devices = []
    monkeypatch.setattr(hybrid_executor.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        hybrid_executor.torch.cuda, "memory_allocated", lambda device: 100 * 1024**2
    )
    monkeypatch.setattr(
        hybrid_executor.torch.cuda,
        "reset_peak_memory_stats",
        lambda device: reset_devices.append(device),
    )
    monkeypatch.setattr(
        hybrid_executor.torch.cuda,
        "max_memory_allocated",
        lambda device: 164 * 1024**2,
    )

    baseline = hybrid_executor._begin_cuda_allocator_window()

    assert baseline == 100 * 1024**2
    assert reset_devices == [0]
    assert hybrid_executor._end_cuda_allocator_window_mb(baseline) == 64.0


def test_cuda_allocator_window_is_best_effort(monkeypatch):
    """A metrics API failure must never turn a successful forward into failure."""
    from djinn.server import hybrid_executor

    monkeypatch.setattr(hybrid_executor.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        hybrid_executor.torch.cuda,
        "memory_allocated",
        lambda device: (_ for _ in ()).throw(RuntimeError("metrics unavailable")),
    )

    baseline = hybrid_executor._begin_cuda_allocator_window()

    assert baseline is None
    assert hybrid_executor._end_cuda_allocator_window_mb(baseline) is None
