"""A narrow Hugging Face KV-cache continuation for ``ProcessAuthority``.

This module deliberately does not use ``KVSessionManager``.  A KV continuation
is ordinary process state: the two-state continuation representation owns its
values, versions, park/restore, receipts, and lifecycle.  Immutable model Text
is worker-local and content-bound through the transition registry's ``binds``.

The first implementation is semantics-first.  Dynamic caches grow, so they do
not satisfy the stable-topology contract of ``storage_native`` execution.  The
generic continuation-payload executor therefore serializes the complete cache
at every boundary.  Measurements must report that cost; callers must not
describe this module as a resident decode fast path.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import threading
from typing import Any, Mapping, Optional

import torch

from djinn.core.continuation_bundle import ContinuationBundle, build_continuation


KV_SCHEMA = "djinn.hf-kv-continuation/v1"
KV_TRANSITION_NAME = "hf-causal-lm/greedy-kv-step/v1"
_SEED_NAME = "__kv_seed__"
_CACHE_NAME = re.compile(r"^kv\.layer\.(\d+)\.(key|value)$")


class KVContinuationError(ValueError):
    """The cache, model binding, or requested step violated the closed contract."""


@dataclass(frozen=True)
class _ModelEntry:
    model_key: str
    artifact_digest: str
    model: Any
    device: torch.device
    parameter_versions: tuple[tuple[str, int], ...]
    manifest_digest: Optional[str] = None


_models: dict[str, _ModelEntry] = {}
_retired_model_keys: set[str] = set()
_models_lock = threading.RLock()


def _require_text(value: str, *, field: str) -> str:
    if type(value) is not str or not value or len(value) > 512:
        raise KVContinuationError(f"{field} must be a non-empty exact string")
    return value


def _model_device(model: Any) -> torch.device:
    try:
        first = next(model.parameters())
    except (AttributeError, StopIteration) as exc:
        raise KVContinuationError("causal LM must expose at least one parameter") from exc
    device = first.device
    if any(parameter.device != device for parameter in model.parameters()):
        raise KVContinuationError(
            "sharded models are not admitted by the v1 KV continuation"
        )
    return device


def install_causal_lm(
    *, model_key: str, artifact_digest: str, model: Any,
    artifact_store: Any = None,
) -> Optional[str]:
    """Install immutable worker Text under a content identity.

    ``artifact_digest`` is an administrative artifact identity (for example a
    pinned Hugging Face revision), not a hash asserted by a data-plane client.
    Replacing an installed key is refused even when the offered digest matches:
    transition identity must never silently acquire a different Python object.
    """
    model_key = _require_text(model_key, field="model_key")
    artifact_digest = _require_text(artifact_digest, field="artifact_digest")
    if getattr(model, "training", True):
        raise KVContinuationError("causal LM must be in eval mode before installation")
    device = _model_device(model)
    # Eval mode alone does not make parameters immutable. Disable ordinary
    # autograd mutation and retain version counters so an accidental in-place
    # administrative update is refused at execution rather than changing the
    # behaviour under an existing transition digest.
    model.requires_grad_(False)
    parameter_versions = tuple(
        (name, int(parameter._version)) for name, parameter in model.named_parameters()
    )
    manifest_digest = None
    if artifact_store is not None:
        manifest = artifact_store.register(
            administrative_name=model_key,
            tensors=model.state_dict(keep_vars=True),
            payload=model,
            metadata={"external_artifact_digest": artifact_digest},
        )
        manifest_digest = manifest.digest
    entry = _ModelEntry(
        model_key, artifact_digest, model, device, parameter_versions,
        manifest_digest,
    )
    with _models_lock:
        if model_key in _models or model_key in _retired_model_keys:
            raise KVContinuationError(
                f"model key {model_key!r} is already installed or retired"
            )
        _models[model_key] = entry
    return manifest_digest


def remove_causal_lm(*, model_key: str, model: Optional[Any] = None) -> None:
    """Remove exactly the installed object; primarily a host shutdown/test hook."""
    with _models_lock:
        entry = _models.get(model_key)
        if entry is None:
            return
        if model is not None and entry.model is not model:
            raise KVContinuationError("refusing to remove a different model object")
        del _models[model_key]
        _retired_model_keys.add(model_key)


def _resolve_model(model_key: str, artifact_digest: str) -> _ModelEntry:
    with _models_lock:
        entry = _models.get(model_key)
    if entry is None:
        raise KVContinuationError(f"model key {model_key!r} is not installed")
    if entry.artifact_digest != artifact_digest:
        raise KVContinuationError(
            "installed model artifact does not match continuation metadata"
        )
    current_versions = tuple(
        (name, int(parameter._version))
        for name, parameter in entry.model.named_parameters()
    )
    if current_versions != entry.parameter_versions:
        raise KVContinuationError(
            "installed model parameters changed after transition admission"
        )
    return entry


def _legacy_cache(cache: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if cache is None:
        return ()
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    if not isinstance(cache, (tuple, list)):
        raise KVContinuationError(
            f"unsupported cache type {type(cache)!r}; expected a legacy or DynamicCache"
        )
    layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for index, layer in enumerate(cache):
        if not isinstance(layer, (tuple, list)) or len(layer) != 2:
            raise KVContinuationError(
                f"cache layer {index} is not exactly a key/value pair"
            )
        key, value = layer
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            raise KVContinuationError(f"cache layer {index} contains a non-tensor")
        if key.device != value.device or key.dtype != value.dtype:
            raise KVContinuationError(f"cache layer {index} key/value placement differs")
        layers.append((key, value))
    return tuple(layers)


def cache_tensors(cache: Any) -> dict[str, torch.Tensor]:
    """Flatten a cache into independent contiguous K/V values.

    Hugging Face GPT-2 returns K and V as views into an internal QKV allocation.
    The query slice is not part of ``past_key_values`` and the alias is not a
    cache API guarantee.  Passing those views directly to generic storage
    closure would retain the inaccessible Q bytes (1.5x logical KV on measured
    DistilGPT2).  This typed boundary therefore canonicalizes the two admitted
    values and intentionally does *not* claim preservation of that incidental
    backing-storage topology.
    """
    result: dict[str, torch.Tensor] = {}
    for index, (key, value) in enumerate(_legacy_cache(cache)):
        result[f"kv.layer.{index}.key"] = key.detach().clone(
            memory_format=torch.contiguous_format
        )
        result[f"kv.layer.{index}.value"] = value.detach().clone(
            memory_format=torch.contiguous_format
        )
    return result


def restore_legacy_cache(
    tensors: Mapping[str, torch.Tensor], *, expected_layers: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Reconstruct and validate a dense legacy cache from continuation tensors."""
    if expected_layers == 0:
        if set(tensors) != {_SEED_NAME}:
            raise KVContinuationError("empty KV seed contains undeclared tensors")
        return ()
    found: dict[int, dict[str, torch.Tensor]] = {}
    for name, tensor in tensors.items():
        match = _CACHE_NAME.fullmatch(name)
        if match is None:
            raise KVContinuationError(f"undeclared KV tensor name {name!r}")
        index, kind = int(match.group(1)), match.group(2)
        found.setdefault(index, {})[kind] = tensor
    if set(found) != set(range(expected_layers)):
        raise KVContinuationError("KV layers are not dense or match no declared layer count")
    result = []
    for index in range(expected_layers):
        pair = found[index]
        if set(pair) != {"key", "value"}:
            raise KVContinuationError(f"KV layer {index} lacks exactly one key/value pair")
        result.append((pair["key"], pair["value"]))
    return tuple(result)


def _sequence_length(cache: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> int:
    if not cache:
        return 0
    lengths = {int(tensor.shape[-2]) for pair in cache for tensor in pair}
    if len(lengths) != 1:
        raise KVContinuationError("KV layers disagree on sequence length")
    return lengths.pop()


def build_kv_seed(
    *, session_id: str, continuation_id: str, model_key: str,
    artifact_digest: str, version: int = 0,
) -> ContinuationBundle:
    """Build a non-empty zero-token seed accepted by the continuation format."""
    return build_continuation(
        session_id=session_id,
        continuation_id=continuation_id,
        tensors={_SEED_NAME: torch.empty(0, dtype=torch.uint8)},
        metadata={
            "schema": KV_SCHEMA,
            "model_key": _require_text(model_key, field="model_key"),
            "artifact_digest": _require_text(
                artifact_digest, field="artifact_digest"
            ),
            "num_layers": 0,
            "sequence_length": 0,
            "batch_size": 0,
            "steps": 0,
        },
        version=version,
    )


def build_kv_continuation(
    *, session_id: str, continuation_id: str, model_key: str,
    artifact_digest: str, cache: Any, version: int = 0,
) -> ContinuationBundle:
    """Capture an existing cache for adoption by ``ProcessAuthority``."""
    legacy = _legacy_cache(cache)
    tensors = cache_tensors(legacy)
    if not tensors:
        return build_kv_seed(
            session_id=session_id, continuation_id=continuation_id,
            model_key=model_key, artifact_digest=artifact_digest,
            version=version,
        )
    batch_sizes = {int(tensor.shape[0]) for pair in legacy for tensor in pair}
    if len(batch_sizes) != 1:
        raise KVContinuationError("KV layers disagree on batch size")
    return build_continuation(
        session_id=session_id,
        continuation_id=continuation_id,
        tensors=tensors,
        metadata={
            "schema": KV_SCHEMA,
            "model_key": _require_text(model_key, field="model_key"),
            "artifact_digest": _require_text(
                artifact_digest, field="artifact_digest"
            ),
            "num_layers": len(legacy),
            "sequence_length": _sequence_length(legacy),
            "batch_size": batch_sizes.pop(),
            "steps": 0,
        },
        version=version,
    )


def execute_hf_greedy_kv_step(*, tensors, metadata, inputs):
    """Execute one admitted unpadded greedy causal-LM step.

    This is module-level so ``TransitionRegistry`` can bind its deployed code.
    Its mutable external dependency is the worker model catalog, declared by
    ``register_hf_greedy_transition`` through the model artifact bind.
    """
    if not isinstance(metadata, Mapping) or metadata.get("schema") != KV_SCHEMA:
        raise KVContinuationError("continuation is not an HF KV continuation")
    model_key = _require_text(metadata.get("model_key"), field="model_key")
    artifact_digest = _require_text(
        metadata.get("artifact_digest"), field="artifact_digest"
    )
    entry = _resolve_model(model_key, artifact_digest)
    input_ids = inputs["input_ids"]
    if input_ids.dtype != torch.long or input_ids.ndim != 2 or input_ids.numel() == 0:
        raise KVContinuationError("input_ids must be a non-empty rank-2 int64 tensor")
    if int(input_ids.shape[0]) != 1:
        raise KVContinuationError("v1 admits only unpadded batch size one")

    expected_layers = int(metadata.get("num_layers", -1))
    past = restore_legacy_cache(tensors, expected_layers=expected_layers)
    prior_length = _sequence_length(past)
    if prior_length != int(metadata.get("sequence_length", -1)):
        raise KVContinuationError("cache shape disagrees with declared sequence length")
    if expected_layers and int(metadata.get("batch_size", -1)) != 1:
        raise KVContinuationError("cache metadata is not batch size one")

    input_ids = input_ids.to(entry.device)
    attention_mask = torch.ones(
        (1, prior_length + int(input_ids.shape[1])),
        dtype=torch.long,
        device=entry.device,
    )
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": True,
    }
    if past:
        kwargs["past_key_values"] = past
    with torch.inference_mode():
        output = entry.model(**kwargs)
    if not hasattr(output, "logits") or not hasattr(output, "past_key_values"):
        raise KVContinuationError("causal LM output lacks logits or past_key_values")
    legacy = _legacy_cache(output.past_key_values)
    next_length = _sequence_length(legacy)
    expected_length = prior_length + int(input_ids.shape[1])
    if next_length != expected_length:
        raise KVContinuationError(
            f"model returned cache length {next_length}, expected {expected_length}"
        )
    last_logits = output.logits[:, -1, :]
    next_token = int(last_logits.argmax(dim=-1).item())
    logits_digest = ""
    if bool(inputs["emit_logits_digest"]):
        concrete = last_logits.detach().to("cpu", torch.float32).contiguous()
        logits_digest = hashlib.sha256(memoryview(concrete.numpy()).tobytes()).hexdigest()
    return {
        "tensors": cache_tensors(legacy),
        "metadata": {
            "schema": KV_SCHEMA,
            "model_key": model_key,
            "artifact_digest": artifact_digest,
            "num_layers": len(legacy),
            "sequence_length": next_length,
            "batch_size": 1,
            "steps": int(metadata.get("steps", 0)) + 1,
        },
        "outputs": {
            "next_token": next_token,
            "sequence_length": next_length,
            "logits_digest": logits_digest,
        },
    }


def register_hf_greedy_transition(
    authority: Any, *, model_key: str, artifact_digest: str
) -> Any:
    """Administratively admit the v1 KV step bound to one installed model."""
    entry = _resolve_model(model_key, artifact_digest)
    return authority.register_transition(
        name=KV_TRANSITION_NAME,
        implementation=execute_hf_greedy_kv_step,
        input_schema={"input_ids": "tensor", "emit_logits_digest": "bool"},
        output_schema={
            "next_token": "int",
            "sequence_length": "int",
            "logits_digest": "str",
        },
        dependencies=("torch",),
        binds={
            "model_key": entry.model_key,
            "model_artifact_digest": entry.artifact_digest,
            "kv_schema": KV_SCHEMA,
            **(
                {"model_manifest_digest": entry.manifest_digest}
                if entry.manifest_digest is not None else {}
            ),
        },
    )
