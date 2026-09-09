"""The common six-axis oracle. Harness code: counted in neither arm.

Deliberately free of any `djinn` import, so the same functions can run inside the
Ray actor (which G4 v2 §9.6 forbids from importing `djinn`) and inside the Arm D
worker. The alias partition must be computed where the live storages are, so both
arms compute it in their own worker process and return the digest -- otherwise one
arm would be measured on driver-side copies and the other on worker-side originals.

`alias_signature` and `state_digest` are byte-compatible with
`scripts/djinn_emformer_rtt_gate.py`, which is where the F10/F11 gates' published
numbers come from: same partition, same layout record, same JSON canonicalisation.

Name normalisation exists because the two arms name the same tensors differently
(Djinn's contract names them in the manifest; the baseline's names fall out of its
capture structure). Comparing `param.encoder.weight` against `params.encoder.weight`
as different tensors would report a false mismatch, and papering over a *real*
mismatch by normalising too aggressively would be worse -- so normalisation is a
fixed per-workload rename of path prefixes only, and the test suite includes a case
proving a genuine divergence still fails.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import torch


def flatten(value: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """Every tensor in a nested structure, keyed by its path."""
    out: dict[str, torch.Tensor] = {}
    if isinstance(value, torch.Tensor):
        out[prefix or "_"] = value
    elif isinstance(value, dict):
        for key in value:
            out.update(flatten(value[key], f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}.{index}" if prefix else str(index)))
    return out


def alias_signature(tensors: dict[str, torch.Tensor]) -> dict:
    groups: dict[tuple[str, int], list[str]] = {}
    layouts: dict[str, list] = {}
    empty: list[str] = []
    for name in sorted(tensors):
        tensor = tensors[name]
        storage = tensor.untyped_storage()
        layouts[name] = [str(tensor.dtype), list(tensor.shape),
                         list(tensor.stride()), tensor.storage_offset()]
        if storage.nbytes() == 0:
            empty.append(name)
            continue
        groups.setdefault((str(tensor.device), storage.data_ptr()), []).append(name)
    partition = sorted(tuple(sorted(v)) for v in groups.values())
    canonical = json.dumps(
        {"partition": [list(g) for g in partition], "layouts": layouts,
         "empty": sorted(empty)},
        sort_keys=True, separators=(",", ":"))
    return {"storage_group_count": len(partition),
            "shared_storage_groups": [list(g) for g in partition if len(g) > 1],
            "zero_sized_tensor_count": len(empty),
            "digest": hashlib.sha256(canonical.encode()).hexdigest()}


def state_digest(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def compare_states(left: dict, right: dict) -> dict:
    if set(left) != set(right):
        return {"status": "MISMATCH",
                "detail": f"tensor sets differ: {sorted(set(left) ^ set(right))[:8]}"}
    for name in sorted(left):
        a, b = left[name], right[name]
        if a.dtype != b.dtype or a.shape != b.shape:
            return {"status": "MISMATCH", "detail": f"{name}: dtype/shape differ"}
        if a.dtype.is_floating_point:
            try:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            except AssertionError as exc:
                return {"status": "MISMATCH", "detail": f"{name}: {exc}"}
        elif not torch.equal(a, b):
            return {"status": "MISMATCH", "detail": f"{name}: values differ"}
    return {"status": "match"}


# --- name normalisation: prefix renames only -------------------------------

_RENAMES = {
    "rnn_word_lm": [
        (re.compile(r"^params\."), "param."),
        (re.compile(r"^hidden\.0$"), "hidden.h"),
        (re.compile(r"^hidden\.1$"), "hidden.c"),
    ],
    "emformer_online_asr": [
        (re.compile(r"^hypos\.(\d+)\.1(\.|$)"), r"beam.\1.pred\2"),
        (re.compile(r"^hypos\.(\d+)\.2(\.|$)"), r"beam.\1.state\2"),
    ],
}


def normalise(workload: str, tensors: dict[str, torch.Tensor]) -> dict:
    out = {}
    for name, tensor in tensors.items():
        for pattern, replacement in _RENAMES.get(workload, []):
            new = pattern.sub(replacement, name)
            if new != name:
                name = new
                break
        out[name] = tensor
    return out


def observe(workload: str, state: Any) -> dict:
    """The observation both arms return: names, alias digest, value digest."""
    flat = normalise(workload, flatten(state))
    return {"alias": alias_signature(flat), "value_digest": state_digest(flat),
            "names": sorted(flat), "tensor_count": len(flat)}
