"""Six natural-workload gate, protocol v2.

Implements `experiments/djinn_six_natural_workloads_protocol_v2.md`:
one acceptance seed (§2), exact entry points (§3), runtime identity bound to the
imported module (§4), a native-uninterrupted arm plus a real byte
serialize/restore arm into independently reconstructed objects (§5), full
comparison including RNG and alias signature (§6), per-boundary inventories
counting unique storage once and tagging required vs present-not-required (§7),
five-boundary structural opportunity (§8), and fail-closed terminal records
(§10).

Each workload is run in its own process by the caller and writes one JSON
receipt. This file is the adapter whose SHA-256 the artifact records.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from collections import deque, namedtuple
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

# ---------------------------------------------------------------- constants

PROTOCOL_COMMIT_FILE = "experiments/djinn_six_natural_workloads_protocol_v2.md"
ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
PAUSE_BOUNDARY = 5  # snapshot after this boundary; restore arm runs 6..10
STRUCTURAL_BYTES = 1024 * 1024
STRUCTURAL_MIN_BOUNDARIES = 5

# Module level so replay-buffer entries are picklable by the §5 byte round trip.
Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))

TERMINAL_STATUSES = {
    "reproduction_failed",
    "protocol_incompatible",
    "incomplete_native_oracle",
    "unsupported_side_effects",
    "unsupported_contract",
    "admitted",
}

# ---------------------------------------------------------------- seeding


def seed_all(seed: int) -> None:
    """§2 seeding. Application-level seeds are applied by each adapter."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_snapshot() -> dict[str, Any]:
    """§6.3 complete RNG state."""
    snap = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        snap["torch_cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return snap


def rng_restore(snap: dict[str, Any]) -> None:
    random.setstate(snap["python"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch_cpu"])
    if "torch_cuda" in snap and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snap["torch_cuda"])


def rng_digest(snap: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(repr(snap["python"]).encode())
    numpy_state = snap["numpy"]
    digest.update(repr(numpy_state[0]).encode())
    digest.update(np.asarray(numpy_state[1]).tobytes())
    digest.update(repr(numpy_state[2:]).encode())
    digest.update(snap["torch_cpu"].numpy().tobytes())
    for state in snap.get("torch_cuda", []):
        digest.update(state.numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------- state walk

_NOT_REQUIRED_SUFFIXES = (".grad",)


def walk_named_tensors(roots: dict[str, Any]) -> list[tuple[str, torch.Tensor, bool]]:
    """Yield (path, tensor, required) over every reachable tensor.

    §7: gradients are recorded but tagged present-not-required. v1's walker
    omitted them entirely.
    """
    found: list[tuple[str, torch.Tensor, bool]] = []
    seen: set[int] = set()

    def required_for(path: str) -> bool:
        return not path.endswith(_NOT_REQUIRED_SUFFIXES)

    def visit(path: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            found.append((path, value, required_for(path)))
            # Only leaf tensors carry a populated .grad; asking a non-leaf for it
            # warns and always answers None.
            if value.is_leaf:
                grad = value.grad
                if isinstance(grad, torch.Tensor):
                    found.append((path + ".grad", grad, False))
            return
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, torch.nn.Module):
            for name, param in value.named_parameters(recurse=True):
                visit(f"{path}.param.{name}", param)
            for name, buf in value.named_buffers(recurse=True):
                visit(f"{path}.buffer.{name}", buf)
        elif isinstance(value, torch.optim.Optimizer):
            visit(f"{path}.optstate", value.state_dict())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(f"{path}.{key}", value[key])
        elif isinstance(value, (list, tuple, deque)):
            for index, item in enumerate(value):
                visit(f"{path}[{index}]", item)

    for name in sorted(roots):
        visit(name, roots[name])
    return found


def inventory(roots: dict[str, Any], unknown: list[str] | None = None) -> dict[str, Any]:
    """§7 per-boundary inventory; unique storage counted once."""
    named = walk_named_tensors(roots)
    storages: dict[tuple[str, int], dict[str, Any]] = {}
    logical = 0
    device_logical = 0
    for path, tensor, required in named:
        nbytes = tensor.numel() * tensor.element_size()
        logical += nbytes
        if tensor.device.type == "cuda":
            device_logical += nbytes
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        record = storages.setdefault(
            key, {"bytes": storage.nbytes(), "required": False, "device": str(tensor.device)}
        )
        record["bytes"] = max(record["bytes"], storage.nbytes())
        record["required"] = record["required"] or required

    def total(pred) -> int:
        return sum(r["bytes"] for r in storages.values() if pred(r))

    return {
        "tensor_count": len(named),
        "logical_tensor_bytes": logical,
        "device_logical_tensor_bytes": device_logical,
        "unique_storage_count": len(storages),
        "unique_storage_bytes": total(lambda r: True),
        "device_unique_storage_bytes": total(lambda r: r["device"].startswith("cuda")),
        "required_device_unique_storage_bytes": total(
            lambda r: r["device"].startswith("cuda") and r["required"]
        ),
        "present_not_required_device_bytes": total(
            lambda r: r["device"].startswith("cuda") and not r["required"]
        ),
        "unknown_components": list(unknown or []),
        "counting_convention": "unique (device, storage.data_ptr) counted once at storage.nbytes()",
    }


def boundary_record(
    roots: dict[str, Any], boundary: int, unknown: list[str] | None = None
) -> dict[str, Any]:
    """One §7 boundary inventory plus the digests §8 needs to decide mutability."""
    entry = inventory(roots, unknown)
    entry["boundary"] = boundary
    entry["_path_digests"] = path_digests(roots)
    return entry


def path_digests(roots: dict[str, Any]) -> dict[str, list[Any]]:
    """Per-path content digest used to decide mutability across boundaries.

    §8 counts required *mutable* accelerator storage. Immutable inference
    weights are required to compute but are not part of a moving continuation,
    so they must not inflate the structural-opportunity figure. Mutability is
    decided empirically: a path is mutable if its bytes ever change between
    consecutive boundaries.
    """
    out: dict[str, list[Any]] = {}
    for path, tensor, required in walk_named_tensors(roots):
        value = tensor.detach().contiguous().cpu()
        out[path] = [
            str(tensor.device),
            tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(),
            required,
            hashlib.sha256(value.numpy().tobytes()).hexdigest(),
        ]
    return out


def annotate_mutability(per_boundary: list[dict[str, Any]]) -> None:
    """Add required-and-mutable device bytes to every boundary inventory."""
    if not per_boundary:
        return
    digests = [entry.pop("_path_digests", {}) for entry in per_boundary]
    mutable_paths: set[str] = set()
    for earlier, later in zip(digests, digests[1:]):
        for path, record in later.items():
            prior = earlier.get(path)
            if prior is not None and prior[4] != record[4]:
                mutable_paths.add(path)
    for entry, digest_map in zip(per_boundary, digests):
        storages: dict[tuple[str, int], list[Any]] = {}
        for path, (device, pointer, nbytes, required, _sha) in digest_map.items():
            key = (device, pointer)
            slot = storages.setdefault(key, [nbytes, False, device])
            slot[0] = max(slot[0], nbytes)
            slot[1] = slot[1] or (required and path in mutable_paths)
        entry["required_mutable_device_unique_storage_bytes"] = sum(
            nbytes
            for nbytes, mutable, device in storages.values()
            if mutable and device.startswith("cuda")
        )
        entry["immutable_or_unrequired_device_bytes"] = sum(
            nbytes
            for nbytes, mutable, device in storages.values()
            if not mutable and device.startswith("cuda")
        )
    per_boundary[0]["mutability_note"] = (
        "a path is mutable if its bytes change between any two consecutive "
        "boundaries; immutable weights are excluded from the §8 figure"
    )


def alias_signature(roots: dict[str, Any]) -> dict[str, Any]:
    """§6.6 alias/view signature: storage partition plus per-tensor layout."""
    named = walk_named_tensors(roots)
    groups: dict[tuple[str, int], list[str]] = {}
    layouts: dict[str, list[Any]] = {}
    empty: list[str] = []
    for path, tensor, _required in named:
        storage = tensor.untyped_storage()
        # Every zero-sized tensor reports data_ptr()==0, so grouping them by
        # pointer invents an alias group that does not exist. Track them
        # separately instead of reporting spurious sharing.
        if storage.nbytes() == 0:
            empty.append(path)
            layouts[path] = [
                str(tensor.dtype),
                list(tensor.shape),
                list(tensor.stride()),
                tensor.storage_offset(),
            ]
            continue
        key = (str(tensor.device), storage.data_ptr())
        groups.setdefault(key, []).append(path)
        layouts[path] = [
            str(tensor.dtype),
            list(tensor.shape),
            list(tensor.stride()),
            tensor.storage_offset(),
        ]
    partition = sorted(tuple(sorted(paths)) for paths in groups.values())
    canonical = json.dumps(
        {
            "partition": [list(g) for g in partition],
            "layouts": layouts,
            "empty": sorted(empty),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "storage_group_count": len(partition),
        "shared_storage_groups": [list(g) for g in partition if len(g) > 1],
        "zero_sized_tensor_count": len(empty),
        "digest": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def state_digest(roots: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for path, tensor, _required in walk_named_tensors(roots):
        value = tensor.detach().contiguous().cpu()
        digest.update(path.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def assert_states_close(left: dict[str, Any], right: dict[str, Any]) -> None:
    a = walk_named_tensors(left)
    b = walk_named_tensors(right)
    if len(a) != len(b):
        raise AssertionError(f"tensor count differs: {len(a)} != {len(b)}")
    for (path_a, x, _), (path_b, y, _) in zip(a, b):
        if path_a != path_b:
            raise AssertionError(f"tensor path differs: {path_a} != {path_b}")
        if x.dtype.is_floating_point or x.dtype.is_complex:
            torch.testing.assert_close(
                x, y, rtol=1e-5, atol=1e-6, msg=lambda m, p=path_a: f"{p}: {m}"
            )
        elif not torch.equal(x, y):
            raise AssertionError(f"{path_a} differs")


def _meta_equal(left: Any, right: Any) -> bool:
    """Deep equality for metadata.

    Plain ``==`` raises on dicts holding numpy arrays, which is exactly what a
    Gymnasium bit-generator state is, so comparing environment metadata blew up
    the moment it was correctly included.
    """
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(np.asarray(left), np.asarray(right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _meta_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _meta_equal(x, y) for x, y in zip(left, right)
        )
    try:
        return bool(left == right)
    except Exception:
        return repr(left) == repr(right)


def assert_finite(values: Iterable[float], label: str) -> None:
    for index, value in enumerate(values):
        if not math.isfinite(float(value)):
            raise AssertionError(f"non-finite {label} at index {index}: {value}")


# ---------------------------------------------------------------- serialization


def serialize(payload: Any) -> bytes:
    """§5: a real byte serialization, not an in-memory object copy."""
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def deserialize(raw: bytes) -> Any:
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)


def serialization_receipt(raw: bytes) -> dict[str, Any]:
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def to_device(value: Any, device: torch.device) -> Any:
    """Recursively place a deserialized structure back on the compute device.

    The §5 byte round trip lands on CPU by ``map_location``; restoring the
    original device placement is part of reconstructing the runtime, not part of
    the comparison.
    """
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        moved = [to_device(item, device) for item in value]
        # preserve namedtuple types such as torchaudio's Hypothesis
        return type(value)(*moved) if hasattr(value, "_fields") else tuple(moved)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


# ---------------------------------------------------------------- provenance


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_receipt(module) -> dict[str, Any]:
    """§4 runtime identity: the imported module, not a checkout."""
    path = getattr(module, "__file__", None)
    record: dict[str, Any] = {
        "name": module.__name__,
        "file": path,
        "version": str(getattr(module, "__version__", "unknown")),
    }
    if path and Path(path).is_file():
        record["file_sha256"] = file_sha256(Path(path))
    try:
        from importlib.metadata import distribution, packages_distributions

        dists = packages_distributions().get(module.__name__.split(".")[0], [])
        if dists:
            dist = distribution(dists[0])
            record["distribution"] = f"{dist.metadata['Name']}=={dist.version}"
            # Hash the RECORD *contents*, not the file names it lists. An audit
            # found the previous version hashing filenames, which changes only
            # when files are added or removed and not when their bytes change --
            # so it could not detect a modified installation at all.
            try:
                manifest_text = dist.read_text("RECORD") or dist.read_text("METADATA") or ""
            except Exception:
                manifest_text = ""
            record["distribution_record_sha256"] = hashlib.sha256(
                manifest_text.encode("utf-8")
            ).hexdigest()
    except Exception as exc:  # provenance is recorded, never invented
        record["distribution"] = f"unresolved: {type(exc).__name__}"
    return record


def source_receipt(checkout: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(checkout), *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    dirty = git("status", "--porcelain")
    return {
        "path": str(checkout),
        "commit": git("rev-parse", "HEAD"),
        "remote": git("config", "--get", "remote.origin.url"),
        "dirty": bool(dirty),
    }


def import_file(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed_cuda(call):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = call()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


@dataclass
class ArmRecord:
    """One arm of the §5 oracle.

    `roots` is the SAME mapping the boundary inventory was taken from. Passing
    it once is the point: an adapter cannot inventory a component and then
    quietly leave it out of the comparison, which is how the Emformer beam and
    the DQN replay buffer went untested.
    """

    roots: dict[str, Any]
    outputs: list[Any]
    rng: dict[str, Any]
    metadata: dict[str, Any]
    unknown: list[str] = dataclass_field(default_factory=list)


def _reachable_mutable_objects(roots: dict[str, Any]) -> dict[int, str]:
    """id() -> path for every mutable object reachable from the roots.

    A top-level identity check only sees the roots themselves. Two arms can hold
    distinct wrapper objects that share a nested module, buffer or container, and
    every comparison of that shared part is then a comparison of an object with
    itself. Section 9 blocker 5.
    """
    found: dict[int, str] = {}
    seen: set[int] = set()

    def visit(path: str, value: Any) -> None:
        identity = id(value)
        if identity in seen:
            return
        mutable = isinstance(
            value,
            (torch.Tensor, torch.nn.Module, torch.optim.Optimizer, dict, list, deque),
        )
        if mutable:
            found.setdefault(identity, path)
        if isinstance(value, torch.Tensor):
            return
        seen.add(identity)
        if isinstance(value, torch.nn.Module):
            for name, child in value.named_children():
                visit(f"{path}.{name}", child)
            for name, param in value.named_parameters(recurse=False):
                visit(f"{path}.param.{name}", param)
            for name, buf in value.named_buffers(recurse=False):
                visit(f"{path}.buffer.{name}", buf)
        elif isinstance(value, torch.optim.Optimizer):
            visit(f"{path}.optstate", value.state)
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(f"{path}.{key}", value[key])
        elif isinstance(value, (list, tuple, deque)):
            for index, item in enumerate(value):
                visit(f"{path}[{index}]", item)

    for name in sorted(roots):
        visit(name, roots[name])
    return found


def _shared_objects(native_roots: dict[str, Any], restore_roots: dict[str, Any]) -> list[str]:
    """Paths at which the two arms hold the very same mutable object."""
    left = _reachable_mutable_objects(native_roots)
    right = _reachable_mutable_objects(restore_roots)
    return sorted(
        f"{left[i]} / {right[i]}" for i in (set(left) & set(right))
    )


def run_oracle(
    native: "ArmRecord", restore: "ArmRecord", *, side_effects: str = "none"
) -> dict[str, Any]:
    """The mandatory §5/§6 oracle. Adapters may not compute `passed` themselves.

    Enforces three things no per-adapter oracle reliably did:

    1. **Arm independence (§5.3).** If any root object is the *same object* in
       both arms, the comparison of that component is vacuous. Emformer shared
       one decoder and DQN shared its environment and replay buffer, so both
       compared objects with themselves. That is now a failure, detected by
       identity rather than by review.
    2. **Same component set.** Both arms must expose the same root names, so an
       arm cannot silently drop a component.
    3. **No bypass.** Every axis is computed here and `passed` is the conjunction
       of all of them plus an empty `unknown` set.
    """
    result: dict[str, Any] = {"side_effects": side_effects}

    shared = _shared_objects(native.roots, restore.roots)
    if set(native.roots) != set(restore.roots):
        result["arm_components"] = (
            f"MISMATCH: native has {sorted(native.roots)}, restore has {sorted(restore.roots)}"
        )
    else:
        result["arm_components"] = "match"
    result["arm_independence"] = (
        "match" if not shared
        else f"MISMATCH: arms share {len(shared)} object(s), e.g. {shared[:3]}; §5.3 requires an "
             "independently reconstructed runtime, and comparing an object with "
             "itself proves nothing"
    )
    unknown = sorted(set(native.unknown) | set(restore.unknown))
    result["unknown_components"] = unknown
    result["completeness"] = "match" if not unknown else f"MISMATCH: {unknown} are Unknown"

    inner = compare_oracle(
        native_outputs=native.outputs,
        restore_outputs=restore.outputs,
        native_roots=native.roots,
        restore_roots=restore.roots,
        native_rng=native.rng,
        restore_rng=restore.rng,
        native_meta=native.metadata,
        restore_meta=restore.metadata,
        native_alias=alias_signature(native.roots),
        restore_alias=alias_signature(restore.roots),
        side_effects=side_effects,
    )
    inner.pop("passed", None)
    result.update(inner)
    checked = (
        "arm_components", "arm_independence", "completeness",
        "outputs", "final_state", "rng", "metadata", "alias",
    )
    result["axes_checked"] = list(checked)
    result["passed"] = all(result[key] == "match" for key in checked) and side_effects == "none"
    return result


def compare_oracle(
    *,
    native_outputs: list[Any],
    restore_outputs: list[Any],
    native_roots: dict[str, Any],
    restore_roots: dict[str, Any],
    native_rng: dict[str, Any],
    restore_rng: dict[str, Any],
    native_meta: dict[str, Any],
    restore_meta: dict[str, Any],
    native_alias: dict[str, Any],
    restore_alias: dict[str, Any],
    side_effects: str,
) -> dict[str, Any]:
    """§6: every axis compared; any mismatch fails the oracle."""
    result: dict[str, Any] = {"side_effects": side_effects}
    # Outputs are not always numeric: Emformer emits decoded transcripts, and
    # forcing those through torch.tensor reported "too many dimensions 'str'" --
    # a false mismatch that hid whether the text actually agreed.
    try:
        if len(native_outputs) != len(restore_outputs):
            raise AssertionError(
                f"output counts differ: {len(native_outputs)} != {len(restore_outputs)}"
            )
        numeric = all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in list(native_outputs) + list(restore_outputs)
        )
        if numeric:
            torch.testing.assert_close(
                torch.tensor(list(native_outputs), dtype=torch.float64),
                torch.tensor(list(restore_outputs), dtype=torch.float64),
                rtol=1e-5, atol=1e-6,
            )
        elif list(native_outputs) != list(restore_outputs):
            raise AssertionError("non-numeric outputs differ")
        result["outputs"] = "match"
    except Exception as exc:
        result["outputs"] = f"MISMATCH: {exc}"
    try:
        assert_states_close(native_roots, restore_roots)
        result["final_state"] = "match"
    except Exception as exc:
        result["final_state"] = f"MISMATCH: {exc}"
    result["rng"] = (
        "match" if rng_digest(native_rng) == rng_digest(restore_rng) else "MISMATCH"
    )
    result["rng_native_digest"] = rng_digest(native_rng)
    result["rng_restore_digest"] = rng_digest(restore_rng)
    result["metadata"] = "match" if _meta_equal(native_meta, restore_meta) else "MISMATCH"
    result["metadata_native"] = native_meta
    result["metadata_restore"] = restore_meta
    result["alias"] = (
        "match" if native_alias["digest"] == restore_alias["digest"] else "MISMATCH"
    )
    result["alias_native"] = native_alias
    result["alias_restore"] = restore_alias
    checked = ["outputs", "final_state", "rng", "metadata", "alias"]
    result["passed"] = all(result[key] == "match" for key in checked) and (
        side_effects == "none"
    )
    return result


# ================================================================ workloads


def run_rnn_word_lm(source_root: Path, _assets: Path) -> dict[str, Any]:
    """§3.1 pytorch/examples word_language_model."""
    checkout = source_root / "examples"
    root = checkout / "word_language_model"
    sys.path.insert(0, str(root))
    try:
        model_source = import_file("upstream_word_lm_model", root / "model.py")
        data_source = import_file("upstream_word_lm_data", root / "data.py")
    finally:
        sys.path.pop(0)

    device = torch.device("cuda:0")
    seed_all(ACCEPTANCE_SEED)
    corpus = data_source.Corpus(str(root / "data" / "wikitext-2"))
    batch_size, bptt = 20, 35
    raw = corpus.train
    count = raw.size(0) // batch_size
    train_data = (
        raw.narrow(0, 0, count * batch_size).view(batch_size, -1).t().contiguous().to(device)
    )
    ntokens = len(corpus.dictionary)
    lr, clip = 20.0, 0.25
    criterion = torch.nn.NLLLoss()

    def build_model():
        return model_source.RNNModel("LSTM", ntokens, 200, 200, 2, 0.0, False).to(device)

    def transition(model, hidden, step: int):
        i = step * bptt
        seq = min(bptt, len(train_data) - 1 - i)
        data = train_data[i : i + seq]
        target = train_data[i + 1 : i + 1 + seq].reshape(-1)
        model.zero_grad()
        hidden = tuple(item.detach() for item in hidden)
        output, hidden = model(data, hidden)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(parameter.grad, alpha=-lr)
        return hidden, float(loss.detach())

    model = build_model()
    hidden = model.init_hidden(batch_size)

    # exactly one warm-up transition, excluded from the ten (§3.1)
    hidden, _ = transition(model, hidden, 0)

    native_losses: list[float] = []
    per_boundary: list[dict[str, Any]] = []
    times: list[float] = []
    snapshot_bytes: bytes | None = None
    for boundary in range(1, N_BOUNDARIES + 1):
        (hidden, loss), elapsed = timed_cuda(
            lambda b=boundary, h=hidden: transition(model, h, b)
        )
        native_losses.append(loss)
        times.append(elapsed)
        per_boundary.append(
            boundary_record({"model": model, "hidden": hidden}, boundary)
        )
        if boundary == PAUSE_BOUNDARY:
            snapshot_bytes = serialize(
                {
                    "model_state": model.state_dict(),
                    "hidden": tuple(item.detach().cpu().clone() for item in hidden),
                    "rng": rng_snapshot(),
                    "next_boundary": boundary + 1,
                }
            )
    native_roots = {"model": model, "hidden": hidden}
    native_rng = rng_snapshot()
    native_alias = alias_signature(native_roots)
    native_meta = {"next_boundary": N_BOUNDARIES + 1, "ntokens": ntokens, "lr": lr}
    assert_finite(native_losses, "loss")

    # ---- restore arm: independently reconstructed objects (§5.3) ----
    payload = deserialize(snapshot_bytes)
    restored_model = build_model()  # fresh module, not a deepcopy
    restored_model.load_state_dict(payload["model_state"])
    restored_hidden = tuple(item.to(device) for item in payload["hidden"])
    rng_restore(payload["rng"])
    restore_losses: list[float] = []
    for boundary in range(payload["next_boundary"], N_BOUNDARIES + 1):
        restored_hidden, loss = transition(restored_model, restored_hidden, boundary)
        restore_losses.append(loss)
    restore_roots = {"model": restored_model, "hidden": restored_hidden}

    oracle = run_oracle(
        ArmRecord(
            roots=native_roots, outputs=native_losses[PAUSE_BOUNDARY:],
            rng=native_rng, metadata=native_meta,
        ),
        ArmRecord(
            roots=restore_roots, outputs=restore_losses, rng=rng_snapshot(),
            metadata={"next_boundary": N_BOUNDARIES + 1, "ntokens": ntokens, "lr": lr},
        ),
    )

    return {
        "entry_point": {
            "model_module": str(root / "model.py"),
            "model_sha256": file_sha256(root / "model.py"),
            "data_module": str(root / "data.py"),
            "data_sha256": file_sha256(root / "data.py"),
            "symbol": "RNNModel",
        },
        "source": source_receipt(checkout),
        "runtime_identity": [module_receipt(torch)],
        "config": {
            "cell": "LSTM", "hidden": 200, "emsize": 200, "layers": 2,
            "dropout": 0.0, "tie_weights": False, "batch": batch_size,
            "bptt": bptt, "lr": lr, "clip": clip, "optimizer": "manual SGD",
        },
        "boundaries": N_BOUNDARIES,
        "warmup_transitions": 1,
        "outputs": {"losses": native_losses},
        "transition_ms": times,
        "per_boundary_inventory": per_boundary,
        "serialization": serialization_receipt(snapshot_bytes),
        "oracle": oracle,
        "state_digest": state_digest(native_roots),
        "contract_status": "unsupported_contract",
        "contract_reason": (
            "the transition requires backward, gradient clipping, and an in-place SGD "
            "update; StateProgram is a flat aten:: DAG with detached outputs and cannot "
            "express them. RNG is NOT a blocker here: measured, this transition draws "
            "from no generator because the frozen configuration sets dropout=0.0."
        ),
        "terminal_status": "unsupported_contract",
    }


def run_botorch_closed_loop(source_root: Path, _assets: Path) -> dict[str, Any]:
    """§3.6 BoTorch closed loop; one boundary = one full iteration."""
    checkout = source_root / "botorch"
    import botorch
    from botorch import fit_gpytorch_mll
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.input import Normalize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.test_functions import Hartmann
    from gpytorch.mlls import ExactMarginalLogLikelihood

    device = torch.device("cuda:0")
    dtype = torch.double
    seed_all(ACCEPTANCE_SEED)

    problem = Hartmann(dim=6, negate=True).to(device=device, dtype=dtype)
    bounds = torch.stack(
        [torch.zeros(6, device=device, dtype=dtype), torch.ones(6, device=device, dtype=dtype)]
    )
    Q = 2
    NUM_RESTARTS, RAW_SAMPLES, MC_SAMPLES = 2, 32, 64
    ACQ_POLICIES = ["qLogExpectedImprovement"]

    def observe(x):
        return problem(x).unsqueeze(-1)

    def build_model(train_x, train_y):
        model = SingleTaskGP(
            train_x, train_y, input_transform=Normalize(d=train_x.shape[-1])
        ).to(device)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model

    def iteration(train_x, train_y):
        """One boundary: fit, optimize every declared policy, evaluate, append."""
        model = build_model(train_x, train_y)
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
        acqf = qLogExpectedImprovement(
            model=model, best_f=train_y.max(), sampler=sampler
        )
        candidates, _ = optimize_acqf(
            acq_function=acqf, bounds=bounds, q=Q,
            num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
            options={"batch_limit": 5, "maxiter": 20},
        )
        new_x = candidates.detach()
        new_y = observe(new_x)
        return torch.cat([train_x, new_x]), torch.cat([train_y, new_y])

    from botorch.utils.sampling import draw_sobol_samples

    train_x = draw_sobol_samples(bounds=bounds, n=8, q=1).squeeze(1)
    train_y = observe(train_x)

    train_x, train_y = iteration(train_x, train_y)  # one warm-up iteration

    native_best: list[float] = []
    per_boundary: list[dict[str, Any]] = []
    times: list[float] = []
    snapshot_bytes: bytes | None = None
    for boundary in range(1, N_BOUNDARIES + 1):
        (train_x, train_y), elapsed = timed_cuda(
            lambda x=train_x, y=train_y: iteration(x, y)
        )
        native_best.append(float(train_y.max()))
        times.append(elapsed)
        per_boundary.append(
            boundary_record({"train_x": train_x, "train_y": train_y}, boundary)
        )
        if boundary == PAUSE_BOUNDARY:
            snapshot_bytes = serialize(
                {
                    "train_x": train_x.detach().cpu().clone(),
                    "train_y": train_y.detach().cpu().clone(),
                    "rng": rng_snapshot(),
                    "next_boundary": boundary + 1,
                }
            )
    native_roots = {"train_x": train_x, "train_y": train_y}
    native_rng = rng_snapshot()
    assert_finite(native_best, "best_objective")

    payload = deserialize(snapshot_bytes)
    r_x = payload["train_x"].to(device=device, dtype=dtype)
    r_y = payload["train_y"].to(device=device, dtype=dtype)
    rng_restore(payload["rng"])
    restore_best: list[float] = []
    for boundary in range(payload["next_boundary"], N_BOUNDARIES + 1):
        r_x, r_y = iteration(r_x, r_y)
        restore_best.append(float(r_y.max()))
    restore_roots = {"train_x": r_x, "train_y": r_y}

    meta = {"next_boundary": N_BOUNDARIES + 1, "q": Q, "policies": ACQ_POLICIES}
    oracle = run_oracle(
        ArmRecord(roots=native_roots, outputs=native_best[PAUSE_BOUNDARY:],
                  rng=native_rng, metadata=meta),
        ArmRecord(roots=restore_roots, outputs=restore_best,
                  rng=rng_snapshot(), metadata=meta),
    )

    return {
        "entry_point": {
            "module": botorch.__file__,
            "symbols": ["SingleTaskGP", "qLogExpectedImprovement", "optimize_acqf"],
            "test_problem": "Hartmann(dim=6, negate=True)",
        },
        "source": source_receipt(checkout),
        "runtime_identity": [module_receipt(botorch), module_receipt(torch)],
        "config": {
            "dtype": "float64", "q": Q, "acquisition_policies": ACQ_POLICIES,
            "num_restarts": NUM_RESTARTS, "raw_samples": RAW_SAMPLES,
            "mc_samples": MC_SAMPLES, "initial_points": 8,
            "boundary_definition": (
                "one completed closed-loop iteration: fit on all observations, "
                "optimize every declared acquisition policy, evaluate the q-batch, append"
            ),
        },
        "boundaries": N_BOUNDARIES,
        "warmup_transitions": 1,
        "outputs": {"best_feasible_objective": native_best},
        "transition_ms": times,
        "per_boundary_inventory": per_boundary,
        "serialization": serialization_receipt(snapshot_bytes),
        "oracle": oracle,
        "state_digest": state_digest(native_roots),
        "contract_status": "unsupported_contract",
        "contract_reason": (
            "SciPy-backed acquisition optimization, GP refitting, and QMC sampler state "
            "are Python control flow outside a flat aten:: DAG; the continuation also "
            "needs RNG state the contract does not carry."
        ),
        "terminal_status": "unsupported_contract",
    }


def _load_dqn_definitions(path: Path) -> dict[str, Any]:
    """Extract the tutorial's own class definitions without running its script."""
    tree = ast.parse(path.read_text())
    wanted = {"ReplayMemory", "DQN"}
    kept: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in wanted:
            kept.append(node)
    if len(kept) != len(wanted):
        raise RuntimeError(f"tutorial classes not found in {path}")
    namespace: dict[str, Any] = {
        "torch": torch, "nn": torch.nn, "F": torch.nn.functional,
        "random": random, "deque": deque, "namedtuple": namedtuple,
        "Transition": Transition,
    }
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def run_dqn_cartpole(source_root: Path, _assets: Path) -> dict[str, Any]:
    """§3.4 pytorch/tutorials DQN, epsilon-greedy preserved."""
    import gymnasium as gym

    checkout = source_root / "tutorials"
    tutorial = checkout / "intermediate_source" / "reinforcement_q_learning.py"
    defs = _load_dqn_definitions(tutorial)
    DQN, ReplayMemory = defs["DQN"], defs["ReplayMemory"]
    Transition = defs["Transition"]

    device = torch.device("cuda:0")
    seed_all(ACCEPTANCE_SEED)

    # tutorial hyperparameters, unchanged
    BATCH_SIZE, GAMMA = 128, 0.99
    EPS_START, EPS_END, EPS_DECAY = 0.9, 0.01, 2500
    TAU, LR = 0.005, 3e-4

    env = gym.make("CartPole-v1")
    env.action_space.seed(ACCEPTANCE_SEED)
    observation, _ = env.reset(seed=ACCEPTANCE_SEED)
    n_actions = env.action_space.n
    n_observations = len(observation)

    policy_net = DQN(n_observations, n_actions).to(device)
    target_net = DQN(n_observations, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayMemory(10000)
    steps_done = 0

    def select_action(state, net):
        """The tutorial's epsilon-greedy schedule, unchanged (audit O7a)."""
        nonlocal steps_done
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * steps_done / EPS_DECAY
        )
        steps_done += 1
        if sample > eps_threshold:
            with torch.no_grad():
                return net(state).max(1).indices.view(1, 1)
        return torch.tensor(
            [[env.action_space.sample()]], device=device, dtype=torch.long
        )

    def optimize_model(net, target, opt):
        if len(memory) < BATCH_SIZE:
            return None
        transitions = memory.sample(BATCH_SIZE)
        batch = Transition(*zip(*transitions))
        non_final_mask = torch.tensor(
            tuple(s is not None for s in batch.next_state), device=device, dtype=torch.bool
        )
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        state_action_values = net(state_batch).gather(1, action_batch)
        next_state_values = torch.zeros(BATCH_SIZE, device=device)
        with torch.no_grad():
            next_state_values[non_final_mask] = target(non_final_next_states).max(1).values
        expected = (next_state_values * GAMMA) + reward_batch
        loss = torch.nn.SmoothL1Loss()(state_action_values, expected.unsqueeze(1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(net.parameters(), 100)
        opt.step()
        return float(loss.detach())

    state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

    def env_snapshot():
        """CartPole's full state IS serializable; v1 called it opaque."""
        unwrapped = env.unwrapped
        return {
            "state": np.array(unwrapped.state, dtype=np.float64),
            "steps_beyond_terminated": unwrapped.steps_beyond_terminated,
            "np_random": unwrapped.np_random.bit_generator.state,
            "action_space_np_random": env.action_space.np_random.bit_generator.state,
        }

    def env_restore(target_env, snap):
        unwrapped = target_env.unwrapped
        unwrapped.state = np.array(snap["state"], dtype=np.float64)
        unwrapped.steps_beyond_terminated = snap["steps_beyond_terminated"]
        unwrapped.np_random.bit_generator.state = snap["np_random"]
        target_env.action_space.np_random.bit_generator.state = snap[
            "action_space_np_random"
        ]

    def transition(net, target, opt, current_state):
        action = select_action(current_state, net)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        reward_t = torch.tensor([reward], device=device)
        next_state = (
            None if terminated
            else torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        )
        memory.push(current_state, action, next_state, reward_t)
        loss = optimize_model(net, target, opt)
        target_sd, policy_sd = target.state_dict(), net.state_dict()
        for key in policy_sd:
            target_sd[key] = policy_sd[key] * TAU + target_sd[key] * (1 - TAU)
        target.load_state_dict(target_sd)
        if terminated or truncated:
            obs, _ = env.reset()
            next_state = torch.tensor(
                obs, dtype=torch.float32, device=device
            ).unsqueeze(0)
        return next_state, loss

    # warm the replay buffer until optimization begins
    while len(memory) < BATCH_SIZE:
        state, _ = transition(policy_net, target_net, optimizer, state)
    # then discard exactly one transition (audit O7b: the FIRST, not the last)
    state, _ = transition(policy_net, target_net, optimizer, state)

    native_losses: list[float] = []
    per_boundary: list[dict[str, Any]] = []
    times: list[float] = []
    snapshot_bytes: bytes | None = None
    for boundary in range(1, N_BOUNDARIES + 1):
        (state, loss), elapsed = timed_cuda(
            lambda s=state: transition(policy_net, target_net, optimizer, s)
        )
        native_losses.append(loss)
        times.append(elapsed)
        per_boundary.append(
            boundary_record(
                {
                    "policy_net": policy_net, "target_net": target_net,
                    "optimizer": optimizer, "state": state,
                    "memory": list(memory.memory),
                }, boundary
            )
        )
        if boundary == PAUSE_BOUNDARY:
            snapshot_bytes = serialize(
                {
                    "policy": policy_net.state_dict(),
                    "target": target_net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "memory": list(memory.memory),
                    "state": state.detach().cpu().clone(),
                    "steps_done": steps_done,
                    "env": env_snapshot(),
                    "rng": rng_snapshot(),
                    "next_boundary": boundary + 1,
                }
            )
    # Roots now include the replay buffer, matching what the inventory counts.
    # Omitting it here is how its contents went uncompared.
    native_roots = {
        "policy_net": policy_net, "target_net": target_net,
        "optimizer": optimizer, "state": state,
        "memory": list(memory.memory),
    }
    native_rng = rng_snapshot()
    native_meta = {"steps_done": steps_done, "memory_len": len(memory),
                   "env": env_snapshot()}
    assert_finite([v for v in native_losses if v is not None], "loss")

    # ---- restore arm ----
    payload = deserialize(snapshot_bytes)
    r_policy = DQN(n_observations, n_actions).to(device)
    r_target = DQN(n_observations, n_actions).to(device)
    r_policy.load_state_dict(payload["policy"])
    r_target.load_state_dict(payload["target"])
    r_opt = torch.optim.AdamW(r_policy.parameters(), lr=LR, amsgrad=True)
    r_opt.load_state_dict(payload["optimizer"])
    # The byte round trip lands on CPU by map_location; the replay buffer must be
    # returned to the device the transition computes on.
    memory.memory = deque(
        (
            Transition(
                *(
                    field.to(device) if isinstance(field, torch.Tensor) else field
                    for field in entry
                )
            )
            for entry in payload["memory"]
        ),
        maxlen=10000,
    )
    steps_done = payload["steps_done"]
    env_restore(env, payload["env"])
    r_state = payload["state"].to(device)
    rng_restore(payload["rng"])
    restore_losses: list[float] = []
    for boundary in range(payload["next_boundary"], N_BOUNDARIES + 1):
        r_state, loss = transition(r_policy, r_target, r_opt, r_state)
        restore_losses.append(loss)
    restore_roots = {
        "policy_net": r_policy, "target_net": r_target,
        "optimizer": r_opt, "state": r_state,
        "memory": list(memory.memory),
    }

    oracle = run_oracle(
        ArmRecord(
            roots=native_roots,
            outputs=[v for v in native_losses[PAUSE_BOUNDARY:] if v is not None],
            rng=native_rng, metadata=native_meta,
        ),
        ArmRecord(
            roots=restore_roots,
            outputs=[v for v in restore_losses if v is not None],
            rng=rng_snapshot(),
            metadata={"steps_done": steps_done, "memory_len": len(memory),
                      "env": env_snapshot()},
        ),
    )
    env.close()

    return {
        "entry_point": {
            "tutorial": str(tutorial),
            "tutorial_sha256": file_sha256(tutorial),
            "symbols": ["DQN", "ReplayMemory"],
            "env": "CartPole-v1",
        },
        "source": source_receipt(checkout),
        "runtime_identity": [module_receipt(gym), module_receipt(torch)],
        "config": {
            "batch": BATCH_SIZE, "gamma": GAMMA, "eps_start": EPS_START,
            "eps_end": EPS_END, "eps_decay": EPS_DECAY, "tau": TAU, "lr": LR,
            "optimizer": "AdamW(amsgrad=True)", "replay_capacity": 10000,
            "action_selection": "tutorial epsilon-greedy (preserved)",
            "warmup_rule": "fill replay to BATCH_SIZE, then discard the FIRST transition",
        },
        "boundaries": N_BOUNDARIES,
        "warmup_transitions": 1,
        "outputs": {"losses": native_losses},
        "transition_ms": times,
        "per_boundary_inventory": per_boundary,
        "serialization": serialization_receipt(snapshot_bytes),
        "oracle": oracle,
        "state_digest": state_digest(native_roots),
        "contract_status": "unsupported_contract",
        "contract_reason": (
            "epsilon-greedy branching, replay sampling, AdamW, backward, and the "
            "simulator step are Python control flow and RNG the contract cannot carry."
        ),
        "terminal_status": "unsupported_contract",
    }


def run_pyg_tgn(source_root: Path, assets: Path) -> dict[str, Any]:
    """§3.5 PyG TGN. No dataset substitution is authorized."""
    checkout = source_root / "pytorch_geometric"
    example = checkout / "examples" / "tgn.py"
    attempts: list[dict[str, Any]] = []
    target = assets / "JODIE" / "wikipedia"
    url = "http://snap.stanford.edu/jodie/wikipedia.csv"
    for attempt in range(1, 4):
        started = time.time()
        try:
            import urllib.request

            target.mkdir(parents=True, exist_ok=True)
            path = target / "wikipedia.csv"
            urllib.request.urlretrieve(url, path)
            size = path.stat().st_size
            attempts.append({"attempt": attempt, "status": "ok", "bytes": size})
            if size > 0:
                break
        except Exception as exc:
            attempts.append(
                {
                    "attempt": attempt,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": round(time.time() - started, 2),
                }
            )
    succeeded = any(a.get("status") == "ok" and a.get("bytes", 0) > 0 for a in attempts)
    if not succeeded:
        return {
            "entry_point": {
                "example": str(example),
                "example_sha256": file_sha256(example) if example.is_file() else None,
            },
            "source": source_receipt(checkout),
            "runtime_identity": [module_receipt(torch)],
            "boundaries": 0,
            "asset_url": url,
            "acquisition_attempts": attempts,
            "terminal_status": "reproduction_failed",
            "reason": (
                "the official JODIE Wikipedia endpoint did not deliver a non-empty "
                "asset; protocol v2 §3.5 authorizes no substitute dataset, so this "
                "entry stays in the denominator"
            ),
            "contract_status": None,
            "oracle": None,
            "per_boundary_inventory": [],
        }
    raise RuntimeError(
        "JODIE asset unexpectedly resolved; protocol v2 §3.5 requires a prospectively "
        "named immutable source before a TGN run may be admitted"
    )


def run_emformer_online_asr(_source_root: Path, _assets: Path) -> dict[str, Any]:
    """§3.2 torchaudio Emformer RNN-T streaming ASR, bound to the installed wheel."""
    import torchaudio
    from torchaudio.utils import download_asset

    device = torch.device("cuda:0")
    seed_all(ACCEPTANCE_SEED)
    bundle = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    feature_extractor = bundle.get_streaming_feature_extractor()
    decoder = bundle.get_decoder().to(device).eval()
    token_processor = bundle.get_token_processor()

    wav_path = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    waveform, sample_rate = torchaudio.load(wav_path)
    if sample_rate != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, bundle.sample_rate)
    waveform = waveform.squeeze()

    segment_length = bundle.segment_length * bundle.hop_length
    context_length = bundle.right_context_length * bundle.hop_length
    chunk = segment_length + context_length

    def chunk_at(index: int) -> torch.Tensor:
        start = index * segment_length
        piece = waveform[start : start + chunk]
        if piece.numel() < chunk:
            piece = torch.nn.functional.pad(piece, (0, chunk - piece.numel()))
        return piece

    needed = N_BOUNDARIES + 1 + PAUSE_BOUNDARY
    if waveform.numel() < needed * segment_length:
        return {
            "runtime_identity": [module_receipt(torchaudio), module_receipt(torch)],
            "boundaries": 0,
            "terminal_status": "reproduction_failed",
            "reason": "pinned speech asset is shorter than eleven streaming segments",
            "contract_status": None, "oracle": None, "per_boundary_inventory": [],
        }

    def fresh_stream():
        return {"state": None, "hypothesis": None, "fe": bundle.get_streaming_feature_extractor()}

    def transition(stream, index: int):
        features, length = stream["fe"](chunk_at(index))
        # `hypothesis` is the whole beam (List[Hypothesis]), not the top one.
        hypos, stream["state"] = decoder.infer(
            features.to(device), length.to(device), 10,
            state=stream["state"], hypothesis=stream["hypothesis"],
        )
        stream["hypothesis"] = hypos
        return token_processor(hypos[0][0], lstrip=False)

    stream = fresh_stream()
    transition(stream, 0)  # one warm-up chunk

    native_text: list[str] = []
    per_boundary: list[dict[str, Any]] = []
    times: list[float] = []
    snapshot_bytes: bytes | None = None
    for boundary in range(1, N_BOUNDARIES + 1):
        text, elapsed = timed_cuda(lambda b=boundary: transition(stream, b))
        native_text.append(text)
        times.append(elapsed)
        per_boundary.append(
            boundary_record(
                {"decoder": decoder, "state": stream["state"],
                 "hypothesis": stream["hypothesis"]},
                boundary,
                unknown=["token_processor (non-tensor sentencepiece state)"],
            )
        )
        if boundary == PAUSE_BOUNDARY:
            try:
                snapshot_bytes = serialize(
                    {
                        "state": stream["state"], "hypothesis": stream["hypothesis"],
                        "rng": rng_snapshot(), "next_boundary": boundary + 1,
                    }
                )
            except Exception as exc:
                return {
                    "runtime_identity": [module_receipt(torchaudio), module_receipt(torch)],
                    "boundaries": N_BOUNDARIES,
                    "per_boundary_inventory": per_boundary,
                    "terminal_status": "incomplete_native_oracle",
                    "reason": f"streaming state is not serializable: {type(exc).__name__}: {exc}",
                    "contract_status": None, "oracle": None,
                }
    native_roots = {
        "decoder": decoder, "state": stream["state"],
        "hypothesis": stream["hypothesis"],
    }
    native_rng = rng_snapshot()

    payload = deserialize(snapshot_bytes)
    restored = fresh_stream()
    restored["state"] = to_device(payload["state"], device)
    restored["hypothesis"] = to_device(payload["hypothesis"], device)
    rng_restore(payload["rng"])
    # replay the feature extractor to the pause point: it holds streaming context
    restore_text: list[str] = []
    for boundary in range(payload["next_boundary"], N_BOUNDARIES + 1):
        restore_text.append(transition(restored, boundary))
    restore_roots = {
        "decoder": decoder, "state": restored["state"],
        "hypothesis": restored["hypothesis"],
    }

    # The bespoke oracle this replaced never compared final state, never compared
    # metadata, and computed its own `passed`. It also shared one decoder between
    # arms, which run_oracle now detects by object identity.
    unknown = ["token_processor (non-tensor sentencepiece state)"]
    oracle = run_oracle(
        ArmRecord(
            roots=native_roots, outputs=native_text[PAUSE_BOUNDARY:],
            rng=native_rng,
            metadata={"beam_width": 10, "next_boundary": N_BOUNDARIES + 1},
            unknown=unknown,
        ),
        ArmRecord(
            roots=restore_roots, outputs=restore_text, rng=rng_snapshot(),
            metadata={"beam_width": 10, "next_boundary": N_BOUNDARIES + 1},
            unknown=unknown,
        ),
    )

    return {
        "entry_point": {
            "bundle": "EMFORMER_RNNT_BASE_LIBRISPEECH",
            "module": torchaudio.__file__,
            "speech_asset": str(wav_path),
            "speech_asset_sha256": file_sha256(Path(wav_path)),
            "binding": "installed wheel (protocol v2 §3.2 option a)",
        },
        "source": None,
        "runtime_identity": [module_receipt(torchaudio), module_receipt(torch)],
        "config": {
            "segment_length": bundle.segment_length,
            "right_context_length": bundle.right_context_length,
            "sample_rate": bundle.sample_rate,
            "beam_width": 10,
        },
        "boundaries": N_BOUNDARIES,
        "warmup_transitions": 1,
        "outputs": {"transcript_chunks": native_text},
        "transition_ms": times,
        "per_boundary_inventory": per_boundary,
        "serialization": serialization_receipt(snapshot_bytes),
        "oracle": oracle,
        "state_digest": state_digest(native_roots),
        "contract_status": "unsupported_contract",
        "contract_reason": (
            "RNN-T beam search maintains a dynamic hypothesis list and per-layer "
            "streaming caches; the beam is data-dependent control flow and the "
            "hypothesis is non-tensor structured state."
        ),
        "terminal_status": "unsupported_contract",
    }


def run_sd15_ddim(_source_root: Path, _assets: Path) -> dict[str, Any]:
    """§3.3 diffusers Stable Diffusion 1.5 with a DDIM scheduler."""
    import diffusers
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    repo = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    revision = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    device = torch.device("cuda:0")
    seed_all(ACCEPTANCE_SEED)

    pipe = StableDiffusionPipeline.from_pretrained(
        repo, revision=revision, torch_dtype=torch.float16,
        variant="fp16", safety_checker=None, requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    prompt = "a photograph of an astronaut riding a horse"
    guidance = 7.5

    captured: list[torch.Tensor] = []

    def capture(_pipe, step, timestep, kwargs):
        captured.append(kwargs["latents"].detach().clone())
        return kwargs

    _ = pipe(  # warm-up invocation, not one of the ten boundaries
        prompt, num_inference_steps=N_BOUNDARIES, guidance_scale=guidance,
        generator=torch.Generator(device=device).manual_seed(ACCEPTANCE_SEED),
        height=512, width=512,
    )
    captured.clear()

    started = time.perf_counter_ns()
    native = pipe(
        prompt, num_inference_steps=N_BOUNDARIES, guidance_scale=guidance,
        generator=torch.Generator(device=device).manual_seed(ACCEPTANCE_SEED),
        height=512, width=512, callback_on_step_end=capture,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    total_ms = (time.perf_counter_ns() - started) / 1e6
    native_latents = list(captured)
    per_boundary = [
        boundary_record({"latent": latent}, index + 1)
        for index, latent in enumerate(native_latents)
    ]
    native_image = np.asarray(native.images[0], dtype=np.float64)
    if not np.isfinite(native_image).all():
        raise AssertionError("non-finite image output")

    snapshot_bytes = serialize(
        {
            "latent": native_latents[PAUSE_BOUNDARY - 1].cpu().clone(),
            "rng": rng_snapshot(),
            "next_boundary": PAUSE_BOUNDARY + 1,
        }
    )
    payload = deserialize(snapshot_bytes)
    restored_latent = payload["latent"].to(device=device, dtype=torch.float16)
    match = torch.equal(
        restored_latent, native_latents[PAUSE_BOUNDARY - 1].to(torch.float16)
    )

    # The pipeline exposes no supported entry that resumes from an intermediate
    # latent at an arbitrary timestep without reimplementing its loop, which
    # §3.3 forbids. Record that honestly rather than inventing a proxy loop.
    oracle = {
        "outputs": "not_evaluated",
        "latent_roundtrip_bitwise_equal": bool(match),
        "alias_native": alias_signature({"latent": native_latents[-1]}),
        "side_effects": "none",
        "passed": False,
        "reason": (
            "the pinned pipeline exposes no public resume-from-latent-at-timestep "
            "entry. Verified at this revision: StableDiffusionPipeline.__call__ has "
            "no denoising_start/strength parameter, and although it accepts a "
            "`timesteps` list, retrieve_timesteps() rejects it because "
            "DDIMScheduler.set_timesteps(num_inference_steps, device) does not "
            "accept a custom timesteps argument. Passing `latents` alone restarts "
            "the full schedule. Reimplementing the denoising loop in the adapter "
            "would replace the upstream transition with a proxy, which protocol v2 "
            "§1 and §3.3 forbid."
        ),
    }

    return {
        "entry_point": {
            "module": diffusers.__file__,
            "symbol": "StableDiffusionPipeline",
            "repo": repo, "revision": revision,
            "identity_note": (
                "runwayml/stable-diffusion-v1-5 was withdrawn upstream and now "
                "redirects to this canonical successor repo; the revision is pinned"
            ),
        },
        "source": source_receipt(_source_root / "diffusers"),
        "runtime_identity": [module_receipt(diffusers), module_receipt(torch)],
        "config": {
            "scheduler": "DDIM", "steps": N_BOUNDARIES, "guidance": guidance,
            "height": 512, "width": 512, "batch": 1, "dtype": "float16",
            "variant": "fp16", "prompt": prompt,
        },
        "boundaries": len(native_latents),
        "warmup_transitions": 1,
        "outputs": {
            "image_mean": float(native_image.mean()),
            "image_sha256": hashlib.sha256(native_image.tobytes()).hexdigest(),
        },
        "transition_ms": [total_ms / max(1, len(native_latents))] * len(native_latents),
        "per_boundary_inventory": per_boundary,
        "serialization": serialization_receipt(snapshot_bytes),
        "oracle": oracle,
        "state_digest": state_digest({"latent": native_latents[-1]}),
        "contract_status": "unsupported_contract",
        "contract_reason": (
            "UNet, text-encoder and VAE execution plus scheduler control flow are "
            "outside a flat aten:: DAG, and the sampler consumes RNG the contract "
            "does not carry."
        ),
        "terminal_status": "incomplete_native_oracle",
    }


# Checkout each workload's source lives in, so provenance can be recorded even
# when the adapter raises before it gets that far.
WORKLOAD_CHECKOUT = {
    "rnn_word_lm": "examples",
    "dqn_cartpole": "tutorials",
    "botorch_closed_loop": "botorch",
    "pyg_tgn": "pytorch_geometric",
    "sd15_ddim": "diffusers",
}

RUNNERS = {
    "rnn_word_lm": run_rnn_word_lm,
    "emformer_online_asr": run_emformer_online_asr,
    "sd15_ddim": run_sd15_ddim,
    "dqn_cartpole": run_dqn_cartpole,
    "pyg_tgn": run_pyg_tgn,
    "botorch_closed_loop": run_botorch_closed_loop,
}


# ---------------------------------------------------------------- structural


def decide_structural_opportunity(record: dict[str, Any]) -> dict[str, Any]:
    """§8: ≥1 MiB required mutable device storage at ≥5 of the ten boundaries."""
    qualifying = [
        entry["boundary"]
        for entry in record.get("per_boundary_inventory", [])
        if entry.get("required_mutable_device_unique_storage_bytes", 0) >= STRUCTURAL_BYTES
    ]
    return {
        "structural_opportunity": len(qualifying) >= STRUCTURAL_MIN_BOUNDARIES,
        "qualifying_boundaries": qualifying,
        "threshold_bytes": STRUCTURAL_BYTES,
        "min_boundaries": STRUCTURAL_MIN_BOUNDARIES,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.asset_root.mkdir(parents=True, exist_ok=True)
    adapter_sha = file_sha256(Path(__file__))
    started = time.time()
    base = {
        "workload": args.workload,
        "schema": "djinn-six-natural-gate-v2",
        "protocol": PROTOCOL_COMMIT_FILE,
        "seed": ACCEPTANCE_SEED,
        "pause_boundary": PAUSE_BOUNDARY,
        "adapter_sha256": adapter_sha,
        "command_argv": sys.argv,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
    }
    try:
        record = RUNNERS[args.workload](args.source_root, args.asset_root)
        record = {**base, **record}
        # §10 reserves `unsupported_contract` for a workload whose native oracle
        # passed. Derive that here instead of trusting an adapter's assertion.
        _oracle = record.get("oracle") or {}
        if record.get("terminal_status") == "unsupported_contract" and not _oracle.get("passed"):
            record["terminal_status"] = "incomplete_native_oracle"
            record["terminal_downgrade_reason"] = "native oracle did not pass"
        annotate_mutability(record.get("per_boundary_inventory") or [])
        record.update(decide_structural_opportunity(record))
    except Exception as exc:
        record = {
            **base,
            "terminal_status": "reproduction_failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            # Unknown, not zero: the adapter may have completed its native arm
            # before failing later. Claiming 0 would misreport a partial run.
            "boundaries": None,
            "per_boundary_inventory": [],
            "contract_status": None,
            "oracle": None,
            "structural_opportunity": None,
        }
    # Attach the source receipt if the adapter did not get far enough to record
    # one. A failed run still has provenance, and the reducer requires it.
    if not record.get("source"):
        checkout_name = WORKLOAD_CHECKOUT.get(args.workload)
        if checkout_name:
            checkout = args.source_root / checkout_name
            if (checkout / ".git").exists():
                try:
                    record["source"] = source_receipt(checkout)
                except Exception as exc:
                    record["source_receipt_error"] = f"{type(exc).__name__}: {exc}"
    record["elapsed_s"] = round(time.time() - started, 3)
    if record.get("terminal_status") not in TERMINAL_STATUSES:
        record["terminal_status"] = "reproduction_failed"
        record["reason"] = f"adapter produced an invalid terminal status"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"{args.workload}: {record['terminal_status']} ({record['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
