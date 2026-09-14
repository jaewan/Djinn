"""Typed, non-pickle continuation bundles: `djinn.continuation/v4`.

DDR-1 step 1. This module implements the state half of the continuation
contract: an explicit unique-storage graph, alias/view reconstruction rules, and
a closed metadata type system. It deliberately does NOT execute anything; the
registered-transition half is a later step.

Shape follows `djinn.server.state_transfer` (canonical JSON header + contiguous
payload, per-entry checksum, whole-bundle digest) with one structural change: the
payload unit is a **storage**, not a tensor. Tensors are recorded as views over
storages, so two tensors that shared one allocation still share one after a
restore, and the bytes are carried once.

Integrity model (v2). The whole-bundle digest covers the **header alone**. The
header records a digest for every storage, so a payload change alters a storage
digest, alters the header, and alters the bundle digest: the payload is bound
**transitively**, not directly. This is what makes one hash pass over the bytes
sufficient where v1 needed two, but it carries a precondition that v1 did not:

    the digest binds the payload only in conjunction with validation.

So validation is mandatory on every path that accepts a bundle from outside this
process. `decode_continuation` and `restore_continuation` validate
unconditionally and are the only public entry points. `materialize_continuation`
is private, skips validation, and may be called only at a site where validation
has just succeeded on the same bundle. Making validation optional on a public
entry point would silently void the integrity of the whole contract.

Design points that are load-bearing, each traceable to a measurement:

* Storage bytes are copied out of caller memory at build time, so a later
  mutation of the caller's tensor cannot reach the bundle (caller isolation,
  DDR §4 D1 / INV-4).
* A restore allocates each storage once and rebuilds every tensor with
  ``set_``/``as_strided`` semantics, so the alias partition and every
  ``(dtype, shape, stride, storage_offset)`` survive (INV-3). The word LM holds
  eight LSTM parameters in one storage; a value-only copy turns that into eight.
* Zero-byte storages are given distinct identities rather than being grouped by
  pointer. Every zero-sized tensor reports ``data_ptr() == 0``, so grouping by
  pointer invents sharing that does not exist (results memo O5 correction).
* Metadata uses a closed type system and never pickles. Anything outside it is
  refused rather than smuggled through.
* ``generators_consumed`` is declared and refused. RNG is not carried by this
  contract, and a transition that needs it must fail closed rather than run
  silently without it (DDR §7 D4 / INV-8).

Two asymmetries that reliably bite adapter authors, documented because both cost
real debugging time in this project:

* **``TensorRef`` is an encode-side type only.** You pass a ``TensorRef`` into
  metadata when *building*; the decode side resolves it into the tensor it
  names, so a restored metadata tree -- and therefore everything a registered
  transition receives -- contains **tensors, never refs**. Reload code written
  against ``isinstance(value, TensorRef)`` silently does nothing. Worse,
  ``torch.Tensor`` has a ``.name`` attribute equal to ``None``, so
  ``tensors[ref.name]`` degrades to ``tensors[None]`` and raises ``KeyError:
  None`` instead of pointing at the mistake.

* **A continuation may not span device classes** unless the caller opts in.
  This catches a case that is easy to walk into: an optimizer's state is *not*
  uniformly on the compute device. ``torch.optim.AdamW`` keeps ``step`` as a
  0-dim **CPU** tensor while ``exp_avg``/``exp_avg_sq`` live on the GPU, so a
  naive capture of ``opt.state_dict()`` spans classes and is refused. Carry
  0-dim scalars as metadata floats and rebuild them on reload; the refusal is
  correct, because flattening would change placement semantics silently.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
import copy
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import torch

from .dtype_registry import UnsupportedDtypeError, resolve_torch_dtype

CONTINUATION_SCHEMA = "djinn.continuation/v4"
_LEGACY_CONTINUATION_SCHEMAS = frozenset({"djinn.continuation/v3"})


# --------------------------------------------------- hashing and staging
#
# Frozen constants, all measured rather than chosen: experiments/
# djinn_pinned_and_hashing_v1.md.
_HASH_WORKERS = 8          # 8 threads = 2.50x; 16 measures WORSE (1.73x)
_HASH_MIN_PAYLOAD = 262144  # below this, pool overhead exceeds the saving
_PIN_BUCKET = 1 << 20       # round pinned requests to 1 MiB; see _pinned_staging
_hash_pool: Optional["ThreadPoolExecutor"] = None
# Thread-local, NOT global. The staging buffer is handed out and written into,
# so a shared cache would let two concurrent builds of the same size silently
# corrupt each other -- a regression against the previous behaviour of
# allocating a fresh buffer every time. Reuse is per thread; the race is not
# possible by construction rather than by lock discipline.
_pinned_local = threading.local()

# Thread-locality buys safety and costs a bound: the footprint now scales with
# thread count, and pinned memory is a GLOBAL, unswappable,
# fragmentation-inducing resource that PyTorch's caching host allocator never
# returns to the OS. So the accounting is global even though the buffers are
# not. At the cap the staging helper degrades to pageable -- slower, always
# correct, and it stops a many-threaded host pinning without limit.
_PINNED_CAP_BYTES = 256 * 1024**2
_pinned_lock = threading.Lock()
_pinned_total_bytes = 0


def _pinned_reserve(nbytes: int) -> bool:
    global _pinned_total_bytes
    with _pinned_lock:
        if _pinned_total_bytes + nbytes > _PINNED_CAP_BYTES:
            return False
        _pinned_total_bytes += nbytes
        return True


def _pinned_release(nbytes: int) -> None:
    global _pinned_total_bytes
    with _pinned_lock:
        _pinned_total_bytes = max(0, _pinned_total_bytes - nbytes)


def pinned_bytes_in_use() -> int:
    """Pinned bytes this module holds. Exposed so a host can observe the bound."""
    with _pinned_lock:
        return _pinned_total_bytes


def _get_hash_pool():
    """A bounded, lazily created pool, reset in forked children.

    A library that spawns threads owes the process two things: a bound, and
    correct behaviour across fork. A forked child inherits the parent's pool
    object but none of its threads, so without the fork hook the first digest
    in a child would hang.
    """
    global _hash_pool
    if _hash_pool is None:
        from concurrent.futures import ThreadPoolExecutor

        _hash_pool = ThreadPoolExecutor(
            max_workers=_HASH_WORKERS, thread_name_prefix="djinn-digest"
        )
    return _hash_pool


def _reset_after_fork() -> None:
    global _hash_pool, _pinned_local, _pinned_total_bytes
    _hash_pool = None
    _pinned_local = threading.local()
    _pinned_total_bytes = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _pinned_staging(nbytes: int) -> torch.Tensor:
    """A page-locked host buffer, cached by exact size and reused.

    Pinned staging is worth 4.1x on the device->host leg (0.746 -> 0.181 ms for
    4.16 MiB) but only if the buffer is reused: a cold pinned allocation costs
    ~110 ms against ~0.02 ms warm. Keyed on the exact size because the caching
    host allocator segments, so near-miss sizes waste reserved memory -- and it
    never returns pinned memory to the OS, which is why this cache is bounded
    and why we do not simply pin every buffer we ever see.
    """
    if not torch.cuda.is_available() or nbytes == 0:
        return torch.empty(nbytes, dtype=torch.uint8)
    # Bucket the request. Keying on the exact size looks right and is badly
    # wrong for this workload: an Emformer continuation grows ~48.6 KiB per
    # boundary, so an exact key is a *new* key on every single call, and a
    # first-encounter pinned allocation costs 13-22 ms -- an order of magnitude
    # worse than the 0.57 ms this cache exists to save. Rounding to 1 MiB lets a
    # growing payload reuse one buffer for ~21 boundaries.
    bucket = ((nbytes + _PIN_BUCKET - 1) // _PIN_BUCKET) * _PIN_BUCKET
    cache = getattr(_pinned_local, "cache", None)
    if cache is None:
        cache = _pinned_local.cache = {}
    buffer = cache.get(bucket)
    if buffer is None:
        if len(cache) >= 4:  # per-thread bucket bound
            _, evicted = cache.popitem()
            _pinned_release(evicted.numel())
        if not _pinned_reserve(bucket):
            return torch.empty(nbytes, dtype=torch.uint8)   # at the global cap
        try:
            buffer = torch.empty(bucket, dtype=torch.uint8, pin_memory=True)
        except RuntimeError:
            # Pinned memory is a finite system resource; degrade, never fail.
            _pinned_release(bucket)
            return torch.empty(nbytes, dtype=torch.uint8)
        cache[bucket] = buffer
    # A view of exactly the requested length: callers index it and take
    # `.numpy()` on it, so it must not be longer than they asked for.
    return buffer[:nbytes]


def _digest_ranges(buffer, ranges: list[tuple[int, int]]) -> list[str]:
    """Digest each (offset, size) range, in order, exactly as serial would.

    Parallel above a payload threshold: the work is concentrated (44 storages
    over 4 KB hold 97% of the bytes), so byte-balanced contiguous runs split it
    evenly. Scaling tops out near 2.5x because Python holds the GIL between the
    segments where hashlib releases it -- hence 8 workers and not 72.
    """
    total = sum(size for _, size in ranges)
    if total < _HASH_MIN_PAYLOAD or len(ranges) < _HASH_WORKERS:
        return [_digest(buffer[start : start + size]) for start, size in ranges]

    target, runs, current, accumulated = total / _HASH_WORKERS, [], [], 0
    for start, size in ranges:
        current.append((start, size))
        accumulated += size
        if accumulated >= target and len(runs) < _HASH_WORKERS - 1:
            runs.append(current)
            current, accumulated = [], 0
    if current:
        runs.append(current)

    def run_one(chunk):
        return [_digest(buffer[start : start + size]) for start, size in chunk]

    # `map` re-raises worker exceptions on iteration, so a failure propagates
    # rather than being swallowed into a partial digest list.
    return [value for part in _get_hash_pool().map(run_one, runs) for value in part]


def _digest(data) -> str:
    """The bundle's digest primitive, named once so it is measurable.

    SHA-256, and deliberately still SHA-256. Transport experiment v2 §4B
    permitted a move to BLAKE2b-256 on the expectation that it was roughly
    twice as fast. Measured on this machine it is **1.6x slower**: CPython
    resolves ``hashlib.sha256`` to OpenSSL (``_hashlib.HASH``, hardware
    SHA extensions, 1.15-1.38 GB/s) but ``hashlib.blake2b`` to its own bundled
    reference implementation (``_blake2.blake2b``, 0.72 GB/s). The permitted
    change was therefore declined; a protocol sets the ceiling on what may
    change, never a requirement to change it.
    """
    return hashlib.sha256(data).hexdigest()

# Closed metadata type system (DDR §8.3).
_METADATA_TAGS = {"null", "bool", "int", "float", "str", "bytes", "list", "record", "tensor_ref"}

# Resource bounds. Every one is enforced at BOTH build and decode: a decoder
# that trusts its input has no bound at all, and decode is the hostile side.
MAX_STORAGES = 4096
MAX_TENSORS = 8192
MAX_PAYLOAD_BYTES = 4 * 1024**3
MAX_METADATA_DEPTH = 32
MAX_METADATA_NODES = 1_000_000
MAX_COLLECTION_ITEMS = 1_048_576
MAX_STRING_BYTES = 1024 * 1024
MAX_BYTES_VALUE = 64 * 1024 * 1024


class InvalidContinuationBundle(ValueError):
    """A bundle failed schema, consistency, or safety validation."""


class UnsupportedContinuationState(InvalidContinuationBundle):
    """The bundle declares state this contract deliberately does not carry."""


@dataclass(frozen=True)
class ContinuationBundle:
    schema: str
    session_id: str
    continuation_id: str
    version: int
    storages: tuple[dict, ...]
    tensors: tuple[dict, ...]
    metadata: dict
    generators_consumed: tuple[str, ...]
    unknown: tuple[str, ...]
    payload: bytes
    digest: str
    # v3 (DDR-2): the transition digest that produced this continuation, or None
    # for a seeded one. Recorded and exposed; enforcement is the caller's, via an
    # optional `expected_producer` on the request. None means "unknown", never
    # "invalid" -- a seeded continuation has no producer and must stay valid.
    produced_by: Optional[str] = None

    @property
    def charged_bytes(self) -> int:
        """Unique storage bytes, counted once (INV-5).

        This is the number an aliasing workload makes non-trivial: eight LSTM
        parameters over one storage are charged once, not eight times.
        """
        return sum(int(entry["nbytes"]) for entry in self.storages)


# --------------------------------------------------------------- metadata


class _Budget:
    """Bounds a metadata tree so decoding hostile input cannot exhaust memory."""

    __slots__ = ("nodes",)

    def __init__(self) -> None:
        self.nodes = 0

    def spend(self, path: str) -> None:
        self.nodes += 1
        if self.nodes > MAX_METADATA_NODES:
            raise InvalidContinuationBundle(
                f"metadata exceeds {MAX_METADATA_NODES} nodes at {path}"
            )


def _check_depth(depth: int, path: str) -> None:
    if depth > MAX_METADATA_DEPTH:
        raise InvalidContinuationBundle(
            f"metadata nests deeper than {MAX_METADATA_DEPTH} at {path}"
        )


def _encode_metadata(
    value: Any,
    tensor_names: frozenset[str],
    path: str = "$",
    depth: int = 0,
    budget: Optional["_Budget"] = None,
) -> dict:
    budget = budget if budget is not None else _Budget()
    budget.spend(path)
    _check_depth(depth, path)
    if value is None:
        return {"t": "null"}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": int(value)}
    if isinstance(value, float):
        # Metadata is the control plane -- scores, thresholds, counters. A
        # non-finite value there is a numerical failure, not a legitimate
        # payload, so it fails closed. Tensor *values* are the data plane and
        # may legitimately hold -inf; see `require_finite_tensors`.
        if not math.isfinite(value):
            raise InvalidContinuationBundle(
                f"metadata at {path} is non-finite ({value!r}); the continuation "
                "contract does not carry non-finite control values"
            )
        return {"t": "float", "v": repr(float(value))}
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_STRING_BYTES:
            raise InvalidContinuationBundle(f"metadata string at {path} exceeds the size limit")
        return {"t": "str", "v": value}
    if isinstance(value, (bytes, bytearray)):
        if len(value) > MAX_BYTES_VALUE:
            raise InvalidContinuationBundle(f"metadata bytes at {path} exceed the size limit")
        return {"t": "bytes", "v": bytes(value).hex()}
    if isinstance(value, TensorRef):
        if value.name not in tensor_names:
            raise InvalidContinuationBundle(
                f"metadata at {path} references unknown tensor {value.name!r}"
            )
        return {"t": "tensor_ref", "v": value.name}
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_COLLECTION_ITEMS:
            raise InvalidContinuationBundle(f"metadata list at {path} exceeds the item limit")
        return {
            "t": "list",
            "v": [
                _encode_metadata(item, tensor_names, f"{path}[{index}]", depth + 1, budget)
                for index, item in enumerate(value)
            ],
        }
    if isinstance(value, Mapping):
        if len(value) > MAX_COLLECTION_ITEMS:
            raise InvalidContinuationBundle(f"metadata record at {path} exceeds the field limit")
        encoded = {}
        for key in sorted(value, key=str):
            if not isinstance(key, str):
                raise InvalidContinuationBundle(
                    f"metadata record keys must be strings at {path}, got {type(key).__name__}"
                )
            encoded[key] = _encode_metadata(
                value[key], tensor_names, f"{path}.{key}", depth + 1, budget
            )
        return {"t": "record", "v": encoded}
    if isinstance(value, torch.Tensor):
        raise InvalidContinuationBundle(
            f"metadata at {path} holds a raw tensor; use TensorRef(name) so the "
            "storage graph stays authoritative"
        )
    raise InvalidContinuationBundle(
        f"metadata at {path} has unsupported type {type(value).__name__}; the "
        "continuation metadata schema is closed and never pickles"
    )


def _decode_metadata(
    node: Any,
    tensors: Mapping[str, torch.Tensor],
    path: str = "$",
    depth: int = 0,
    budget: Optional["_Budget"] = None,
) -> Any:
    budget = budget if budget is not None else _Budget()
    budget.spend(path)
    _check_depth(depth, path)
    if not isinstance(node, dict) or "t" not in node:
        raise InvalidContinuationBundle(f"metadata at {path} is not a tagged node")
    tag = node["t"]
    if tag not in _METADATA_TAGS:
        raise InvalidContinuationBundle(f"metadata at {path} has unknown tag {tag!r}")
    if tag == "null":
        return None
    if tag == "bool":
        if not isinstance(node.get("v"), bool):
            raise InvalidContinuationBundle(f"metadata at {path} is not a bool")
        return node["v"]
    if tag == "int":
        value = node.get("v")
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidContinuationBundle(f"metadata at {path} is not an int")
        return value
    if tag == "float":
        try:
            decoded = float(node["v"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidContinuationBundle(f"metadata at {path} is not a float") from exc
        if not math.isfinite(decoded):
            raise InvalidContinuationBundle(
                f"metadata at {path} decodes to a non-finite value ({decoded!r})"
            )
        return decoded
    if tag == "str":
        if not isinstance(node.get("v"), str):
            raise InvalidContinuationBundle(f"metadata at {path} is not a string")
        if len(node["v"].encode("utf-8")) > MAX_STRING_BYTES:
            raise InvalidContinuationBundle(f"metadata string at {path} exceeds the size limit")
        return node["v"]
    if tag == "bytes":
        try:
            decoded_bytes = bytes.fromhex(node["v"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidContinuationBundle(f"metadata at {path} is not hex bytes") from exc
        if len(decoded_bytes) > MAX_BYTES_VALUE:
            raise InvalidContinuationBundle(f"metadata bytes at {path} exceed the size limit")
        return decoded_bytes
    if tag == "tensor_ref":
        name = node.get("v")
        if name not in tensors:
            raise InvalidContinuationBundle(
                f"metadata at {path} references unknown tensor {name!r}"
            )
        return tensors[name]
    if tag == "list":
        items = node.get("v")
        if not isinstance(items, list):
            raise InvalidContinuationBundle(f"metadata at {path} is not a list")
        if len(items) > MAX_COLLECTION_ITEMS:
            raise InvalidContinuationBundle(f"metadata list at {path} exceeds the item limit")
        return [
            _decode_metadata(item, tensors, f"{path}[{index}]", depth + 1, budget)
            for index, item in enumerate(items)
        ]
    record = node.get("v")
    if not isinstance(record, dict):
        raise InvalidContinuationBundle(f"metadata at {path} is not a record")
    if len(record) > MAX_COLLECTION_ITEMS:
        raise InvalidContinuationBundle(f"metadata record at {path} exceeds the field limit")
    return {
        key: _decode_metadata(record[key], tensors, f"{path}.{key}", depth + 1, budget)
        for key in sorted(record)
    }


@dataclass(frozen=True)
class TensorRef:
    """A metadata reference to a tensor held in the storage graph."""

    name: str


# --------------------------------------------------------------- helpers


def _element_size(dtype: torch.dtype) -> int:
    return torch.empty(0, dtype=dtype).element_size()


def _storage_view(tensor: torch.Tensor) -> torch.Tensor:
    """A uint8 view over a tensor's whole backing storage, without copying."""
    storage = tensor.untyped_storage()
    nbytes = storage.nbytes()
    view = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    if nbytes:
        view.set_(storage, 0, (nbytes,), (1,))
    return view


def _storage_bytes(tensor: torch.Tensor) -> bytes:
    """Copy a tensor's whole backing storage out of caller memory."""
    view = _storage_view(tensor)
    if view.numel() == 0:
        return b""
    # memoryview avoids the numpy materialisation and the redundant re-wrap of
    # an already-immutable bytes object.
    return memoryview(view.detach().cpu().numpy()).tobytes()


def _required_bytes(shape: Sequence[int], stride: Sequence[int], offset: int, esize: int) -> int:
    """Bytes a strided view reaches, so an out-of-extent view can be refused."""
    numel = 1
    for size in shape:
        numel *= size
    if numel == 0:
        return offset * esize
    last = offset
    for size, step in zip(shape, stride):
        last += (size - 1) * step
    return (last + 1) * esize


def _canonical_header(
    *,
    session_id: str,
    continuation_id: str,
    version: int,
    storages: Sequence[dict],
    tensors: Sequence[dict],
    metadata: dict,
    generators_consumed: Sequence[str],
    unknown: Sequence[str],
    produced_by: Optional[str] = None,
    schema: str = CONTINUATION_SCHEMA,
) -> bytes:
    return json.dumps(
        {
            "schema": schema,
            "session_id": session_id,
            "continuation_id": continuation_id,
            "version": version,
            "storages": list(storages),
            "tensors": list(tensors),
            "metadata": metadata,
            "generators_consumed": list(generators_consumed),
            "produced_by": produced_by,
            "unknown": list(unknown),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


# --------------------------------------------------------------- build


def _collect_tensor_storage_graph(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[list[dict], list[torch.Tensor], list[dict], int]:
    """Describe named tensors and collect each physical storage exactly once."""
    if not isinstance(tensors, Mapping) or not tensors:
        raise InvalidContinuationBundle("a continuation requires at least one tensor")
    if len(tensors) > MAX_TENSORS:
        raise InvalidContinuationBundle("continuation exceeds tensor limit")

    storage_ids: dict[Any, str] = {}
    storage_entries: list[dict] = []
    storage_sources: list[torch.Tensor] = []
    tensor_entries: list[dict] = []
    payload_size = 0
    for index, name in enumerate(sorted(tensors)):
        tensor = tensors[name]
        if not torch.is_tensor(tensor):
            raise InvalidContinuationBundle(f"{name!r} is not a tensor")
        if resolve_torch_dtype(str(tensor.dtype)) is None:
            raise UnsupportedDtypeError(f"{name!r} has unsupported dtype {tensor.dtype}")
        if any(step < 0 for step in tensor.stride()):
            raise InvalidContinuationBundle(
                f"{name!r} has a negative stride; as_strided cannot reconstruct it"
            )
        storage = tensor.untyped_storage()
        nbytes = storage.nbytes()
        # Zero-byte storages all report data_ptr()==0. Give each its own
        # identity instead of collapsing distinct empty tensors into one group.
        key = ("ptr", str(tensor.device), storage.data_ptr()) if nbytes else ("empty", index)
        storage_id = storage_ids.get(key)
        if storage_id is None:
            storage_id = f"s{len(storage_entries)}"
            storage_ids[key] = storage_id
            storage_entries.append({
                "storage_id": storage_id,
                "nbytes": nbytes,
                "device_class": tensor.device.type,
                "offset": payload_size,
                "sha256": None,
            })
            storage_sources.append(_storage_view(tensor))
            payload_size += nbytes
            if len(storage_entries) > MAX_STORAGES:
                raise InvalidContinuationBundle("continuation exceeds storage limit")
        tensor_entries.append({
            "name": name,
            "storage_id": storage_id,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset(),
            "requires_grad": bool(tensor.requires_grad),
        })
    return storage_entries, storage_sources, tensor_entries, payload_size


def _stage_and_digest_storages(
    storage_entries: Sequence[dict], storage_sources: Sequence[torch.Tensor],
    payload_size: int,
) -> tuple[memoryview, list[str]]:
    """Stage storage bytes once and return their canonical SHA-256 digests."""
    assembled = _pinned_staging(payload_size)
    device_group: list[tuple[int, int, torch.Tensor]] = []
    device_seen: Optional[torch.device] = None
    for entry, source in zip(storage_entries, storage_sources):
        start, size = int(entry["offset"]), int(entry["nbytes"])
        if not size:
            continue
        if source.device.type != "cpu" and (device_seen is None or source.device == device_seen):
            device_seen = source.device
            device_group.append((start, size, source))
        else:
            assembled[start : start + size].copy_(source)
    if device_group:
        contiguous = all(
            device_group[i][0] + device_group[i][1] == device_group[i + 1][0]
            for i in range(len(device_group) - 1)
        )
        if contiguous and len(device_group) > 1:
            staged = torch.cat([source for _, _, source in device_group])
            begin = device_group[0][0]
            assembled[begin : begin + staged.numel()].copy_(staged)
            del staged
        else:
            for start, size, source in device_group:
                assembled[start : start + size].copy_(source)
    buffer = memoryview(assembled.numpy())
    digests = _digest_ranges(
        buffer, [(int(entry["offset"]), int(entry["nbytes"]))
                 for entry in storage_entries],
    )
    return buffer, digests


def digest_tensor_storages(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[dict[str, str], dict[str, str], int]:
    """Digest complete backing storages without constructing a continuation.

    The first mapping is keyed by tensor name; aliases therefore carry the same
    digest. The second maps names to run-local storage groups so callers can
    verify that digest equality did not collapse equal-valued distinct storage.
    The final value is unique physical bytes staged and hashed. This uses the
    exact discovery, staging, and SHA-256 implementation used by
    ``build_continuation`` but deliberately creates no payload or header.
    """
    storage_entries, sources, tensor_entries, payload_size = (
        _collect_tensor_storage_graph(tensors)
    )
    _buffer, digests = _stage_and_digest_storages(
        storage_entries, sources, payload_size,
    )
    by_storage = {
        str(entry["storage_id"]): digest
        for entry, digest in zip(storage_entries, digests)
    }
    digest_by_name = {
        str(entry["name"]): by_storage[str(entry["storage_id"])]
        for entry in tensor_entries
    }
    storage_by_name = {
        str(entry["name"]): str(entry["storage_id"])
        for entry in tensor_entries
    }
    return digest_by_name, storage_by_name, payload_size


def _build_with_header(
    *,
    session_id: str,
    continuation_id: str,
    tensors: Mapping[str, torch.Tensor],
    metadata: Any = None,
    version: int = 0,
    generators_consumed: Sequence[str] = (),
    unknown: Sequence[str] = (),
    produced_by: Optional[str] = None,
) -> ContinuationBundle:
    """Capture named tensors and metadata as an immutable continuation bundle.

    Tensors sharing one storage are recorded once in the payload and twice in
    the view table, so the alias partition is explicit and the bytes are not
    duplicated. Storage bytes are copied here, which is what keeps a later
    caller-side mutation out of the bundle (INV-4).
    """
    if not isinstance(session_id, str) or not session_id:
        raise InvalidContinuationBundle("session_id is required")
    if not isinstance(continuation_id, str) or not continuation_id:
        raise InvalidContinuationBundle("continuation_id is required")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise InvalidContinuationBundle("version must be a non-negative integer")
    storage_entries, storage_sources, tensor_entries, payload_size = (
        _collect_tensor_storage_graph(tensors)
    )

    # One host buffer. Device storages are concatenated on the device first and
    # cross the bus in a single transfer, because the cost here is *launches*,
    # not bandwidth: 146 per-storage copies measured 1.919 ms against 0.475 for
    # one cat plus one transfer, and 1.614 for a device staging buffer filled
    # storage-by-storage -- which is the control showing the launches are the
    # cost. Storages stay distinct allocations; only the transfer is batched.
    buffer, digests = _stage_and_digest_storages(
        storage_entries, storage_sources, payload_size,
    )
    for entry, value in zip(storage_entries, digests):
        entry["sha256"] = value
    # `bytes(memoryview)` copies once, which is required: the bundle owns its
    # payload and the staging buffer is reused on the next boundary. What is
    # NOT required is the second copy `.tobytes()` used to make -- it produced
    # an intermediate that was immediately copied again downstream.
    payload = bytes(buffer)

    encoded_metadata = _encode_metadata(metadata, frozenset(tensors), "$")
    generators = tuple(str(item) for item in generators_consumed)
    unknown_items = tuple(str(item) for item in unknown)
    header = _canonical_header(
        session_id=session_id,
        continuation_id=continuation_id,
        version=version,
        storages=storage_entries,
        tensors=tensor_entries,
        metadata=encoded_metadata,
        generators_consumed=generators,
        unknown=unknown_items,
        produced_by=produced_by,
    )
    bundle = ContinuationBundle(
        schema=CONTINUATION_SCHEMA,
        session_id=session_id,
        continuation_id=continuation_id,
        version=version,
        storages=tuple(storage_entries),
        tensors=tuple(tensor_entries),
        metadata=encoded_metadata,
        generators_consumed=generators,
        unknown=unknown_items,
        payload=payload,
        produced_by=produced_by,
        # The header carries every storage's digest, so hashing the header
        # alone binds the payload transitively -- see validate_continuation.
        digest=_digest(header),
    )
    return bundle, header


def build_continuation(**kwargs) -> ContinuationBundle:
    """Capture named tensors and metadata as an immutable continuation bundle.

    The public entry point. `_build_with_header` additionally returns the
    canonical header bytes it had to compute anyway, so a caller that is about
    to split the bundle does not pay to serialise identical bytes a second time
    (0.42-0.57 ms per call, three calls per boundary before this change).

    The header is *returned*, never cached on the bundle: `storages` is a tuple
    of mutable dicts, so a cache could go stale, and a post-build mutation that
    `validate_continuation` catches today would instead be silently dropped.
    """
    return _build_with_header(**kwargs)[0]


def rebind_continuation_identity(
    bundle: ContinuationBundle, *, session_id: str, continuation_id: str,
    _validated: bool = False,
) -> ContinuationBundle:
    """Create a fresh identity envelope without recopying tensor payload bytes.

    Registration seeds are immutable and may be used to create many trial
    sessions.  Rebuilding them with ``build_continuation`` needlessly stages
    and hashes the full payload for every session.  This helper copies the
    small structural/header objects, retains the immutable payload bytes, and
    recomputes the digest over the new identity.  It validates the template
    first, so callers cannot use this as a way to bypass bundle checks.
    """
    # ``_validated`` is reserved for the internal registered-seed factory.
    # Public callers always take the defensive validation path.
    if not _validated:
        validate_continuation(bundle)
    if not isinstance(session_id, str) or not session_id:
        raise InvalidContinuationBundle("session_id is required")
    if not isinstance(continuation_id, str) or not continuation_id:
        raise InvalidContinuationBundle("continuation_id is required")
    storages = tuple(copy.deepcopy(entry) for entry in bundle.storages)
    tensors = tuple(copy.deepcopy(entry) for entry in bundle.tensors)
    metadata = copy.deepcopy(bundle.metadata)
    header = _canonical_header(
        session_id=session_id,
        continuation_id=continuation_id,
        version=bundle.version,
        storages=storages,
        tensors=tensors,
        metadata=metadata,
        generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown,
        produced_by=bundle.produced_by,
        schema=bundle.schema,
    )
    return ContinuationBundle(
        schema=bundle.schema, session_id=session_id,
        continuation_id=continuation_id, version=bundle.version,
        storages=storages, tensors=tensors, metadata=metadata,
        generators_consumed=bundle.generators_consumed, unknown=bundle.unknown,
        payload=bundle.payload, digest=_digest(header),
        produced_by=bundle.produced_by,
    )


# --------------------------------------------------------------- validate


def validate_continuation(bundle: ContinuationBundle) -> None:
    """Refuse a malformed, inconsistent, or unsupported bundle (DDR §8.10).

    Every check here runs before any allocation, so a refusal changes nothing
    (INV-7).
    """
    if bundle.schema not in {CONTINUATION_SCHEMA, *_LEGACY_CONTINUATION_SCHEMAS}:
        raise InvalidContinuationBundle(f"unsupported schema {bundle.schema!r}")
    if not isinstance(bundle.payload, bytes):
        raise InvalidContinuationBundle("payload must be bytes")
    if bundle.produced_by is not None and (
            not isinstance(bundle.produced_by, str) or not bundle.produced_by):
        raise InvalidContinuationBundle("produced_by must be a non-empty string or absent")

    header = _canonical_header(
        session_id=bundle.session_id,
        continuation_id=bundle.continuation_id,
        version=bundle.version,
        storages=bundle.storages,
        tensors=bundle.tensors,
        metadata=bundle.metadata,
        generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown,
        produced_by=bundle.produced_by,
        schema=bundle.schema,
    )
    expected = _digest(header)
    if not isinstance(bundle.digest, str) or not hmac.compare_digest(expected, bundle.digest):
        raise InvalidContinuationBundle("continuation bundle digest mismatch")

    if bundle.unknown:
        raise UnsupportedContinuationState(
            "continuation declares opaque components and cannot be admitted: "
            + ", ".join(bundle.unknown)
        )
    if bundle.generators_consumed:
        raise UnsupportedContinuationState(
            "continuation declares generator consumption "
            f"({', '.join(bundle.generators_consumed)}) but this contract does not "
            "carry RNG state: rng_not_carried"
        )

    if not bundle.storages:
        raise InvalidContinuationBundle("continuation has no storages")
    if not bundle.tensors:
        raise InvalidContinuationBundle("continuation has no tensors")
    # Bounds enforced here as well as at build: a decoder that trusts its input
    # has no bound at all, and this is the side that sees hostile bundles.
    if len(bundle.storages) > MAX_STORAGES:
        raise InvalidContinuationBundle(
            f"continuation declares {len(bundle.storages)} storages, over the "
            f"{MAX_STORAGES} limit"
        )
    if len(bundle.tensors) > MAX_TENSORS:
        raise InvalidContinuationBundle(
            f"continuation declares {len(bundle.tensors)} tensors, over the "
            f"{MAX_TENSORS} limit"
        )
    if len(bundle.payload) > MAX_PAYLOAD_BYTES:
        raise InvalidContinuationBundle(
            f"continuation payload is {len(bundle.payload)} bytes, over the "
            f"{MAX_PAYLOAD_BYTES} limit"
        )

    # Digest every storage up front, in parallel above the payload threshold.
    # The per-entry structural checks below still run in order and unchanged;
    # only the hashing is batched.
    payload_view = memoryview(bundle.payload)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for entry in bundle.storages:
        nbytes = entry.get("nbytes")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            ranges = []
            break
        ranges.append((cursor, nbytes))
        cursor += nbytes
    computed = (
        _digest_ranges(payload_view, ranges)
        if ranges and cursor == len(bundle.payload)
        else None
    )

    seen_storage: dict[str, dict] = {}
    cursor = 0
    for index, entry in enumerate(bundle.storages):
        storage_id = entry.get("storage_id")
        if not isinstance(storage_id, str) or not storage_id or storage_id in seen_storage:
            raise InvalidContinuationBundle("invalid or duplicate storage_id")
        nbytes, offset = entry.get("nbytes"), entry.get("offset")
        for field, value in (("nbytes", nbytes), ("offset", offset)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidContinuationBundle(f"storage {storage_id} has invalid {field}")
        if offset != cursor:
            raise InvalidContinuationBundle(
                f"storage {storage_id} byte range is not canonical and contiguous"
            )
        raw = bundle.payload[offset : offset + nbytes]
        if len(raw) != nbytes:
            raise InvalidContinuationBundle(f"storage {storage_id} payload is truncated")
        # Load-bearing: the whole-bundle digest covers the header only, so this
        # is the single place the payload bytes are bound to the identity. It
        # is unconditional by construction -- every storage entry reaches it,
        # and the contiguity and trailing-byte checks around it ensure every
        # payload byte belongs to exactly one verified storage.
        recorded = entry.get("sha256")
        actual = computed[index] if computed is not None else _digest(raw)
        if not isinstance(recorded, str) or not hmac.compare_digest(actual, recorded):
            raise InvalidContinuationBundle(f"storage {storage_id} failed its checksum")
        seen_storage[storage_id] = entry
        cursor += nbytes
    if cursor != len(bundle.payload):
        raise InvalidContinuationBundle("payload has trailing bytes outside every storage")

    seen_names: set[str] = set()
    for entry in bundle.tensors:
        name = entry.get("name")
        if not isinstance(name, str) or not name or name in seen_names:
            raise InvalidContinuationBundle("invalid or duplicate tensor name")
        seen_names.add(name)
        storage_id = entry.get("storage_id")
        storage = seen_storage.get(storage_id)
        if storage is None:
            raise InvalidContinuationBundle(
                f"tensor {name!r} references unknown storage {storage_id!r}"
            )
        dtype = resolve_torch_dtype(entry.get("dtype"))
        if dtype is None:
            raise UnsupportedDtypeError(
                f"tensor {name!r} has unsupported dtype {entry.get('dtype')!r}"
            )
        shape, stride = entry.get("shape"), entry.get("stride")
        offset = entry.get("storage_offset")
        requires_grad = entry.get("requires_grad", False)
        if bundle.schema == CONTINUATION_SCHEMA and "requires_grad" not in entry:
            raise InvalidContinuationBundle(
                f"tensor {name!r} omits v4 requires_grad"
            )
        if bundle.schema in _LEGACY_CONTINUATION_SCHEMAS and "requires_grad" in entry:
            raise InvalidContinuationBundle(
                f"legacy tensor {name!r} carries an undeclared requires_grad field"
            )
        if not isinstance(shape, list) or not isinstance(stride, list):
            raise InvalidContinuationBundle(f"tensor {name!r} has an invalid layout")
        if len(shape) != len(stride):
            raise InvalidContinuationBundle(f"tensor {name!r} shape and stride disagree")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in shape):
            raise InvalidContinuationBundle(f"tensor {name!r} has an invalid shape")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in stride):
            raise InvalidContinuationBundle(f"tensor {name!r} has an invalid stride")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise InvalidContinuationBundle(f"tensor {name!r} has an invalid storage_offset")
        if not isinstance(requires_grad, bool):
            raise InvalidContinuationBundle(f"tensor {name!r} has invalid requires_grad")
        if requires_grad and not (dtype.is_floating_point or dtype.is_complex):
            raise InvalidContinuationBundle(
                f"tensor {name!r} requires gradients with unsupported dtype {dtype}"
            )
        needed = _required_bytes(shape, stride, offset, _element_size(dtype))
        if needed > storage["nbytes"]:
            raise InvalidContinuationBundle(
                f"tensor {name!r} reaches {needed} bytes beyond storage "
                f"{storage_id} of {storage['nbytes']} bytes"
            )

    # Decoding metadata against the declared names validates its shape and its
    # tensor references without allocating.
    _decode_metadata(bundle.metadata, {name: torch.empty(0) for name in seen_names}, "$")


# --------------------------------------------------------------- restore


def _resolve_device(device_class: str) -> torch.device:
    """Map a recorded device class to a concrete device on this machine.

    The manifest records a device *class* ("cpu"/"cuda") rather than an index,
    so a bundle stays portable: moving a continuation between machines must not
    pin it to `cuda:3`.
    """
    if device_class == "cpu":
        return torch.device("cpu")
    if device_class == "cuda":
        if not torch.cuda.is_available():
            raise InvalidContinuationBundle(
                "continuation records CUDA storages but no CUDA device is available; "
                "pass an explicit device to place it elsewhere"
            )
        return torch.device("cuda", torch.cuda.current_device())
    raise InvalidContinuationBundle(f"unsupported device class {device_class!r}")


def materialize_continuation(
    bundle: ContinuationBundle,
    *,
    device: torch.device | str | None = None,
    allow_device_flattening: bool = False,
    require_finite_tensors: bool = False,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Rebuild without validating. **Only** for a caller that has just validated
    this exact bundle on the immediately preceding line.

    `restore_continuation` validates unconditionally and is the entry point for
    everyone else. This exists because the execution path validated in
    `join_continuation` and then validated again here, hashing a multi-megabyte
    payload twice per boundary for no additional guarantee.
    """
    return _rebuild(bundle, device, allow_device_flattening, require_finite_tensors)


def restore_continuation(
    bundle: ContinuationBundle,
    *,
    device: torch.device | str | None = None,
    allow_device_flattening: bool = False,
    require_finite_tensors: bool = False,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Rebuild the tensor graph and metadata, preserving the alias partition.

    Each storage is allocated exactly once and every tensor is materialised as a
    view over it, so tensors that shared a storage before still share one, and
    each keeps its exact dtype, shape, stride, and storage offset (INV-3).

    ``device=None`` places each storage on the device class the manifest
    recorded. Passing an explicit ``device`` overrides that; if the bundle is
    *mixed* device, doing so silently changes its placement semantics, so it is
    refused unless ``allow_device_flattening`` says that is intended.

    ``require_finite_tensors`` is opt-in rather than default. Metadata is the
    control plane and rejects non-finite values unconditionally, but tensor
    values are the data plane where ``-inf`` is legitimate — masked logits and
    log-probabilities of impossible tokens are ordinary content, and rejecting
    them by default would refuse correct continuations.
    """
    validate_continuation(bundle)
    return _rebuild(bundle, device, allow_device_flattening, require_finite_tensors)


def _rebuild(
    bundle: ContinuationBundle,
    device: torch.device | str | None,
    allow_device_flattening: bool,
    require_finite_tensors: bool,
) -> tuple[dict[str, torch.Tensor], Any]:
    classes = {str(entry["device_class"]) for entry in bundle.storages}
    if device is None:
        placement = {
            entry["storage_id"]: _resolve_device(str(entry["device_class"]))
            for entry in bundle.storages
        }
    else:
        target = torch.device(device)
        if len(classes) > 1 and not allow_device_flattening:
            raise InvalidContinuationBundle(
                f"continuation spans device classes {sorted(classes)} and an explicit "
                f"device {target} would flatten them, changing placement semantics; "
                "pass allow_device_flattening=True to accept that, or device=None to "
                "restore each storage where it was recorded"
            )
        placement = {entry["storage_id"]: target for entry in bundle.storages}

    # One host copy of the whole payload, and where a device is involved one
    # host-to-device transfer for all of it. Each storage still gets its own
    # allocation -- merging them would change the storage topology the
    # continuation identity binds -- but it is filled device-to-device from the
    # staged buffer rather than by its own transfer across the bus.
    host = torch.frombuffer(bytearray(bundle.payload), dtype=torch.uint8) \
        if bundle.payload else torch.empty(0, dtype=torch.uint8)
    staged: dict[torch.device, torch.Tensor] = {}
    for where in set(placement.values()):
        if where.type == "cpu" or host.numel() == 0:
            staged[where] = host
        else:
            staged[where] = host.to(where, non_blocking=False)

    # Each storage is allocated separately -- merging them would change the
    # topology the identity binds -- but the fills are issued as one batched
    # call. 140 separate device copies measured 0.739 ms against 0.043 for the
    # batched form. `_foreach_copy_` batches the *operations*, not the memory:
    # every destination below is still its own allocation.
    buffers: dict[str, torch.Tensor] = {}
    fill_dst: list[torch.Tensor] = []
    fill_src: list[torch.Tensor] = []
    for entry in bundle.storages:
        nbytes, offset = int(entry["nbytes"]), int(entry["offset"])
        where = placement[entry["storage_id"]]
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=where)
        if nbytes:
            fill_dst.append(buffer)
            fill_src.append(staged[where][offset : offset + nbytes])
        buffers[entry["storage_id"]] = buffer
    if fill_dst:
        torch._foreach_copy_(fill_dst, fill_src)

    restored: dict[str, torch.Tensor] = {}
    for entry in bundle.tensors:
        dtype = resolve_torch_dtype(entry["dtype"])
        where = placement[entry["storage_id"]]
        view = torch.empty(0, dtype=dtype, device=where)
        view.set_(
            buffers[entry["storage_id"]].untyped_storage(),
            int(entry["storage_offset"]),
            tuple(int(v) for v in entry["shape"]),
            tuple(int(v) for v in entry["stride"]),
        )
        view.requires_grad_(bool(entry.get("requires_grad", False)))
        if require_finite_tensors and view.numel() and view.dtype.is_floating_point:
            if not bool(torch.isfinite(view).all()):
                raise InvalidContinuationBundle(
                    f"tensor {entry['name']!r} holds a non-finite value and "
                    "require_finite_tensors was requested"
                )
        restored[entry["name"]] = view

    return restored, _decode_metadata(bundle.metadata, restored, "$")


# --------------------------------------------------------------- wire form


def encode_continuation(bundle: ContinuationBundle) -> dict:
    """Wire form: JSON-safe header fields plus the raw payload."""
    return {
        "schema": bundle.schema,
        "session_id": bundle.session_id,
        "continuation_id": bundle.continuation_id,
        "version": bundle.version,
        "storages": [dict(entry) for entry in bundle.storages],
        "tensors": [dict(entry) for entry in bundle.tensors],
        "metadata": bundle.metadata,
        "generators_consumed": list(bundle.generators_consumed),
        "unknown": list(bundle.unknown),
        "payload": bundle.payload,
        "digest": bundle.digest,
        "produced_by": bundle.produced_by,
    }


def decode_continuation(wire: Mapping[str, Any]) -> ContinuationBundle:
    """Rebuild and validate a bundle from its wire form. Never pickles."""
    if not isinstance(wire, Mapping):
        raise InvalidContinuationBundle("continuation wire form must be a mapping")
    try:
        bundle = ContinuationBundle(
            schema=wire["schema"],
            session_id=wire["session_id"],
            continuation_id=wire["continuation_id"],
            version=wire["version"],
            storages=tuple(dict(entry) for entry in wire["storages"]),
            tensors=tuple(dict(entry) for entry in wire["tensors"]),
            metadata=wire["metadata"],
            generators_consumed=tuple(wire.get("generators_consumed", ())),
            unknown=tuple(wire.get("unknown", ())),
            payload=wire["payload"],
            digest=wire["digest"],
            produced_by=wire.get("produced_by"),
        )
    except (KeyError, TypeError) as exc:
        raise InvalidContinuationBundle(f"continuation wire form is malformed: {exc}") from exc
    validate_continuation(bundle)
    return bundle
