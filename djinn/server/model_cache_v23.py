"""
Model Cache for v2.3 - Server-side model storage in VMU.

Stores registered models in GPU memory (VMU slab) for fast execution.

Weight sharing is **content-addressed**. The Text Segment exists so that N
tenants running the same model hold one copy of its weights, which means its key
must be an identity that implies identical bytes. This module previously keyed the
Text Segment by ``model_id`` while keying the model objects by ``fingerprint`` --
two identities for one object -- and the consequence was silent cross-tenant
weight aliasing: a second registration under the same public name found the
weights "already loaded", discarded its own ``state_dict``, and had its parameters
rebound to the first model's views. Two tenants asking for two different
checkpoints of one name both received the first one's weights.

The key is now a **full** digest of the ``state_dict`` actually being stored, and
nothing else, so identical content shares one copy whichever fingerprint, tenant or
public name registered it -- the reuse the segment exists to provide -- and two
different contents cannot land on one entry.

Two things that key alone does *not* settle, both handled explicitly:

- **Same fingerprint, different content.** Execution addresses a model by
  fingerprint alone, so one fingerprint can address exactly one content no matter
  how the weights are stored. A conflicting re-registration is therefore refused
  rather than served; see ``_refuse_content_conflict``.
- **Sampled digests must never decide sharing.** A bounded sample cannot prove two
  checkpoints identical, so in ``sample`` mode the entry is keyed uniquely and never
  shared. See ``DIGEST_MODE_ENV``.

See ``DIGEST_MODE_ENV`` for the cost/strength control, and ``register_model`` for
the rebinding contract.
"""

import hashlib
import json
import logging
import os
import secrets
import uuid
import threading
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Registration always verifies full state_dict bytes before placement or reuse.
# The legacy "sample" setting still requests unshared Text entries; it no longer
# bypasses exact verification. digest_state_dict(..., "sample") remains a
# diagnostic helper only and cannot authorize a cache identity.
DIGEST_MODE_ENV = "DJINN_TEXT_SEGMENT_DIGEST"
DIGEST_MODE_FULL = "full"
DIGEST_MODE_SAMPLE = "sample"
# Same guarantee as `full` -- every registered byte is read -- computed as a tree
# so the leaves can be hashed concurrently. A sequential blake2b over a 33.5 GB
# roster runs at 0.83 GB/s and is ~85% of registration; the same bytes as 64 MiB
# leaves reach 10.5 GB/s on 16 threads. It is a DIFFERENT digest value, so it is
# opt-in: two workers must agree on the mode to share a Text Segment entry, and
# every frozen contract that pins a digest pins the mode that produced it.
DIGEST_MODE_FULL_TREE = "full_tree"
FULL_CONTENT_MODES = (DIGEST_MODE_FULL, DIGEST_MODE_FULL_TREE)
DIGEST_THREADS_ENV = "DJINN_DIGEST_THREADS"
# Matches mapped_weight_hash.CHUNK_BYTES: the pageout path already advises whole
# 64 MiB windows, so a leaf is exactly one window and the two compose.
_TREE_LEAF_BYTES = 64 * 1024 ** 2
_SAMPLE_CHUNKS_PER_TENSOR = 8
_SAMPLE_CHUNK_BYTES = 8 * 1024

# Process-private, so sampled offsets and digests are unpredictable outside this
# worker. Regenerated every start; sharing is only ever within one process.
_SAMPLE_SALT = secrets.token_bytes(32)


def _digest_mode() -> str:
    # Default is the tree form. It reads the same bytes as the sequential digest
    # and carries the same guarantee, at 12 GB/s instead of 0.84, and it
    # qualified through the full E1 reader (416 checks, 0 failures).
    #
    # It produces DIFFERENT digest values. Nothing in the readers or protocols
    # compares a stored digest across runs, so this does not invalidate recorded
    # evidence -- but digests in artifacts written after this change will not
    # match ones written before it, and an auditor comparing campaigns should
    # know why. Set DJINN_TEXT_SEGMENT_DIGEST=full to restore the old values.
    mode = (os.environ.get(DIGEST_MODE_ENV) or DIGEST_MODE_FULL_TREE).strip().lower()
    if mode not in (DIGEST_MODE_FULL, DIGEST_MODE_FULL_TREE, DIGEST_MODE_SAMPLE):
        logger.warning(
            "Unrecognized %s=%r; using %r",
            DIGEST_MODE_ENV,
            mode,
            DIGEST_MODE_FULL,
        )
        return DIGEST_MODE_FULL
    return mode


def full_content_mode() -> str:
    """Which full-content digest registration must use.

    Registration never accepts a sampled digest -- a bounded read cannot decide
    sharing -- so this narrows the configured mode to a full-content one rather
    than honouring it outright. `sample` selects nothing here and falls back to
    the sequential full digest.
    """
    mode = _digest_mode()
    return mode if mode in FULL_CONTENT_MODES else DIGEST_MODE_FULL


def _digest_threads() -> int:
    """Worker count for the tree digest. Bounded, and never below one."""
    try:
        requested = int(os.environ.get(DIGEST_THREADS_ENV, "0"))
    except (TypeError, ValueError):
        requested = 0
    if requested > 0:
        return min(requested, 64)
    return max(1, min(16, os.cpu_count() or 1))


def _tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 1-D uint8 CPU view of ``tensor``'s storage.

    ``view(torch.uint8)`` needs a contiguous last dimension, and the digest must
    be computable for dtypes numpy cannot represent (bf16), which is why the
    reinterpretation happens in torch rather than numpy.
    """
    flat = tensor.detach().reshape(-1)
    if flat.device.type != "cpu":
        flat = flat.cpu()
    return flat.contiguous().view(torch.uint8)


def _tree_leaf_plan(state_dict: Dict[str, Any]):
    """Canonical, order-fixed leaves covering every registered byte exactly once.

    A leaf is (header, raw, start, end). The header folds name, shape, dtype and
    total size exactly as the sequential digest does, so two checkpoints whose
    tensors are permutations of one another still cannot collide. Leaves are
    emitted in sorted-name order and, within a tensor, in offset order, so the
    root does not depend on thread count or completion order.

    Splitting INSIDE a tensor matters for balance, not just parallelism: a roster
    holding one 500 MiB embedding beside hundreds of 8 KiB norms would otherwise
    leave one worker hashing the embedding while the rest idle.
    """
    plan = []
    for name in sorted(state_dict):
        value = state_dict[name]
        header = b"\x00" + name.encode("utf-8")
        if not torch.is_tensor(value):
            plan.append((header + repr(value).encode("utf-8"), None, 0, 0))
            continue
        # Chunk by ELEMENTS, not by the flattened byte view. Byte chunking
        # would have to materialise the flat view up front, and for a tensor
        # that is not already CPU-contiguous that is a second resident copy of
        # the whole tensor held for the entire digest -- on a large roster, a
        # second copy of the model, at exactly the point where host memory is
        # tightest. Element ranges defer normalization to the worker. Strided
        # CPU tensors share one admitted normalization copy across their leaves;
        # this is not a claim of leaf-sized residency for strided sources.
        #
        # It also keeps the digest a function of CONTENT: the same values chunk
        # identically whether the tensor is contiguous or strided, so layout
        # cannot change the identity.
        count = value.numel()
        total = count * value.element_size()
        header += (str(tuple(value.shape)) + str(value.dtype) + str(total)).encode("utf-8")
        if count == 0:
            # The header still carries identity; there are no bytes to read.
            plan.append((header, None, 0, 0))
            continue
        per_leaf = max(1, _TREE_LEAF_BYTES // value.element_size())
        for index, lo in enumerate(range(0, count, per_leaf)):
            hi = min(lo + per_leaf, count)
            plan.append((header + b"#" + str(index).encode("ascii"), value, lo, hi))
    return plan


def _tree_digest(state_dict: Dict[str, Any], mode: str, workers: int) -> str:
    """Full-content digest computed as a tree, hashing leaves concurrently.

    Identical coverage to the sequential full digest -- every byte of every
    registered tensor is read -- but a different value, which is why this is a
    distinct mode rather than a faster implementation of `full`.

    Each worker keeps its own MappedWeightHasher, so the bounded-residency
    pageout path still advises whole windows after reading them; the resident
    working set becomes workers x 64 MiB rather than one window, which stays far
    inside the host guards that admission already enforces.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from djinn.backend.runtime.mapped_weight_hash import MappedWeightHasher

    plan = _tree_leaf_plan(state_dict)
    local = threading.local()

    def mapped():
        hasher = getattr(local, "mapped", None)
        if hasher is None:
            hasher = local.mapped = MappedWeightHasher()
        return hasher

    # One flat view per TENSOR, not per leaf.
    #
    # `tensor.detach().reshape(-1)[lo:hi]` looks like it slices first, but
    # reshape on a non-contiguous tensor materialises the whole tensor before
    # the slice is taken -- so every leaf of a strided tensor copied all of it,
    # and with W workers the residency was W x tensor rather than the leaf. The
    # comment claiming the copy is per-leaf and released described the intent,
    # not the behaviour: a 64-byte leaf was measured holding 4 MiB of backing
    # storage, the entire source.
    #
    # Contiguous tensors take `view(-1)`, which copies nothing at all. Only a
    # non-contiguous tensor pays, once, and its copy is dropped as soon as its
    # last leaf is done.
    flat_views = {}
    flat_leases = {}
    flat_remaining = {}
    for _header, _tensor, _lo, _hi in plan:
        if _tensor is not None:
            flat_remaining[id(_tensor)] = flat_remaining.get(id(_tensor), 0) + 1
    flat_lock = threading.Lock()

    def flat_for(tensor):
        key = id(tensor)
        with flat_lock:
            view = flat_views.get(key)
            if view is None:
                detached = tensor.detach()
                if detached.device.type == 'cpu' and not detached.is_contiguous():
                    from djinn.backend.runtime.host_memory import get_host_memory_budget
                    lease = get_host_memory_budget().reserve(
                        'tree-digest', 'digest_normalization',
                        detached.numel() * detached.element_size())
                    try:
                        view = detached.contiguous().view(-1)
                        lease.commit([view])
                    except BaseException:
                        lease.release()
                        raise
                    flat_leases[key] = lease
                else:
                    view = (detached.view(-1) if detached.is_contiguous()
                            else detached.reshape(-1))
                flat_views[key] = view
            return view

    def flat_done(tensor):
        key = id(tensor)
        with flat_lock:
            flat_remaining[key] -= 1
            if flat_remaining[key] <= 0:
                flat_views.pop(key, None)
                lease = flat_leases.pop(key, None)
                if lease is not None:
                    lease.release()

    def leaf(entry):
        header, tensor, lo, hi = entry
        hasher = hashlib.blake2b(digest_size=32)
        hasher.update(header)
        if tensor is not None:
            try:
                raw = _tensor_bytes(flat_for(tensor)[lo:hi])
                mapped().update(hasher, raw)
                del raw
            finally:
                flat_done(tensor)
        return hasher.digest()

    try:
        if workers > 1 and len(plan) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                leaves = list(pool.map(leaf, plan))
        else:
            leaves = [leaf(entry) for entry in plan]
    finally:
        # A failed future can leave unexecuted leaves in the plan. The executor
        # has joined all running workers before this cleanup; no hasher still
        # borrows a normalization image here.
        flat_views.clear()
        for lease in flat_leases.values():
            lease.release()
        flat_leases.clear()

    root = hashlib.blake2b(digest_size=32)
    root.update(f"djinn-text-segment-v1:{mode}:leaf={_TREE_LEAF_BYTES}:n={len(leaves)}".encode("utf-8"))
    for value in leaves:
        root.update(value)
    return root.hexdigest()


def digest_state_dict(state_dict: Dict[str, Any], mode: Optional[str] = None) -> str:
    """Content digest of the weights about to be stored.

    Names, shapes and dtypes are always folded in, so two checkpoints whose
    tensors are permutations of one another cannot collide even under sampling.
    Iteration is sorted so the digest does not depend on ``state_dict`` ordering.
    """
    mode = mode or _digest_mode()
    if mode == DIGEST_MODE_FULL_TREE:
        return _tree_digest(state_dict, mode, _digest_threads())
    from djinn.backend.runtime.mapped_weight_hash import MappedWeightHasher
    mapped_hasher = MappedWeightHasher() if mode == DIGEST_MODE_FULL else None
    hasher = hashlib.blake2b(digest_size=32)
    hasher.update(f"djinn-text-segment-v1:{mode}".encode("utf-8"))
    if mode == DIGEST_MODE_SAMPLE:
        # Salt only the sampling mode. `full` reads every byte, so its digest is
        # already unforgeable and keeping it unsalted leaves it reproducible for
        # debugging and comparable across processes.
        hasher.update(_SAMPLE_SALT)

    for name in sorted(state_dict):
        value = state_dict[name]
        hasher.update(b"\x00")
        hasher.update(name.encode("utf-8"))
        if not torch.is_tensor(value):
            # Non-tensor entries are rare but must still be identity-bearing.
            hasher.update(repr(value).encode("utf-8"))
            continue
        hasher.update(str(tuple(value.shape)).encode("utf-8"))
        hasher.update(str(value.dtype).encode("utf-8"))

        raw = _tensor_bytes(value)
        total = raw.numel()
        hasher.update(str(total).encode("utf-8"))
        if total == 0:
            continue
        sample_budget = _SAMPLE_CHUNKS_PER_TENSOR * _SAMPLE_CHUNK_BYTES
        if mode == DIGEST_MODE_FULL or total <= sample_budget:
            if mapped_hasher is not None:
                mapped_hasher.update(hasher, raw)
            else:
                hasher.update(raw.numpy().data)
        else:
            # Contiguous chunks at evenly spaced offsets. A strided read
            # (raw[::step]) samples the same number of bytes but touches every
            # cache line in the tensor, so it costs a large fraction of hashing
            # everything: measured at 246 ms for distilgpt2 against 889 ms for the
            # full digest, which is not the bounded cost this mode promises.
            # Contiguous chunks make the traffic proportional to the budget --
            # the same sample now costs 6 ms.
            #
            # The offset within each span is derived from the process-private salt
            # and the tensor's name, so an attacker who cannot read this process's
            # memory cannot know which bytes are compared and therefore cannot
            # construct a checkpoint that agrees with a victim's sample.
            span = total // _SAMPLE_CHUNKS_PER_TENSOR
            jitter_source = hashlib.blake2b(
                _SAMPLE_SALT + name.encode("utf-8"), digest_size=8
            ).digest()
            jitter = int.from_bytes(jitter_source, "big")
            room = max(1, span - _SAMPLE_CHUNK_BYTES)
            for index in range(_SAMPLE_CHUNKS_PER_TENSOR):
                start = index * span + (jitter + index * 2654435761) % room
                chunk = raw[start:start + _SAMPLE_CHUNK_BYTES]
                hasher.update(chunk.numpy().data)

    if mapped_hasher is not None and mapped_hasher.enabled:
        logger.info("Full content hash mapped payload=%d, PAGEOUT requested bytes=%d calls=%d; physical reclaim unmeasured",
                    mapped_hasher.mapped_bytes, mapped_hasher.advised_bytes, mapped_hasher.advised_calls)
    return hasher.hexdigest()


_TURNOVER_PERMIT_KEY = object()


class _ModelPlacementLease:
    """A scoped borrow of one cache placement, never a fingerprint-only lease."""

    def __init__(self, cache, fingerprint, record):
        self.cache, self.fingerprint, self.record = cache, fingerprint, record
        self._identity = dict(record['identity'])
        self.thread_id = threading.get_ident()
        self.live = True

    @property
    def identity(self):
        return dict(self._identity)

    def validate(self):
        with self.cache.lock:
            if (not self.live or threading.get_ident() != self.thread_id
                    or self.cache._ready_placement_locked(self.fingerprint) is not self.record):
                raise RuntimeError('MODEL_PLACEMENT_STALE: placement lease is no longer current')
        return self.identity


class _RingTurnoverPermit:
    """Scope-bound internal capability, never a wire-supplied quiescent flag.

    This is not a security boundary against arbitrary in-process Python. Its
    validator is supplied by the trusted service and must check actual guard
    ownership, admitted/waiting work, and every supported persistent-state store.
    """

    def __init__(self, key, cache, fingerprint, model, validator):
        if key is not _TURNOVER_PERMIT_KEY:
            raise RuntimeError('RING_RETIREMENT_PERMIT: only cache scopes issue permits')
        self.cache, self.fingerprint, self.model = cache, fingerprint, model
        self.validator = validator
        self.thread_id = threading.get_ident()
        self.live = True
        self.placement, self.placement_state = cache._turnover_placement_locked(fingerprint, model)

    def validate(self, fingerprint, model):
        cache = self.cache
        if (not self.live or getattr(cache, '_ring_turnover_active', None) is not self
                or threading.get_ident() != self.thread_id
                or fingerprint != self.fingerprint or model is not self.model
                or (cache.models.get(fingerprint) is not model
                    and cache._retired_ring_models.get(fingerprint) is not model)):
            raise RuntimeError('RING_RETIREMENT_PERMIT: stale, foreign, or out-of-scope permit')
        if getattr(model, '_djinn_ring_turnover_failed', False):
            raise RuntimeError('RING_RETIREMENT_FAILED: restart after partial turnover failure')
        if (cache._turnover_placement_locked(fingerprint, model)
                != (self.placement, self.placement_state)):
            raise RuntimeError('RING_RETIREMENT_PERMIT: placement incarnation or state changed')
        # Deliberately assertion-style: returning True is not evidence that a
        # validator actually checked anything. The trusted callback raises on
        # unmet obligations and returns None on success.
        if self.validator() is not None:
            raise RuntimeError('RING_RETIREMENT_PERMIT: validator must assert quiescence')


class ModelCacheV23:
    """
    Server-side model cache using VMU for storage.

    Models are loaded into GPU memory once and reused across requests.

    Two maps, deliberately distinct:

    - ``models``: fingerprint -> model object. What execution looks up.
    - ``_text_keys``: fingerprint -> content-addressed Text Segment key. What owns
      the weight bytes, and what has to be released when a fingerprint is dropped.

    Sharing contract: several cached models may hold views into one Text Segment
    entry. Those views alias, so the entry is read-only by contract -- models are
    registered in ``eval()`` mode and executed under ``no_grad``. Nothing enforces
    it at the memory level (CUDA offers no read-only mapping here), so an in-place
    weight mutation by any holder would be visible to every sharer. Copy-on-write
    is not implemented.
    """

    def __init__(self, vmu=None):
        """
        Initialize model cache.

        Args:
            vmu: VMU instance for memory management
        """
        from ..backend.runtime.unified_vmu import get_vmu
        self.vmu = vmu or get_vmu()

        # Cache: fingerprint -> model
        self.models: Dict[str, nn.Module] = {}
        # fingerprint -> Text Segment key holding that model's weights. Absent for
        # ring-buffer-streamed models, which own their weights directly.
        self._text_keys: Dict[str, str] = {}
        # fingerprint -> content digest of the weights cached under it. Needed to
        # tell an idempotent re-registration from a second registration of the same
        # fingerprint carrying DIFFERENT weights, which must be refused.
        self._digests: Dict[str, str] = {}
        self._registration_identities: Dict[str, str] = {}
        # A host image may outlive several placements of the same model object.
        # These worker-scoped incarnations identify executable placement only.
        self.worker_id = str(uuid.uuid4())
        self._placement_counter = 0
        self._placements: Dict[str, Dict[str, Any]] = {}
        self._placement_borrows: Dict[int, int] = {}
        # Text Segment key -> diagnostic label of the first registrant.
        self._text_labels: Dict[str, str] = {}
        # Bounded R9-6 opt-in turnover retains the immutable host image here.
        # Ordinary get_model and registration fast paths never serve this map.
        self._retired_ring_models: Dict[str, nn.Module] = {}
        self._retired_ring_metadata: Dict[str, Dict[str, Any]] = {}
        self._ring_turnover_active = None
        # Trusted, scoped retirement experiments may retain immutable CPU
        # destinations here. No environment/request path installs this provider.
        # None preserves ordinary allocation/copy retirement exactly.
        self._ring_retirement_source_provider = None
        self.lock = threading.Lock()
        self._registration_locks: Dict[str, threading.Lock] = {}

        logger.info("✅ ModelCacheV23 initialized")

    def register_model(
        self, fingerprint: str, model: nn.Module, model_id: Optional[str] = None,
        *, registration_identity=None,
    ) -> bool:
        # Ring attach mutates storage/view ownership before final publication.
        # Serialize that entire attempt per identity, including direct callers.
        # Validate/copy descriptor identity before placement changes anything.
        # Identity and concrete content are published by the same admission.
        identity_digest = (None if registration_identity is None else
                           self._registration_identity_digest(registration_identity))
        with self.lock:
            registration_lock = self._registration_locks.setdefault(fingerprint, threading.Lock())
        from .registration_phase_trace import registration_trace
        with registration_lock, registration_trace(
                model_id or f"fingerprint:{fingerprint[:12]}",
                fingerprint=fingerprint) as trace:
            outcome = self._register_model(fingerprint, model, model_id, identity_digest)
            trace.note(registered=outcome)
            return outcome

    def _register_model(
        self,
        fingerprint: str,
        model: nn.Module,
        model_id: Optional[str] = None,
        identity_digest: Optional[str] = None,
    ) -> bool:
        """
        Register model in cache using Text Segment for weights.

        Args:
            fingerprint: Model fingerprint. Identity for lookup at execution.
            model: PyTorch model, already carrying the weights to store.
            model_id: Optional human-readable label for logging. **Not** part of
                any key: keying weight storage by public name is what caused
                cross-tenant aliasing.

        Returns:
            True when the model is cached and usable. False when it is not, in
            which case nothing was cached and the caller must report failure --
            reporting success here made a failed registration surface later as a
            confusing "not found in cache" at execution time.

            False is also returned when this fingerprint is already cached with
            DIFFERENT weights. See ``_conflicts_with_cached`` for why that is a
            refusal rather than a silent reuse.
        """
        label = model_id or f"fingerprint:{fingerprint[:12]}"
        import os as _os
        fit_policy = _os.environ.get("DJINN_TEXT_FIT_POLICY", "legacy")
        if fit_policy not in {"legacy", "allocator"}:
            logger.error("Unknown DJINN_TEXT_FIT_POLICY=%r; refusing registration", fit_policy)
            return False
        from .ring_buffer_model_cache import assert_ring_registration_not_poisoned
        try:
            assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
        except RuntimeError:
            logger.exception("Refusing poisoned ring identity %s", label)
            return False

        with self.lock:
            if getattr(self.models.get(fingerprint), '_djinn_ring_turnover_failed', False):
                logger.error('RING_RETIREMENT_FAILED: restart after failed turnover of %s', fingerprint)
                return False
            if fingerprint in self._retired_ring_models:
                logger.error('RING_MODEL_RETIRED: use guarded reactivation for %s', fingerprint)
                return False

        from .registration_phase_trace import current as _phase
        try:
            with _phase().phase("state_dict"):
                state_dict = model.state_dict()
        except Exception:
            logger.exception(
                "Cannot register %s (%s): state_dict() failed",
                fingerprint[:8],
                label,
            )
            return False

        # Placement is not identity: every offered concrete state is validated
        # before either resident or ring cache-hit shortcuts. Sampled hashes are
        # insufficient to authorize reuse of a fingerprint.
        try:
            with _phase().phase("digest") as _span:
                _span["bytes"] = sum(
                    v.numel() * v.element_size() for v in state_dict.values()
                    if isinstance(v, torch.Tensor))
                digest_mode = full_content_mode()
                digest = digest_state_dict(state_dict, digest_mode)
        except Exception:
            logger.exception("Cannot verify exact registration state for %s", label)
            return False
        with self.lock:
            try:
                assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
            except RuntimeError:
                return False
            if fingerprint in self.models:
                return self._matches_cached_registration_locked(
                    fingerprint, label, digest, identity_digest)

        mode = _digest_mode()
        # Resolve content reuse before placement selection: an existing image
        # needs zero new Text capacity even when the bump tail is exhausted.
        prospective_text_key = (f"content-{digest}" if mode in FULL_CONTENT_MODES
                                else f"unshared-{digest}-{uuid.uuid4().hex}")

        _decision = _phase().phase("ring_decision")
        _decision.__enter__()
        # Count tied aliases once, as Text placement does; summing state_dict
        # entries double-counted tied heads and streamed models that fit.
        from djinn.backend.runtime.unified_vmu import unique_tensor_bytes
        total_weight_bytes = unique_tensor_bytes(state_dict)
        total_weight_gb = total_weight_bytes / (1024 ** 3)

        # How much room a resident placement can actually take.  Two questions
        # that are easy to confuse: whether THIS placement is on a GPU (not
        # whether the host happens to own one -- a CPU-placed VMU must take the
        # no-query branch, or mem_get_info rejects the cpu device and
        # registration dies with an unrelated ValueError), and then how much the
        # resident path can hold.
        #
        # The resident path is supplied by the Text Segment, not by whatever the
        # driver reports free.  Deciding from free VRAM sent models that the Text
        # Segment had no room for down the resident path, where they failed
        # instead of streaming.  Prefer the live segment's own headroom; fall
        # back to the driver only when no VMU has been constructed yet.
        placement = torch.device(getattr(self.vmu, 'device', 'cpu'))
        if fit_policy == 'allocator':
            available_vram_gb = 0.0  # legacy-only diagnostic; exact fit below
        elif placement.type == 'cuda' and torch.cuda.is_available():
            from .resilient_model_handler import live_text_available_bytes
            available_bytes = live_text_available_bytes(placement.index or 0)
            if available_bytes is None:
                available_bytes, _total = torch.cuda.mem_get_info(placement)
            available_vram_gb = available_bytes / (1024 ** 3)
        else:
            available_vram_gb = 80.0  # Assume 80GB if can't query

        # Determine if ring buffer should be used. The 0.8 fraction was
        # hardcoded here and again in RingBufferConfig; it is the policy that
        # decides whether a model streams, so it belongs in config where an
        # operator (or an experiment) can set it.
        try:
            _thresh = float(_os.environ.get("GENIE_VMU_RING_THRESHOLD", "0.8"))
        except (TypeError, ValueError):
            _thresh = 0.8
        if fit_policy == "allocator":
            try:
                # Query the segment that will actually receive this model, not
                # a process-global VMU or driver memory unrelated to its slab.
                fit = self.vmu.text_segment.model_fit(prospective_text_key, state_dict)
            except Exception:
                logger.exception("Cannot establish allocator Text fit for %s", label)
                _decision.__exit__(None, None, None)
                return False
            should_use_ring_buffer = not fit["fits"]
            _phase().note(text_fit=fit, text_fit_policy=fit_policy)
        else:
            should_use_ring_buffer = total_weight_gb > (available_vram_gb * _thresh)
        _phase().note(total_weight_bytes=total_weight_bytes, streaming=should_use_ring_buffer)
        _decision.__exit__(None, None, None)

        if should_use_ring_buffer:
            logger.info(
                f"Model {label} is {total_weight_gb:.1f}GB "
                f"(Text fit policy={fit_policy}, logical size shown; "
                f"legacy threshold fraction={_thresh:g}). "
                f"Using ring buffer for streaming."
            )
            # Install streaming here rather than deferring to the
            # RingBufferModelCache wrapper: the primary registration path in
            # server.py reaches this method having explicitly skipped
            # ResilientModelHandler, so the wrapper never ran, no hooks were
            # installed, nothing streamed, and this branch still logged
            # "Using ring buffer for streaming". No Text Segment entry, so no
            # sharing and no aliasing exposure.
            with self.lock:
                try:
                    assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
                except RuntimeError:
                    return False
                if fingerprint in self.models:
                    return self._matches_cached_registration_locked(
                        fingerprint, label, digest, identity_digest)

            from .ring_buffer_model_cache import attach_ring_streaming
            from .resilient_model_handler import (
                _device_and_text_budget_gb, RING_SHARE_OF_TEXT,
            )
            if fit_policy == "allocator":
                segment = self.vmu.text_segment
                with segment.lock:
                    text_budget_gb = max(0, segment.usable_capacity - segment.current_offset) / (1024 ** 3)
                device_gb = 0.0  # informational only; no driver sizing assumption
            else:
                device_gb, text_budget_gb = _device_and_text_budget_gb(
                    self.vmu.device.index or 0
                )
            # Honour an explicit ring capacity request. `ring_buffer_capacity_gb`
            # (GENIE_VMU_RING_BUFFER_GB) is documented as the operator knob and is
            # respected by ResilientModelHandler -- but this path, which is the
            # PRIMARY registration path, derived capacity from the Text budget and
            # ignored it. The knob therefore did nothing wherever it actually
            # mattered, and the ring window could not be set for an experiment.
            # Clamping mirrors the handler: a request above the Text budget is
            # reduced to it rather than silently accepted.
            requested_gb = 0.0
            try:
                from ..config import get_config
                _vmu_cfg = getattr(get_config(), 'vmu', None)
                requested_gb = float(
                    getattr(_vmu_cfg, 'ring_buffer_capacity_gb', 0.0) or 0.0)
            except Exception:
                requested_gb = 0.0

            if requested_gb <= 0.0:
                capacity_gb = text_budget_gb * RING_SHARE_OF_TEXT
            elif requested_gb > text_budget_gb:
                logger.warning(
                    "Ring window request %.3f GB exceeds the VMU Text budget "
                    "%.2f GB on a %.2f GB device; clamping to the budget.",
                    requested_gb, text_budget_gb, device_gb,
                )
                capacity_gb = text_budget_gb
            else:
                capacity_gb = requested_gb
                logger.info(
                    "Ring window set explicitly to %.3f GB (of %.2f GB Text "
                    "budget) by configuration.", capacity_gb, text_budget_gb,
                )
            capacity_bytes = int(capacity_gb * 1024 ** 3)
            if capacity_bytes <= 0:
                logger.error(
                    "Model %s needs streaming but no ring capacity could be "
                    "derived (device %.2f GB); refusing to register it as "
                    "resident and claim streaming.", label, device_gb,
                )
                return False

            if fit_policy == "allocator":
                # Ring attachment currently resolves a global VMU internally.
                # Never promise capacity from a different segment or construct
                # a new slab merely to check this identity.
                from ..backend.runtime import unified_vmu
                ring_vmu = getattr(unified_vmu, "_global_vmus", {}).get(
                    self.vmu.device.index or 0)
                if getattr(ring_vmu, "text_segment", None) is not self.vmu.text_segment:
                    logger.error("Allocator ring placement requires the authoritative global Text segment")
                    return False
            model.eval()
            try:
                host_source = None
                if os.environ.get('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', '0') == '1':
                    if (os.environ.get('DJINN_ENABLE_RING_TURNOVER', '0') != '1'
                            or not model_id or model_id not in {
                                item.strip() for item in os.environ.get(
                                    'DJINN_RING_TURNOVER_ALLOWED_MODELS', '').split(',') if item.strip()}):
                        raise RuntimeError('IMMUTABLE_HOST_WEIGHTS_PROFILE: known immutable turnover roster required')
                    from ..backend.runtime.host_weights import get_immutable_host_source
                    # The mode that produced `digest`, so re-verification
                    # cannot silently use a different one.
                    host_source = get_immutable_host_source(
                        digest, state_dict, digest_mode=digest_mode)
                    model._djinn_immutable_host_source = host_source
                # Keep cache -> ring lock order used by guarded retirement.
                # Publication participates in the shared failure protocol.
                with self.lock:
                    assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
                    if fingerprint in self.models:
                        return self._matches_cached_registration_locked(
                            fingerprint, label, digest, identity_digest)
                    def publish(manager):
                        self._digests[fingerprint] = digest
                        if identity_digest is not None:
                            self._registration_identities[fingerprint] = identity_digest
                        self._publish_model_locked(fingerprint, model)
                    with _phase().phase("ring_attach"):
                        mgr = attach_ring_streaming(
                            model=model, fingerprint=fingerprint,
                            device=self.vmu.device, capacity_bytes=capacity_bytes,
                            content_digest=digest, publish=publish,
                            **({'host_source': host_source} if host_source is not None else {}),
                        )
                    streaming = bool(getattr(mgr, "streaming_active", False))
            except Exception:
                logger.exception(
                    "Ring streaming could not be attached/published for %s; refusing registration.",
                    label,
                )
                return False

            if streaming:
                logger.info(f"✅ Model {fingerprint[:8]} registered WITH ring buffer streaming")
            else:
                logger.info(
                    f"Model {fingerprint[:8]} registered in the ring but fits "
                    f"resident; it is NOT streaming. Ring capacity "
                    f"{capacity_bytes / 1024**3:.2f} GB exceeds the model."
                )
            return True

        if mode not in FULL_CONTENT_MODES:
            logger.warning(
                "%s=%s: exact full-byte registration verification remains required; "
                "sample mode disables sharing. Use %s=%s for content sharing.",
                DIGEST_MODE_ENV,
                mode,
                DIGEST_MODE_ENV,
                DIGEST_MODE_FULL,
            )
        # Content-addressed: the key is the content and nothing else, so
        # identical weights share one copy no matter which fingerprint, tenant
        # or public name registered them, and different weights cannot collide.
        #
        # Deliberately NOT f"{fingerprint}/{digest}". That also fixes the
        # aliasing, but it silently stops two identities with identical content
        # from sharing -- two spellings of one model, or one pinned and one
        # unpinned load, would each get their own copy -- which throws away the
        # deduplication the Text Segment exists to provide. Attribution belongs
        # in metadata (see _text_labels and stats()), not in the key.
        #
        # ...but ONLY a full digest may decide sharing. A sampled digest reads a
        # bounded window per tensor, so by construction there exist differing
        # checkpoints it cannot distinguish -- ``sample`` mode's own test asserts
        # exactly that. Keying on it would mean two checkpoints differing only
        # outside the sampled windows (a merged adapter touching part of a large
        # embedding is the realistic case) silently share one copy, and one tenant
        # computes on another's weights with registration reporting success. Salting
        # the offsets closed forgery, not collision.
        #
        # Preserve the explicit no-sharing preference of legacy sample mode;
        # its offered bytes have still received full verification above.
        text_key = prospective_text_key
        if mode not in FULL_CONTENT_MODES:
            logger.warning(
                "%s=%s: registering %s as an UNSHARED Text Segment entry. A sampled "
                "digest cannot prove two checkpoints are identical, so it must not "
                "decide sharing; this registration will not deduplicate against any "
                "other. Use %s=%s for content-addressed sharing.",
                DIGEST_MODE_ENV,
                mode,
                label,
                DIGEST_MODE_ENV,
                DIGEST_MODE_FULL,
            )

        with self.lock:
            if fingerprint in self.models:
                # The digest is what makes this check possible. Comparing only
                # fingerprints here is how the original aliasing survived the
                # content-addressing fix: a second registration of one fingerprint
                # with DIFFERENT weights returned success and left the caller
                # executing against the first registrant's content.
                return self._matches_cached_registration_locked(
                    fingerprint, label, digest, identity_digest)

            try:
                with _phase().phase("text_load"):
                    loaded_now = self.vmu.load_model_to_text(text_key, state_dict)
            except Exception:
                logger.exception(
                    "Cannot register %s (%s): Text Segment load failed",
                    fingerprint[:8],
                    label,
                )
                return False

            if loaded_now:
                logger.info(
                    "✅ Model %s weights loaded into Text Segment as %s (%.1fMB)",
                    label,
                    text_key[:20],
                    total_weight_bytes / 1024 ** 2,
                )
            else:
                logger.info(
                    "ℹ️  Model %s shares Text Segment entry %s (identical content)",
                    label,
                    text_key[:20],
                )

            entry = self.vmu.text_segment.loaded_models.get(text_key)
            if entry is None:
                logger.error(
                    "Cannot register %s (%s): Text Segment reports no entry %s after loading",
                    fingerprint[:8],
                    label,
                    text_key[:20],
                )
                self._release_text_locked(text_key)
                return False

            with _phase().phase("rebind"):
                problems = self._rebind_to_text_views(model, state_dict, entry)
            if problems:
                # Binding a view whose shape or dtype disagrees with its target, or
                # leaving a weight unbacked, silently produces a wrong model. Refuse
                # instead, and hand back the reference taken above.
                logger.error(
                    "Cannot register %s (%s): Text Segment views do not match the model:\n  %s",
                    fingerprint[:8],
                    label,
                    "\n  ".join(problems[:20]),
                )
                self._release_text_locked(text_key)
                return False

            if torch.cuda.is_available():
                parameters = list(model.parameters())
                model_device = parameters[0].device if parameters else None
                if model_device is not None and model_device != self.vmu.device:
                    logger.warning(
                        "Model parameters not on expected device: %s vs %s",
                        model_device,
                        self.vmu.device,
                    )

            model.eval()
            self._text_keys[fingerprint] = text_key
            self._digests[fingerprint] = digest
            if identity_digest is not None:
                self._registration_identities[fingerprint] = identity_digest
            self._text_labels.setdefault(text_key, label)
            self._publish_model_locked(fingerprint, model)

            text_stats = self.vmu.text_segment.get_stats()
            logger.info(
                f"✅ Model {fingerprint[:8]} cached with Text Segment backing: "
                f"{text_stats['loaded_bytes'] / 1024**2:.1f}MB total weights, "
                f"{text_stats['loaded_models_count']} distinct entries"
            )
            return True

    def _matches_cached_registration_locked(self, fingerprint, label, digest, identity_digest):
        """Check content plus any offered service identity; caller holds lock."""
        if self._ready_placement_locked(fingerprint) is None:
            return False
        if self._digests.get(fingerprint) != digest:
            return self._refuse_content_conflict(fingerprint, label, digest)
        if (identity_digest is not None
                and self._registration_identities.get(fingerprint) != identity_digest):
            # Equal tensor bytes do not establish architecture/configuration.
            # Never adopt a descriptor onto an unbound competing registration.
            logger.error('Registration descriptor conflict or unbound incumbent for %s', fingerprint)
            return False
        return True

    def _publish_model_locked(self, fingerprint, model):
        """Publish one fresh placement after content/descriptor and binding."""
        content = self._digests.get(fingerprint)
        if content is None:
            raise RuntimeError('MODEL_PLACEMENT_IDENTITY: full content identity is required')
        self._placement_counter += 1
        identity = {
            'schema': 'djinn.placement/1', 'worker_id': self.worker_id,
            'incarnation': self._placement_counter, 'fingerprint': fingerprint,
            'content_digest': content,
            'descriptor_digest': self._registration_identities.get(fingerprint),
        }
        manager = getattr(model, '_djinn_ring_streaming', None)
        registration = None
        if manager is not None:
            registration = manager.ring_buffer.registrations[fingerprint]
            manager.placement_identity = dict(identity)
            registration.placement_identity = dict(identity)
            registration.placement_active = True
        record = {'identity': identity, 'model': model, 'registration': registration}
        self._placements[fingerprint] = record
        model._djinn_placement_identity = dict(identity)
        self.models[fingerprint] = model

    def _ready_placement_locked(self, fingerprint):
        """Return current usable placement; caller holds cache -> ring order."""
        from .ring_buffer_model_cache import assert_ring_registration_not_poisoned
        try:
            assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
        except RuntimeError:
            return None
        record = self._placements.get(fingerprint)
        model = self.models.get(fingerprint)
        if (record is None or record['model'] is not model
                or getattr(model, '_djinn_ring_turnover_failed', False)
                or getattr(model, '_djinn_placement_identity', None) != record['identity']
                or not getattr(getattr(model, '_djinn_immutable_host_source', None), 'valid', True)):
            return None
        registration = record['registration']
        if registration is not None:
            manager = getattr(model, '_djinn_ring_streaming', None)
            if (manager is None or manager.ring_buffer.registrations.get(fingerprint) is not registration
                    or not getattr(registration, 'placement_active', False)
                    or getattr(manager, 'placement_identity', None) != record['identity']
                    or registration.placement_identity != record['identity']):
                return None
        return record

    def get_placement_identity(self, fingerprint):
        """Defensive copy of READY identity, or None for absent/failed owners."""
        with self.lock:
            record = self._ready_placement_locked(fingerprint)
            return None if record is None else dict(record['identity'])

    @contextmanager
    def placement_lease(self, fingerprint, *, expected=None, expected_model=None):
        """Borrow READY placement while the caller retains GPU admission.

        This lease does not acquire GPU admission or permit concurrent forwards.
        Explicit turnover refuses while any such owner remains live.
        """
        with self.lock:
            record = self._ready_placement_locked(fingerprint)
            if (record is None or (expected is not None and expected != record['identity'])
                    or (expected_model is not None and record['model'] is not expected_model)):
                raise RuntimeError('MODEL_PLACEMENT_STALE: requested placement is not READY')
            incarnation = record['identity']['incarnation']
            self._placement_borrows[incarnation] = self._placement_borrows.get(incarnation, 0) + 1
            lease = _ModelPlacementLease(self, fingerprint, record)
        try:
            yield lease
        finally:
            from .completion_safe_launch import quarantine_if_completion_unknown
            if not quarantine_if_completion_unknown(lease):
                with self.lock:
                    lease.live = False
                    lease.record = None
                    remaining = self._placement_borrows[incarnation] - 1
                    if remaining:
                        self._placement_borrows[incarnation] = remaining
                    else:
                        del self._placement_borrows[incarnation]

    def _turnover_placement_locked(self, fingerprint, model):
        if self.models.get(fingerprint) is model:
            record = self._ready_placement_locked(fingerprint)
            if record is not None:
                return dict(record['identity']), 'ready'
        elif self._retired_ring_models.get(fingerprint) is model:
            identity = self._retired_ring_metadata[fingerprint].get('placement_identity')
            if identity is not None:
                return dict(identity), 'retired'
        raise RuntimeError('RING_RETIREMENT_PERMIT: current placement identity is unavailable')

    def _refuse_content_conflict(
        self, fingerprint: str, label: str, digest: str
    ) -> bool:
        """Refuse a second registration of one fingerprint with other weights.

        Execution looks a model up by fingerprint alone -- that is the only
        identity available on the request -- so one fingerprint can address exactly
        one content. When two registrations disagree, the cache cannot satisfy
        both, and the choice is between serving one tenant the other's weights and
        refusing. Refusing is the only honest option; the previous behaviour
        returned success and silently served the first registrant's content.

        This is reachable because a ghost carries no weights, so the client-side
        fingerprint cannot see values: one public name, an unpinned revision, and
        identical architecture, shapes and dtypes produce one fingerprint for two
        different checkpoints. Pinning a revision separates them, which is what the
        error says to do. In normal operation it does not fire, because the worker
        resolves weights from its own cache by (model_id, revision) and two clients
        asking for the same pair get the same bytes.

        Always returns False, so it can be used as ``return self._refuse...(...)``.
        Caller holds ``self.lock``.
        """
        logger.error(
            "Refusing to register %s (%s): this fingerprint is already cached with "
            "different weights (cached digest %s, offered %s). Execution addresses "
            "models by fingerprint alone, so one fingerprint cannot serve two "
            "contents. Pin a revision so the two checkpoints get distinct "
            "identities.",
            fingerprint[:8],
            label,
            (self._digests.get(fingerprint) or "unknown")[:16],
            digest[:16],
        )
        return False

    def _rebind_to_text_views(
        self,
        model: nn.Module,
        state_dict: Dict[str, Any],
        entry: Dict[str, Any],
    ) -> List[str]:
        """Point the model's weights at the shared Text Segment copy.

        Validates first and mutates only when every check passes, so a rejected
        registration leaves the model object as it was rather than half-rebound.

        Returns:
            A list of problems. Empty means the model was rebound successfully.
        """
        param_views = entry.get("param_views") or {}
        # remove_duplicate=False is required, not stylistic. Tied weights share one
        # Parameter object under several names -- distilgpt2 ties lm_head.weight to
        # transformer.wte.weight -- and named_parameters() deduplicates by default,
        # so the tied alias appears in state_dict() but not in the default listing.
        # With the default, every tied model looks like it has an unresolvable view
        # and is refused. Both names resolve to the same object here, so each is
        # bound in turn and the last binding wins; the views hold identical bytes,
        # so the values are correct either way and the tie itself is preserved
        # because it is one object.
        named_params = dict(model.named_parameters(remove_duplicate=False))
        named_buffers = dict(model.named_buffers(remove_duplicate=False))

        # state_dict holds persistent parameters and buffers. Buffers absent from
        # it are non-persistent, are never stored in the Text Segment, and so are
        # legitimately uncovered.
        persistent = set(state_dict)
        non_persistent_buffers = set(named_buffers) - persistent

        problems: List[str] = []
        bindings: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for name, view in param_views.items():
            target = named_params.get(name)
            if target is None:
                target = named_buffers.get(name)
            if target is None:
                problems.append(f"{name}: no matching parameter or buffer on the model")
                continue
            if tuple(view.shape) != tuple(target.shape):
                problems.append(
                    f"{name}: view shape {tuple(view.shape)} != model shape {tuple(target.shape)}"
                )
                continue
            if view.dtype != target.dtype:
                problems.append(
                    f"{name}: view dtype {view.dtype} != model dtype {target.dtype}"
                )
                continue
            bindings.append((target, view))

        if problems:
            # Report addressing failures before coverage: a view that could not be
            # matched at all makes the coverage question meaningless.
            return problems

        # Coverage is checked by OBJECT, not by name. Tied weights are one object
        # under several names, so a Text Segment that stores one copy per distinct
        # tensor legitimately carries a view for only the canonical name -- the
        # alias is backed through the same object. Checking `required - param_views`
        # by name instead refuses every tied model (which is most causal LMs) as
        # soon as the segment de-duplicates, with the misleading complaint that a
        # weight would be unbacked.
        required = (set(named_params) | set(named_buffers)) - non_persistent_buffers
        bound_objects = {id(target) for target, _ in bindings}
        for name in sorted(required):
            target = named_params.get(name)
            if target is None:
                target = named_buffers.get(name)
            # Explicit None checks throughout: `a.get(n) or b.get(n)` invokes
            # Tensor.__bool__ and raises for anything with more than one element.
            if target is not None and id(target) not in bound_objects:
                problems.append(
                    f"{name}: no Text Segment view, weight would be unbacked"
                )

        if problems:
            return problems

        with torch.no_grad():
            for target, view in bindings:
                target.data = view

        # Non-persistent buffers own their storage, so they still need to reach the
        # device. Re-read the buffers: the loop above replaced .data on some of
        # them, making a device check captured earlier stale.
        for name, buffer in model.named_buffers(remove_duplicate=False):
            if name in non_persistent_buffers and buffer.device != self.vmu.device:
                buffer.data = buffer.to(self.vmu.device)

        return []

    def get_model(self, fingerprint: str) -> Optional[nn.Module]:
        """
        Get model from cache.

        Args:
            fingerprint: Model fingerprint

        Returns:
            Usable model if found, None otherwise. Poisoned ownership is retained
            internally but is never returned as an executable cache entry.
        """
        with self.lock:
            record = self._ready_placement_locked(fingerprint)
            return None if record is None else record['model']

    def validate_cached_registration(self, fingerprint: str, *, state_dict=None,
                                     registration_identity=None) -> Optional[bool]:
        """Validate one registration retry, never a per-forward operation.

        None means not cached. True means the offered full state or a previously
        bound immutable checkpoint descriptor agrees and its ring is usable.
        Poisoned IDs return False even if no usable cache entry remains.
        """
        with self.lock:
            from .ring_buffer_model_cache import assert_ring_registration_not_poisoned
            try:
                assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
            except RuntimeError:
                return False
            if getattr(self.models.get(fingerprint), '_djinn_ring_turnover_failed', False):
                return False
            if fingerprint not in self.models:
                return None
            if self._ready_placement_locked(fingerprint) is None:
                return False
        if (state_dict is None) == (registration_identity is None):
            raise ValueError("exactly one registration identity source is required")
        digest = (digest_state_dict(state_dict, full_content_mode()) if state_dict is not None
                  else self._registration_identity_digest(registration_identity))
        with self.lock:
            # Hashing can release the GIL. Recheck under cache -> ring lock
            # order before publishing the cache-hit decision.
            try:
                assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
            except RuntimeError:
                return False
            if getattr(self.models.get(fingerprint), '_djinn_ring_turnover_failed', False):
                return False
            if fingerprint not in self.models:
                return None
            if self._ready_placement_locked(fingerprint) is None:
                return False
            expected = (self._digests.get(fingerprint) if state_dict is not None
                        else self._registration_identities.get(fingerprint))
            return expected is not None and expected == digest

    @staticmethod
    def _registration_identity_digest(identity) -> str:
        if not isinstance(identity, dict) or not identity:
            raise ValueError("registration identity must be a nonempty descriptor")
        return hashlib.sha256(json.dumps(identity, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def bind_registration_identity(self, fingerprint: str, identity) -> None:
        """Confirm an existing binding; new identities belong in register_model.

        Publication cannot retroactively adopt a descriptor onto an executable
        model whose architecture might come from a different caller.
        """
        digest = self._registration_identity_digest(identity)
        with self.lock:
            from .ring_buffer_model_cache import assert_ring_registration_not_poisoned
            assert_ring_registration_not_poisoned(fingerprint, self.vmu.device)
            if fingerprint not in self.models:
                raise KeyError("cannot bind identity to an absent model")
            if getattr(self.models[fingerprint], '_djinn_ring_turnover_failed', False):
                raise RuntimeError('RING_RETIREMENT_FAILED: worker restart required')
            prior = self._registration_identities.get(fingerprint)
            if prior is None:
                raise ValueError("unbound registration: supply registration_identity to register_model")
            if prior != digest:
                raise ValueError("fingerprint already bound to another registration identity")

    @contextmanager
    def ring_turnover_scope(self, fingerprint, *, assert_quiescent):
        """Trusted service-only capability for known immutable model turnover.

        Caller must hold GPU admission exclusion throughout this synchronous
        context (no await), and the callback must verify ownership of that guard
        plus zero live/queued execution and persistent-state references. The
        public service restricts this to its explicitly selected model roster.
        An arbitrary boolean or a lock's .locked() state is insufficient.
        """
        if not callable(assert_quiescent):
            raise RuntimeError('RING_RETIREMENT_PERMIT: a live validator is required')
        # This is a threading.Lock taken from the asyncio loop. A holder on this
        # thread would deadlock rather than delay, so any wait here belongs to
        # another thread -- and the loop is blocked for its whole duration.
        # Record how long, and what the other threads were doing.
        import sys as _sys, threading as _th, time as _tm, traceback as _tb
        _began = _tm.perf_counter()
        def _other_thread_stacks():
            _names = {t.ident: t.name for t in _th.enumerate()}
            _out = {}
            for _ident, _frame in _sys._current_frames().items():
                if _ident == _th.get_ident():
                    continue
                _out[_names.get(_ident, str(_ident))] = [
                    f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}"
                    for f in _tb.extract_stack(_frame)[-10:]]
            return _out

        _samples = []
        if not self.lock.acquire(timeout=0.25):
            # Two samples five seconds apart: a holder stuck on one call looks
            # identical in both, one making progress does not.
            _samples.append({'at_s': 0.25, 'stacks': _other_thread_stacks()})
            if not self.lock.acquire(timeout=5.0):
                _samples.append({'at_s': 5.25, 'stacks': _other_thread_stacks()})
                self.lock.acquire()
        self._last_scope_contention = _samples or None
        self._last_scope_lock_wait_s = _tm.perf_counter() - _began
        try:
            if self._ring_turnover_active is not None:
                raise RuntimeError('RING_RETIREMENT_PERMIT: nested turnover scope')
            model = self.models.get(fingerprint)
            if model is None:
                model = self._retired_ring_models.get(fingerprint)
            if model is None:
                raise RuntimeError('RING_RETIREMENT_UNKNOWN: fingerprint is not cached or retired')
            if getattr(model, '_djinn_ring_turnover_failed', False):
                raise RuntimeError('RING_RETIREMENT_FAILED: restart after partial turnover failure')
            _pb = _tm.perf_counter()
            permit = _RingTurnoverPermit(_TURNOVER_PERMIT_KEY, self, fingerprint, model, assert_quiescent)
            self._permit_build_s = _tm.perf_counter() - _pb
            self._ring_turnover_active = permit
        finally:
            self.lock.release()
        try:
            _vb = _tm.perf_counter()
            permit.validate(fingerprint, model)
            self._permit_validate_s = _tm.perf_counter() - _vb
            yield permit
        finally:
            permit.live = False
            self._ring_turnover_active = None

    def retire_ring_model(self, fingerprint, *, permit):
        """Explicit synchronous retirement; ordinary unregister remains strict."""
        if not isinstance(permit, _RingTurnoverPermit) or permit.cache is not self:
            raise RuntimeError('RING_RETIREMENT_PERMIT: permit belongs to another cache')
        import time as _tm
        from .registration_phase_trace import registration_trace
        # The trace computes its own total before writing its record, so it
        # cannot see its own teardown. Bracket the whole call from outside it.
        self._retire_entry_s = _tm.perf_counter()
        self._retire_inner_s = None
        with registration_trace(f'retire:{fingerprint[:12]}', fingerprint=fingerprint,
                                operation='retire'), self.lock:
            model = self.models.get(fingerprint)
            permit.validate(fingerprint, model)
            placement = dict(permit.placement)
            if self._placement_borrows.get(placement['incarnation'], 0):
                raise RuntimeError('RING_RETIREMENT_BUSY: a placement lease remains active')
            if fingerprint in self._text_keys:
                raise RuntimeError('RING_RETIREMENT_BINDINGS: ordinary Text entries are not supported')
            manager = getattr(model, '_djinn_ring_streaming', None)
            if manager is None:
                raise RuntimeError('RING_RETIREMENT_BINDINGS: active model is not ring-managed')
            ring = manager.ring_buffer
            from .ring_buffer_model_cache import retire_ring_streaming
            provider = self._ring_retirement_source_provider
            sources = None if provider is None else provider.prepare_retirement(
                cache=self, fingerprint=fingerprint, model=model)
            try:
                if sources is None:
                    receipt = retire_ring_streaming(model=model, fingerprint=fingerprint, permit=permit)
                else:
                    receipt = retire_ring_streaming(model=model, fingerprint=fingerprint,
                                                    permit=permit, resident_sources=sources)
            except BaseException:
                if (manager._retirement_mutation_started
                        or getattr(model, '_djinn_ring_retired', False)):
                    # Guard installation begins the mutating phase. Preserve
                    # the registration and forbid retries after partial detach.
                    manager._poison_retained_retirement()
                    record = self._placements.get(fingerprint)
                    if record is not None and record['registration'] is not None:
                        record['registration'].placement_active = False
                raise
            self.models.pop(fingerprint)
            record = self._placements.pop(fingerprint)
            record['registration'].placement_active = False
            self._retired_ring_models[fingerprint] = model
            self._retired_ring_metadata[fingerprint] = {
                'device': str(ring.device), 'capacity_bytes': ring.capacity_bytes,
                'ring': ring,
                'placement_identity': placement,
            }
            storages = {t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                        for t in list(model.parameters()) + list(model.buffers())}
            receipt['host_retained_unique_storage_bytes'] = sum(storages.values())
            receipt['placement_identity'] = placement
            self._retire_inner_s = _tm.perf_counter() - self._retire_entry_s
            receipt['retire_inner_s'] = self._retire_inner_s
            _result = receipt
        # Everything from here is the epilogue: the with-exits ran, locals are
        # dropping, and refcounts are falling. Freeing this model's pinned host
        # blocks lands here, not in the transition the receipt describes.
        _after_with = _tm.perf_counter() - self._retire_entry_s
        import gc as _gc
        _g0 = _tm.perf_counter()
        _collected = _gc.collect()
        _gc_s = _tm.perf_counter() - _g0
        _result['retire_after_with_s'] = _after_with
        _result['retire_epilogue_gc_s'] = _gc_s
        _result['retire_epilogue_gc_objects'] = _collected
        return _result

    def reactivate_ring_model(self, fingerprint, *, permit):
        """Rebind the retained host model in the same ring, with charged copies.

        No disk reload and no implicit cache hit for a retired fingerprint. A
        conflicting fractional registration still fails before ring writes.
        An attach failure leaves the model unservable until worker restart;
        arbitrary rollback of partially installed hooks is out of this PoC.
        """
        if not isinstance(permit, _RingTurnoverPermit) or permit.cache is not self:
            raise RuntimeError('RING_RETIREMENT_PERMIT: permit belongs to another cache')
        with self.lock:
            model = self._retired_ring_models.get(fingerprint)
            permit.validate(fingerprint, model)
            if model is None or fingerprint in self.models:
                raise RuntimeError('RING_REACTIVATION_STATE: model is not exclusively retired')
            metadata = self._retired_ring_metadata[fingerprint]
            provider = self._ring_retirement_source_provider
            if provider is not None:
                provider.validate_reactivation(cache=self, fingerprint=fingerprint, model=model)
            from .ring_buffer_model_cache import attach_ring_streaming, preflight_ring_reactivation
            preflight_ring_reactivation(model=model, fingerprint=fingerprint,
                                        expected_ring=metadata['ring'])
            try:
                host_source = getattr(model, '_djinn_immutable_host_source', None)
                if host_source is not None:
                    host_source.validate(verify_bytes=True)
                manager = attach_ring_streaming(
                    model=model, fingerprint=fingerprint,
                    device=metadata['device'], capacity_bytes=metadata['capacity_bytes'],
                    content_digest=self._digests.get(fingerprint),
                    **({'host_source': host_source} if host_source is not None else {}))
                # Retirement also moved non-persistent buffers (e.g. GPT-2's
                # causal attention masks) to host. They are absent from the
                # ring's state_dict and therefore not restored by weight hooks.
                # The executor may reuse its placement cache for this same
                # Python model identity, so complete buffer placement HERE,
                # before publication, rather than relying on its first-use path.
                target_device = manager.ring_buffer.device
                moved_buffers = moved_buffer_bytes = buffer_h2d_bytes = 0
                for buffer in model.buffers():
                    if buffer.device != target_device:
                        payload = buffer.numel() * buffer.element_size()
                        is_h2d = buffer.device.type == 'cpu' and target_device.type == 'cuda'
                        buffer.data = buffer.to(target_device)
                        moved_buffers += 1
                        moved_buffer_bytes += payload
                        buffer_h2d_bytes += payload if is_h2d else 0
                if manager.ring_buffer.device.type == 'cuda':
                    torch.cuda.synchronize(manager.ring_buffer.device)
                # Refresh ownership after canonical CPU rebinding and buffer
                # placement, before READY. A previous model lease must not keep
                # obsolete packed block sources across repeated reactivation.
                if getattr(model, '_djinn_host_load_lease', None) is not None:
                    from .host_load_admission import finish_host_load
                    finish_host_load(model, published=True)
                permit.validate(fingerprint, model)
                if provider is not None:
                    provider.record_reactivation(cache=self, fingerprint=fingerprint, model=model)
            except BaseException as exc:
                if provider is None and not isinstance(exc, Exception):
                    # Preserve the default path's exception semantics; the
                    # retained-authority extension additionally poisons aborts.
                    raise
                # The old forward guards remain installed; do not publish a
                # cache hit or retry from potentially rebound host parameters.
                model._djinn_ring_turnover_failed = True
                if provider is not None:
                    provider.poison(fingerprint, 'reactivation placement failed')
                raise
            for handle in model._djinn_ring_retired_guards:
                handle.remove()
            model._djinn_ring_retired_guards = []
            model._djinn_ring_retired = False
            self._publish_model_locked(fingerprint, model)
            del self._retired_ring_models[fingerprint]
            del self._retired_ring_metadata[fingerprint]
            # The new ring/source leases now own all streamed backing, and
            # placement has completed. The optional image provider still owns
            # its resident images across active placements, so keep that lease.
            if provider is None:
                lease = getattr(model, '_djinn_retirement_host_lease', None)
                if lease is not None:
                    lease.release()
                    model._djinn_retirement_host_lease = None
            registration = manager.ring_buffer.registrations[fingerprint]
            return {
                'model_id': fingerprint, 'reactivated': True,
                'previous_placement_identity': dict(permit.placement),
                'placement_identity': dict(self._placements[fingerprint]['identity']),
                'registration_model_ids': sorted(manager.ring_buffer.registrations),
                'resident_h2d_payload_bytes': sum(a.size_bytes for name, a in registration.layer_allocations.items()
                                                if a.is_resident and name not in registration.resident_alias_map),
                'streamed_payload_bytes_per_pass': registration.streamed_bytes,
                'moved_buffers': moved_buffers,
                'moved_buffer_payload_bytes': moved_buffer_bytes,
                'buffer_h2d_payload_bytes': buffer_h2d_bytes,
                'device_synchronized': manager.ring_buffer.device.type == 'cuda',
                'host_checkpoint_reused': True,
            }

    def unregister_model(self, fingerprint: str) -> bool:
        """Drop a non-ring cache entry, decrementing its logical Text reference.

        Text regions remain owned until a future liveness-safe reclaimer exists.
        Ring-backed modules cannot be retired here: their shared registration
        and outstanding views outlive this cache entry. Refuse before mutation
        instead of returning success and stranding an exclusive registration.

        Returns:
            True if the fingerprint was cached.
        """
        with self.lock:
            if fingerprint not in self.models:
                return False
            record = self._placements.get(fingerprint)
            if record is not None and self._placement_borrows.get(record['identity']['incarnation'], 0):
                raise RuntimeError('MODEL_PLACEMENT_BUSY: placement lease remains active')
            self._check_retirement_supported(self.models[fingerprint])
            self.models.pop(fingerprint, None)
            self._placements.pop(fingerprint, None)
            self._digests.pop(fingerprint, None)
            self._registration_identities.pop(fingerprint, None)
            text_key = self._text_keys.pop(fingerprint, None)
            if text_key is not None:
                self._release_text_locked(text_key)
            return True

    def clear(self):
        """Clear logical cache entries only if none requires ring retirement."""
        with self.lock:
            if self._placement_borrows:
                raise RuntimeError('MODEL_PLACEMENT_BUSY: placement leases remain active')
            for model in self.models.values():
                self._check_retirement_supported(model)
            text_keys = list(self._text_keys.values())
            self.models.clear()
            self._placements.clear()
            self._text_keys.clear()
            self._digests.clear()
            self._registration_identities.clear()
            for text_key in text_keys:
                self._release_text_locked(text_key)
            logger.info("Model cache cleared")

    @staticmethod
    def _check_retirement_supported(model):
        if getattr(model, "_djinn_ring_streaming", None) is not None:
            raise RuntimeError(
                "RING_RETIREMENT_UNSUPPORTED: shared ring registrations cannot "
                "be safely retired while module/slot views may survive; restart "
                "the worker to change its exclusive streamed checkpoint"
            )

    def _release_text_locked(self, text_key: str) -> None:
        """Hand back one Text Segment reference. Caller holds ``self.lock``."""
        release = getattr(self.vmu, "unload_model_from_text", None)
        if release is None:
            # Audit probes and tests supply minimal VMU doubles. Say so rather
            # than raising through a broad except and looking like a real fault.
            logger.debug(
                "VMU %s cannot release Text Segment entries; skipping %s",
                type(self.vmu).__name__,
                text_key[:20],
            )
            return
        try:
            freed = release(text_key)
        except Exception:
            logger.exception("Failed to release Text Segment entry %s", text_key[:20])
            return
        if freed:
            self._text_labels.pop(text_key, None)
            logger.debug("Released Text Segment entry %s", text_key[:20])

    def stats(self) -> Dict[str, Any]:
        """Observable sharing state.

        ``shared_entries`` is the interesting number: it is what the Text Segment
        actually buys, and it was unobservable while the key was a model name.
        """
        with self.lock:
            per_entry: Dict[str, int] = {}
            for text_key in self._text_keys.values():
                per_entry[text_key] = per_entry.get(text_key, 0) + 1
            return {
                "cached_models": len(self.models),
                "text_entries": len(per_entry),
                "shared_entries": sum(1 for count in per_entry.values() if count > 1),
                "digest_mode": _digest_mode(),
                "entries": [
                    {
                        "text_key": text_key,
                        "label": self._text_labels.get(text_key),
                        "held_by_models": count,
                    }
                    for text_key, count in sorted(per_entry.items())
                ],
            }


# Global instance
_global_cache: Optional[ModelCacheV23] = None


def get_model_cache_v23() -> ModelCacheV23:
    """Get or create global model cache v2.3."""
    global _global_cache
    if _global_cache is None:
        _global_cache = ModelCacheV23()
    return _global_cache
