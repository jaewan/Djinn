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
import logging
import os
import secrets
import uuid
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# How thoroughly to digest weights when deriving the content-addressed key.
#
#   "full"   (default) hash every byte. The key then identifies content exactly,
#            so two different checkpoints cannot share storage. One CPU pass over
#            weights already in host memory, paid once per distinct checkpoint at
#            registration. Measured on this host: 482 MB (distilgpt2 fp32, 77
#            tensors) in 0.89 s, against 1.84 s for the from_pretrained that
#            produced those weights -- about 48% on top of loading. blake2b is used
#            because it is ~1.5x faster here than sha256 (0.54 vs 0.36 GB/s) at the
#            same cryptographic strength; this host has no SHA hardware
#            acceleration, so sha256 took 1.29 s for the same weights.
#   "sample" hash name, shape, dtype, byte count, and a bounded number of
#            contiguous chunks at process-private offsets in each tensor. Genuinely
#            O(chunks) memory traffic rather than a strided read of everything, so
#            the cost is independent of model size: 6 ms for the same distilgpt2
#            weights, 0.3% of loading. It detects any difference touching a
#            sampled chunk --
#            a rescaled, retrained, or substituted tensor differs almost
#            everywhere -- but cannot guarantee that two checkpoints differing in
#            a handful of elements get distinct keys.
#
#            Because of that, a sampled digest is NOT allowed to decide sharing: its
#            entries are keyed uniquely and never deduplicate. Keying on it would
#            mean two checkpoints differing only outside the sampled windows -- a
#            merged adapter touching part of a large embedding is the realistic case,
#            and 64 KiB of a 77 MB tensor is 0.08% coverage -- silently share one
#            copy, so one tenant would compute on another's weights while
#            registration reported success. That is the same wrong-output class this
#            module was rewritten to eliminate, so the mode trades away dedup instead
#            of correctness. Chosen explicitly and logged at WARNING.
#
#            Keeping both cheapness and dedup is possible and is not implemented:
#            use the sample only to find a candidate entry, then compare the full
#            bytes against the stored region on the device -- a device-side compare
#            of already-resident bytes, not another host-side hash -- before sharing.
#
#            Sampling is salted per process, so which bytes are read and the digest
#            they produce cannot be predicted from outside the worker. Unsalted,
#            sampling is not merely weaker detection but a forgeable cross-tenant
#            substitution vector: the offsets would be fixed and public, and a
#            caller able to supply weight bytes -- the non-ghost registration path
#            accepts weights_binary -- could craft a checkpoint agreeing with a
#            victim's sampled chunks and be handed the victim's shared copy. The
#            salt costs nothing, because the Text Segment lives and dies with the
#            process and nothing needs digests stable across restarts.
#
# A GPU-side checksum would be far faster still, since the weights land on the
# device anyway, but torch offers no cryptographic hash and hand-rolling one to
# key a multi-tenant weight cache is not a good trade.
DIGEST_MODE_ENV = "DJINN_TEXT_SEGMENT_DIGEST"
DIGEST_MODE_FULL = "full"
DIGEST_MODE_SAMPLE = "sample"
_SAMPLE_CHUNKS_PER_TENSOR = 8
_SAMPLE_CHUNK_BYTES = 8 * 1024

# Process-private, so sampled offsets and digests are unpredictable outside this
# worker. Regenerated every start; sharing is only ever within one process.
_SAMPLE_SALT = secrets.token_bytes(32)


def _digest_mode() -> str:
    mode = (os.environ.get(DIGEST_MODE_ENV) or DIGEST_MODE_FULL).strip().lower()
    if mode not in (DIGEST_MODE_FULL, DIGEST_MODE_SAMPLE):
        logger.warning(
            "Unrecognized %s=%r; using %r",
            DIGEST_MODE_ENV,
            mode,
            DIGEST_MODE_FULL,
        )
        return DIGEST_MODE_FULL
    return mode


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


def digest_state_dict(state_dict: Dict[str, Any], mode: Optional[str] = None) -> str:
    """Content digest of the weights about to be stored.

    Names, shapes and dtypes are always folded in, so two checkpoints whose
    tensors are permutations of one another cannot collide even under sampling.
    Iteration is sorted so the digest does not depend on ``state_dict`` ordering.
    """
    mode = mode or _digest_mode()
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

    return hasher.hexdigest()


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
        # Text Segment key -> diagnostic label of the first registrant.
        self._text_labels: Dict[str, str] = {}
        self.lock = threading.Lock()

        logger.info("✅ ModelCacheV23 initialized")

    def register_model(
        self,
        fingerprint: str,
        model: nn.Module,
        model_id: Optional[str] = None,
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

        try:
            state_dict = model.state_dict()
        except Exception:
            logger.exception(
                "Cannot register %s (%s): state_dict() failed",
                fingerprint[:8],
                label,
            )
            return False

        total_weight_bytes = sum(
            w.numel() * w.element_size()
            for w in state_dict.values()
            if isinstance(w, torch.Tensor)
        )
        total_weight_gb = total_weight_bytes / (1024 ** 3)

        # Get available GPU memory
        if torch.cuda.is_available():
            free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info(self.vmu.device)
            available_vram_gb = free_memory_bytes / (1024 ** 3)
        else:
            available_vram_gb = 80.0  # Assume 80GB if can't query

        # Determine if ring buffer should be used (model > 80% of available VRAM)
        should_use_ring_buffer = total_weight_gb > (available_vram_gb * 0.8)

        if should_use_ring_buffer:
            logger.info(
                f"Model {label} is {total_weight_gb:.1f}GB (>{available_vram_gb * 0.8:.1f}GB threshold). "
                f"Using ring buffer for streaming."
            )
            # Ring buffer will be handled by RingBufferModelCache wrapper in ResilientModelHandler
            # Just store the model as-is (hooks will be installed by the wrapper).
            # No Text Segment entry, so no sharing and no aliasing exposure.
            with self.lock:
                if fingerprint in self.models:
                    logger.debug(f"Model {fingerprint[:8]} already in cache")
                    return True
                model.eval()
                self.models[fingerprint] = model
            logger.info(f"✅ Model {fingerprint[:8]} registered for ring buffer streaming")
            return True

        mode = _digest_mode()
        if mode != DIGEST_MODE_FULL:
            logger.warning(
                "%s=%s: Text Segment keys are derived from a bounded sample of "
                "each tensor, so two checkpoints differing in very few elements "
                "may share one copy. Use %s=%s for exact content addressing.",
                DIGEST_MODE_ENV,
                mode,
                DIGEST_MODE_ENV,
                DIGEST_MODE_FULL,
            )
        try:
            # Computed WITHOUT self.lock. This is the expensive step -- 0.89 s for
            # distilgpt2, proportional to model size -- and it only reads the
            # caller's own model object, so holding the lock across it would stall
            # every concurrent get_model() at execution time for the duration.
            digest = digest_state_dict(state_dict, mode)
        except Exception:
            logger.exception(
                "Cannot register %s (%s): failed to digest weights",
                fingerprint[:8],
                label,
            )
            return False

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
        # So in sample mode the entry is keyed uniquely and never shared. The mode
        # keeps its purpose -- avoiding a size-proportional hash at registration,
        # which matters at 13B scale -- and gives up cross-registration dedup to do
        # it. That trade is stated in the mode's documentation above. A design that
        # keeps both would use the sample only to find a candidate and then compare
        # the full bytes against the stored region on the device before sharing;
        # that is the right fix and is not implemented here.
        if mode == DIGEST_MODE_FULL:
            text_key = f"content-{digest}"
        else:
            text_key = f"unshared-{digest}-{uuid.uuid4().hex}"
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
                if self._digests.get(fingerprint) == digest:
                    logger.debug(f"Model {fingerprint[:8]} already in cache")
                    return True
                return self._refuse_content_conflict(fingerprint, label, digest)

            try:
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
            self.models[fingerprint] = model
            self._text_keys[fingerprint] = text_key
            self._digests[fingerprint] = digest
            self._text_labels.setdefault(text_key, label)

            text_stats = self.vmu.text_segment.get_stats()
            logger.info(
                f"✅ Model {fingerprint[:8]} cached with Text Segment backing: "
                f"{text_stats['loaded_bytes'] / 1024**2:.1f}MB total weights, "
                f"{text_stats['loaded_models_count']} distinct entries"
            )
            return True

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
            Model if found, None otherwise
        """
        with self.lock:
            return self.models.get(fingerprint)

    def unregister_model(self, fingerprint: str) -> bool:
        """Drop one model and release its share of the Text Segment.

        Releasing matters: ``load_model_weights`` reference-counts, so a cache that
        forgets a model without releasing leaves the weights resident and
        refcounted forever, and the Text Segment grows monotonically.

        Returns:
            True if the fingerprint was cached.
        """
        with self.lock:
            if fingerprint not in self.models:
                return False
            self.models.pop(fingerprint, None)
            self._digests.pop(fingerprint, None)
            text_key = self._text_keys.pop(fingerprint, None)
            if text_key is not None:
                self._release_text_locked(text_key)
            return True

    def clear(self):
        """Clear all cached models and release their Text Segment references."""
        with self.lock:
            text_keys = list(self._text_keys.values())
            self.models.clear()
            self._text_keys.clear()
            self._digests.clear()
            for text_key in text_keys:
                self._release_text_locked(text_key)
            logger.info("Model cache cleared")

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
