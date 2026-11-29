"""Cache-owned, opt-in immutable parameter images for the bounded R9-AK test.

The default runtime does not import this module or install a provider. Preparation
retains detached views of the *existing* ordinary retirement destinations; it
does not allocate/copy another weight payload. ``require_pinned=False`` exists
only for real CPU storage/lifetime tests, never for CUDA acquisition.
"""
from __future__ import annotations

import hashlib
import re
import time
import uuid
import weakref

import torch


SCHEMA = "r9ak-retirement-images/1"
MODES = frozenset({"copy_back", "reuse_image"})


def _refuse(message):
    raise RuntimeError("R9AK_IMAGE_REFUSED: " + message)


def _storage(tensor):
    return tensor.untyped_storage()._cdata


def _geometry(tensor):
    return (str(tensor.dtype), tuple(tensor.shape), tuple(tensor.stride()))


def _parameters(model):
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if not parameters or model.training:
        _refuse("nonempty eval model required")
    modules = dict(model.named_modules())
    parameter_storages = {_storage(parameter) for parameter in parameters.values()}
    for name, tensor in model.named_buffers(remove_duplicate=False):
        parent, _, leaf = name.rpartition(".")
        if leaf not in modules[parent]._non_persistent_buffers_set:
            _refuse("persistent buffers are outside the selected parameter profile")
        if _storage(tensor) in parameter_storages:
            _refuse("auxiliary storage aliases parameter storage")
    for tensor in parameters.values():
        if (tensor.layout != torch.strided or tensor.dtype != torch.float16
                or not tensor.is_contiguous() or not tensor.numel()):
            _refuse("only nonempty dense contiguous FP16 parameters are selected")
    return parameters


class RetiredImage:
    """Detached CPU tensor views and immutable identity/layout metadata."""

    def __init__(self, cache, fingerprint, model, *, revision, generation, require_pinned):
        self._cache = weakref.ref(cache)
        self._model = weakref.ref(model)
        self.fingerprint = fingerprint
        self.revision = revision
        self.generation = generation
        self.model_id = model.config._name_or_path
        self.require_pinned = require_pinned
        self._pinned_policy = require_pinned
        self.valid = True
        self.released = False
        self.poison_reason = None
        self._rows = []
        self._views = {}
        self._initial_digests = None
        self._verifications = 0
        parameters = _parameters(model)
        object_groups, storage_groups, shared_geometry = {}, {}, {}
        ring = cache._retired_ring_metadata[fingerprint]["ring"]
        ring_storage = _storage(ring.buffer)
        for name, parameter in parameters.items():
            if (parameter.device.type != "cpu" or _storage(parameter) == ring_storage
                    or (require_pinned and not parameter.is_pinned())):
                _refuse("prepared parameters must have independent pinned CPU backing")
            storage_id = _storage(parameter)
            object_group = object_groups.setdefault(id(parameter), len(object_groups))
            storage_group = storage_groups.setdefault(storage_id, len(storage_groups))
            geometry = (_geometry(parameter), parameter.storage_offset())
            previous = shared_geometry.setdefault(storage_id, (geometry, object_group))
            # Exact tied Parameter objects are supported. Distinct objects sharing
            # a partial/storage view are not silently split by this experiment.
            if previous != (geometry, object_group):
                _refuse("non-object or non-exact parameter aliases are unsupported")
            if object_group not in self._views:
                self._views[object_group] = parameter.detach()
            view = self._views[object_group]
            self._rows.append({
                "name": name, "device": str(view.device), "storage_id": storage_id,
                "storage_bytes": view.untyped_storage().nbytes(),
                "pinned": bool(view.is_pinned()), "shape": list(view.shape),
                "dtype": str(view.dtype), "stride": list(view.stride()),
                "storage_offset": view.storage_offset(),
                "logical_bytes": view.numel() * view.element_size(),
                "alias_group": storage_group, "object_alias_group": object_group,
                "parameter_identity": id(parameter),
            })
        self._identity = (fingerprint, revision, generation, id(model), self.model_id)
        self._view_refs = [weakref.ref(view) for view in self._views.values()]

    def _validate(self, cache, model, *, active=None):
        if self.released or not self.valid:
            _refuse("image was released or poisoned")
        identity = (self.fingerprint, self.revision, self.generation, id(model),
                    getattr(getattr(model, "config", None), "_name_or_path", None))
        if (cache is not self._cache() or model is not self._model()
                or identity != self._identity
                or self.require_pinned != self._pinned_policy
                or getattr(model.config, "_commit_hash", None) != self.revision
                or getattr(model, "_djinn_ring_turnover_failed", False)):
            _refuse("cache/model/fingerprint/revision/generation authority changed")
        is_active = cache.models.get(self.fingerprint) is model
        is_retired = cache._retired_ring_models.get(self.fingerprint) is model
        if is_active == is_retired or (active is not None and is_active != active):
            _refuse("image model is not in the required exclusive cache state")
        parameters = _parameters(model)
        if set(parameters) != {row["name"] for row in self._rows}:
            _refuse("named parameter inventory changed")
        for row in self._rows:
            parameter = parameters[row["name"]]
            view = self._views.get(row["object_alias_group"])
            if (view is None or isinstance(view, torch.nn.Parameter)
                    or view.device.type != "cpu" or _storage(view) != row["storage_id"]
                    or view.untyped_storage().nbytes() != row["storage_bytes"]
                    or (self.require_pinned and not view.is_pinned())
                    or _geometry(view) != (row["dtype"], tuple(row["shape"]), tuple(row["stride"]))
                    or view.storage_offset() != row["storage_offset"]
                    or id(parameter) != row["parameter_identity"]
                    or _geometry(parameter) != _geometry(view)):
                _refuse("authoritative storage/layout or Parameter identity changed")
            if not is_active and (_storage(parameter) != _storage(view)
                                  or parameter.storage_offset() != view.storage_offset()):
                _refuse("retired parameter does not reference its authoritative image")
        return parameters

    def inventory(self):
        cache, model = self._cache(), self._model()
        if not self.released and self.valid:
            self._validate(cache, model)
        rows = [dict(row, shape=list(row["shape"]), stride=list(row["stride"]))
                for row in self._rows] if not self.released else []
        return {
            "fingerprint": self.fingerprint, "revision": self.revision,
            "generation": self.generation, "model_identity": self._identity[3],
            "model_id": self.model_id, "valid": self.valid,
            "active": bool(cache is not None and cache.models.get(self.fingerprint) is model),
            "retired": bool(cache is not None and cache._retired_ring_models.get(self.fingerprint) is model),
            "released": self.released, "tensors": rows,
            "logical_parameter_bytes": sum(row["logical_bytes"] for row in rows),
            "unique_storage_bytes": sum({row["storage_id"]: row["storage_bytes"] for row in rows}.values()),
            "image_view_count": len(self._views),
        }

    def _digests(self):
        self._validate(self._cache(), self._model())
        result, seen = [], set()
        for row in self._rows:
            if row["storage_id"] in seen:
                continue
            seen.add(row["storage_id"])
            view = self._views[row["object_alias_group"]]
            raw = torch.empty(0, dtype=torch.uint8).set_(
                view.untyped_storage(), 0, (row["storage_bytes"],), (1,))
            result.append({"alias_group": row["alias_group"], "bytes": row["storage_bytes"],
                           "sha256": hashlib.sha256(memoryview(raw.numpy())).hexdigest()})
        return result


def capture_retired_image(cache, fingerprint, *, revision, generation=1, require_pinned=True):
    """Bind existing ordinary-retirement storage to the cache immediately."""
    if (not isinstance(revision, str) or re.fullmatch("[0-9a-f]{40}", revision) is None
            or type(generation) is not int or generation <= 0
            or type(require_pinned) is not bool):
        _refuse("immutable revision, positive image generation and explicit pin policy required")
    with cache.lock:
        if getattr(cache, "_ring_retirement_source_provider", None) is not None:
            _refuse("cannot prepare another image after provider installation")
        model = cache._retired_ring_models.get(fingerprint)
        if (model is None or fingerprint in cache.models
                or not getattr(model, "_djinn_ring_retired", False)
                or getattr(model, "_djinn_ring_streaming", None) is not None
                or model.config._commit_hash != revision):
            _refuse("successful ordinary retirement of the resolved model is required")
        ring = cache._retired_ring_metadata[fingerprint]["ring"]
        if ring.device.type != "cpu" and not require_pinned:
            _refuse("unpinned test images are confined to a CPU ring")
        if fingerprint in ring.registrations:
            _refuse("setup registration was not reclaimed")
        prepared = getattr(cache, "_ring_retirement_prepared_images", None)
        if prepared is None:
            prepared = cache._ring_retirement_prepared_images = {}
        if fingerprint in prepared:
            _refuse("image generation cannot be replaced")
        image = RetiredImage(cache, fingerprint, model, revision=revision,
                             generation=generation, require_pinned=require_pinned)
        prepared[fingerprint] = image
        return image


class ResidentSelection:
    """A complete read-only preflight followed by one existing retirement loop."""

    def __init__(self, provider, image):
        self.provider, self.image = provider, image
        self.copy_back = provider.mode == "copy_back"
        self.write_started = False
        self.mutation_started = False
        self.sources = {}
        self.source_rows = []
        self.candidate_bytes = 0
        self.copied_bytes = 0
        self.copy_calls = 0
        self.source_preparation_ns = None

    def preflight(self, manager, tensors):
        begin = time.monotonic_ns()
        provider, image = self.provider, self.image
        cache = provider._cache()
        provider._validate_owner(cache)
        parameters = image._validate(cache, manager.model, active=True)
        registration = manager.ring_buffer.registrations[manager.model_id]
        if (manager.model_id != image.fingerprint or registration.blocks
                or registration.streamed_bytes or registration.streaming_slots
                or set(registration.layer_allocations) != set(parameters)):
            _refuse("only fully resident parameter-only registration is selected")
        ring = manager.ring_buffer.buffer
        if ring.is_cuda and (not image.require_pinned
                             or not all(view.is_pinned() for view in image._views.values())):
            _refuse("CUDA retirement requires genuinely pinned qualified images")
        by_name = {row["name"]: row for row in image._rows}
        object_last_allocation = {}
        for name, allocation in registration.layer_allocations.items():
            parameter = parameters[name]
            if (not allocation.is_resident or allocation.dtype != parameter.dtype
                    or tuple(allocation.shape) != tuple(parameter.shape)
                    or allocation.size_bytes != parameter.numel() * parameter.element_size()
                    or allocation.offset < 0 or allocation.end_offset() > ring.numel()):
                _refuse("resident allocation range/layout changed")
            view = ring[allocation.offset:allocation.end_offset()].view(allocation.dtype).view(allocation.shape)
            object_last_allocation[id(parameter)] = view
            source = image._views[by_name[name]["object_alias_group"]]
            if _storage(source) == _storage(ring) or tensors.get(name) is not parameter:
                _refuse("image aliases ring or tensor inventory is foreign")
            self.sources[name] = source
        # Fully resident binding iterates allocation order. A tied Parameter's
        # live view is the last identical allocation, not each duplicated range.
        for parameter in parameters.values():
            expected = object_last_allocation[id(parameter)]
            if (_storage(parameter) != _storage(expected)
                    or parameter.device != expected.device
                    or parameter.storage_offset() != expected.storage_offset()
                    or _geometry(parameter) != _geometry(expected)):
                _refuse("live parameter is not its exact installed ring view")
        seen_objects, seen_canonical = set(), set()
        for name, parameter in parameters.items():
            canonical = registration.tied_weights.get(name, name)
            if id(parameter) in seen_objects or canonical in seen_canonical:
                continue
            seen_objects.add(id(parameter))
            seen_canonical.add(name)
            allocation = registration.layer_allocations[name]
            self.candidate_bytes += allocation.size_bytes
            self.source_rows.append({"name": name, "bytes": allocation.size_bytes,
                "source_storage_id": _storage(self.sources[name]),
                "selected": True, "copied": self.copy_back})
        self.source_preparation_ns = time.monotonic_ns() - begin

    def begin_write(self):
        # Set BEFORE invoking copy_: a failure may already have changed part of
        # the authoritative destination. Never clear/free those buffers on error.
        self.write_started = True

    def begin_detach(self):
        # Installing even the first guard changes model execution, including in
        # reuse_image where no retained-weight copy has happened. Failure before
        # the complete guard list/old retired marker must still be fail-stop.
        self.mutation_started = True

    def copied(self, payload_bytes):
        self.copied_bytes += payload_bytes
        self.copy_calls += 1

    def poison(self, reason):
        self.provider.poison(self.image.fingerprint, reason)

    def receipt(self):
        result = {
            "schema": "r9ak-retirement-selection/1", "mode": self.provider.mode,
            "provider_identity": self.provider.identity,
            "fingerprint": self.image.fingerprint, "revision": self.image.revision,
            "generation": self.image.generation,
            "candidate_resident_weight_bytes": self.candidate_bytes,
            "copied_resident_weight_bytes": self.copied_bytes,
            "resident_copy_calls": self.copy_calls,
            "source_preparation_ns": self.source_preparation_ns,
            "sources": list(self.source_rows),
        }
        self.provider.events.append(dict(result))
        self.provider._transition_epoch += 1
        return result


class RetirementProvider:
    def __init__(self, cache, images, mode):
        self._cache = weakref.ref(cache)
        self._mode = mode
        self._selected_mode = mode
        self._identity = "r9ak-" + uuid.uuid4().hex
        self._images = images
        self._bindings = {fp: image._identity for fp, image in images.items()}
        self.released = False
        self.poisoned = False
        self.events = []
        self._transition_epoch = 0
        self._last_integrity_epoch = None

    @property
    def mode(self):
        return self._mode

    @property
    def identity(self):
        return self._identity

    def _validate_owner(self, cache):
        if (cache is not self._cache() or self.released or self.poisoned
                or getattr(cache, "_ring_retirement_source_provider", None) is not self
                or getattr(cache, "_ring_retirement_prepared_images", None) is not self._images
                or set(self._images) != set(self._bindings) or self.mode not in MODES
                or self.mode != self._selected_mode):
            _refuse("provider owner, image roster or lifetime changed")
        for fingerprint, image in self._images.items():
            if image._identity != self._bindings[fingerprint] or image.fingerprint != fingerprint:
                _refuse("bound image identity changed")

    def prepare_retirement(self, *, cache, fingerprint, model):
        self._validate_owner(cache)
        if any(image._initial_digests is None for image in self._images.values()):
            _refuse("complete setup integrity is required before measured retirement")
        image = self._images.get(fingerprint)
        if image is None:
            _refuse("selected model has no authoritative image")
        image._validate(cache, model, active=True)
        return ResidentSelection(self, image)

    def validate_reactivation(self, *, cache, fingerprint, model):
        self._validate_owner(cache)
        if any(image._initial_digests is None for image in self._images.values()):
            _refuse("complete setup integrity is required before reactivation")
        image = self._images.get(fingerprint)
        if image is None:
            _refuse("reactivation has no authoritative image")
        image._validate(cache, model, active=False)

    def record_reactivation(self, *, cache, fingerprint, model):
        """Called after placement/fence and permit validation, before publication."""
        self._validate_owner(cache)
        image = self._images[fingerprint]
        if image._model() is not model or not image.valid:
            _refuse("reactivation changed model/image authority")
        self._transition_epoch += 1
        self.events.append({"event": "reactivated", "fingerprint": fingerprint,
                            "generation": image.generation,
                            "provider_identity": self.identity, "mode": self.mode})

    def poison(self, fingerprint, reason):
        self.poisoned = True
        image = self._images.get(fingerprint)
        if image is not None:
            image.valid = False
            image.poison_reason = str(reason)
        # The scoped provider is fail-stop, not a degraded service mode. Mark
        # every model it owns so other public requests cannot continue after an
        # image failure while the selected experiment is being unwound.
        for owned in self._images.values():
            owned.valid = False
            model = owned._model()
            if model is not None:
                model._djinn_ring_turnover_failed = True
                manager = getattr(model, "_djinn_ring_streaming", None)
                if manager is not None:
                    manager._poison_retained_retirement()
        self.events.append({"event": "poisoned", "fingerprint": fingerprint,
                            "reason": str(reason), "provider_identity": self.identity})

    def inventory(self):
        if not self.released and not self.poisoned:
            self._validate_owner(self._cache())
        # A poisoned census still exposes retained owners for failure capture;
        # its explicit invalid flag prevents acceptance as a valid lifetime.
        images = [image.inventory() for image in self._images.values()]
        storages = {row["storage_id"]: row["storage_bytes"]
                    for image in images for row in image["tensors"]}
        return {"schema": SCHEMA, "mode": self.mode, "provider_identity": self.identity,
                "released": self.released, "poisoned": self.poisoned, "images": images,
                "logical_parameter_bytes": sum(image["logical_parameter_bytes"] for image in images),
                "unique_storage_bytes": sum(storages.values()),
                "image_view_count": sum(image["image_view_count"] for image in images),
                "observation_validated": not self.poisoned}

    snapshot = inventory

    def assert_integrity(self):
        self._validate_owner(self._cache())
        records, initial = [], None
        for fingerprint, image in self._images.items():
            digests = image._digests()
            first = image._initial_digests is None
            if initial is not None and first != initial:
                _refuse("inconsistent setup integrity state")
            initial = first
            if first:
                image._initial_digests = digests
            elif digests != image._initial_digests:
                self.poison(fingerprint, "authoritative immutable parameter bytes changed")
                _refuse("authoritative immutable parameter bytes changed")
            image._verifications += 1
            records.append({"fingerprint": fingerprint, "revision": image.revision,
                            "generation": image.generation, "verified": True, "digests": digests})
        self._last_integrity_epoch = self._transition_epoch
        return {"verified": True, "phase": "initial" if initial else "verification",
                "provider_identity": self.identity, "images": records}

    def release(self):
        cache = self._cache()
        self._validate_owner(cache)
        for fingerprint, image in self._images.items():
            image._validate(cache, image._model(), active=False)
            if (image._verifications < 2
                    or self._last_integrity_epoch != self._transition_epoch
                    or fingerprint in cache._retired_ring_metadata[fingerprint]["ring"].registrations):
                _refuse("terminal integrity and reclaimed registrations required before release")
        refs = [ref for image in self._images.values() for ref in image._view_refs]
        before = sum(len(image._views) for image in self._images.values())
        for image in self._images.values():
            image._views.clear()
            image.released = True
        self.released = True
        return {"released": True, "provider_identity": self.identity,
                "owned_views_before": before,
                "weakref_views_alive_after": sum(ref() is not None for ref in refs),
                "remaining_image_storage_bytes": 0}


def install_provider(cache, images, *, mode):
    """Install once after equal setup; mode is not selectable over the wire."""
    if mode not in MODES:
        _refuse("mode must be exactly copy_back or reuse_image")
    supplied = list(images.values()) if isinstance(images, dict) else list(images)
    with cache.lock:
        owned = getattr(cache, "_ring_retirement_prepared_images", {})
        if (getattr(cache, "_ring_retirement_source_provider", None) is not None
                or not owned or len(supplied) != len(owned)
                or {image.fingerprint: image for image in supplied} != owned
                or set(cache._retired_ring_models) != set(owned) or cache.models):
            _refuse("one complete cache-owned exclusively retired roster is required")
        for image in owned.values():
            image._validate(cache, image._model(), active=False)
            if cache._retired_ring_metadata[image.fingerprint]["ring"].registrations:
                _refuse("setup must end with an empty ring")
        provider = RetirementProvider(cache, owned, mode)
        cache._ring_retirement_source_provider = provider
        return provider
