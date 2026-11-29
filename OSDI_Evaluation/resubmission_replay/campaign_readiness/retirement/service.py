"""Bounded retirement adapters around the qualified actual G50 service loops.

Only this new process-local experiment selects the retained-image provider.
No decode, placement, retirement or baseline algorithm is duplicated here.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.campaign_readiness.switching import service as previous
from . import protocol as p

REPO = Path(__file__).resolve().parents[4]
MODULE = "OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement.service"
GPU_ROLES = previous.GPU_ROLES
_switching_sources = previous.source_files
_write = previous._write


def source_files(root=REPO):
    root = Path(root).resolve()
    files = set(_switching_sources(root))
    lane = root / "OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement"
    files.update(lane / name for name in ("__init__.py", "protocol.py", "service.py", "images.py",
        "test_protocol.py", "test_service.py", "test_images.py", "SERVICE_HANDOFF.md", "IMAGES_HANDOFF.md")
        if (lane / name).is_file())
    order = lane.parent / "RETIREMENT_WORK_ORDER_R9AK_20260910.md"
    if order.is_file():
        files.add(order)
    return sorted(files)


def owner_union(snapshot, inventory):
    """Actual CPU storage union: image owners and live model/buffer aliases.

    Storage identities are meaningful within this worker only. Cross-arm readers
    compare payload/layout/aliases, never equality of raw process pointers.
    """
    storages = {}

    def add(storage, size, pinned, owner, kind):
        if type(storage) is not int or storage <= 0 or type(size) is not int or size <= 0:
            raise ValueError("invalid observed CPU storage identity/size")
        if type(pinned) is not bool:
            raise ValueError("CPU pinning must be an actual boolean observation")
        row = storages.setdefault(storage, dict(storage_id=storage, storage_bytes=size,
            pinned=pinned, owners=[], kinds=[]))
        if row["storage_bytes"] != size or row["pinned"] != pinned:
            raise ValueError("aliased CPU storage observations disagree")
        row["owners"].append(owner)
        if kind not in row["kinds"]:
            row["kinds"].append(kind)

    for image in inventory["images"]:
        for tensor in image["tensors"]:
            if tensor["device"] != "cpu" or not tensor["pinned"]:
                raise ValueError("authoritative image must retain actually pinned CPU storage")
            add(tensor["storage_id"], tensor["storage_bytes"], tensor["pinned"],
                f"image:{image['fingerprint']}:{tensor['name']}", "authoritative_image")
    for fp, model in snapshot["models"].items():
        for kind in ("parameters", "buffers"):
            for tensor in model[kind]:
                if tensor["device"] == "cpu":
                    add(tensor["storage"], tensor["storage_bytes"], tensor["pinned"],
                        f"model:{fp}:{kind}:{tensor['name']}", kind)
    for registration in snapshot["registrations"].values():
        if (registration["streamed_bytes"] or registration["streaming_slot_count"]
                or registration["host_weights"] or registration["block_host_buffers"]):
            raise ValueError("streamed backing is unsupported in the selected fully resident profile")
    rows = sorted(storages.values(), key=lambda row: row["storage_id"])
    return dict(schema="r9ak-image-model-host-storage-union/1", storages=rows,
        unique_storage_bytes=sum(row["storage_bytes"] for row in rows),
        known_pinned_storage_bytes=sum(row["storage_bytes"] for row in rows if row["pinned"]),
        image_unique_storage_bytes=sum(row["storage_bytes"] for row in rows if "authoritative_image" in row["kinds"]),
        all_process_cuda_pinned_bytes=None,
        scope="physical CPU storage union; allocator-retained freed blocks and unobserved storage are unknown")


class RetirementProbe:
    """Lifecycle observer and setup selector; runtime remains the state authority."""

    def __init__(self, spec, image_api):
        self.spec, self.api = spec, image_api
        self.mode = spec["retirement_mode"]
        if self.mode not in {"copy_back", "reuse_image"}:
            raise ValueError("exact retirement mode required")
        self.cache, self.provider = None, None
        self.images, self.events = {}, []
        self.forward_count, self.observations = 0, 0
        self.initial_integrity, self.final_integrity, self.release = None, None, None
        self.final_before_release, self.final_after_release = None, None

    def _model(self, cache, fingerprint):
        if self.cache is not None and self.cache is not cache:
            raise RuntimeError("retirement images changed cache owner")
        model = cache.models.get(fingerprint)
        if model is None:
            model = cache._retired_ring_models.get(fingerprint)
        if model is None:
            raise RuntimeError("selected retirement model missing")
        matches = [(key, identity) for key, identity in self.spec["models"].items()
            if identity["model_id"] == model.config._name_or_path
            and identity["revision"] == model.config._commit_hash]
        if len(matches) != 1:
            raise RuntimeError("model/checkpoint is outside the selected immutable roster")
        return model, matches[0]

    def lifecycle(self, method, action, cache, fingerprint, *args, **kwargs):
        model, (key, identity) = self._model(cache, fingerprint)
        phase = "setup" if self.provider is None else (
            "terminal" if self.forward_count == len(self.spec["trace"]) else "trace")
        if phase == "setup" and (action != "retire" or fingerprint in self.images):
            raise RuntimeError("setup must retire each selected model once through the original path")
        row = dict(action=action, phase=phase, model=key, fingerprint=fingerprint,
            revision=identity["revision"], model_identity=id(model), mode=self.mode,
            provider_identity=None if self.provider is None else self.provider.identity,
            generation_completed=self.forward_count, start_ns=time.monotonic_ns(), success=False)
        self.events.append(row)
        try:
            result = method(cache, fingerprint, *args, **kwargs)
            row["operation_end_ns"] = time.monotonic_ns()
            row["receipt"] = result
            if phase == "setup":
                self.cache = cache
                row["image_capture_start_ns"] = time.monotonic_ns()
                # These two API entrypoints acquire the cache's NON-reentrant
                # lock themselves. Only direct inventory/integrity calls below
                # are enclosed by this adapter's explicit cache lock.
                image = self.api.capture_retired_image(cache, fingerprint,
                    revision=identity["revision"], generation=1, require_pinned=True)
                self.images[fingerprint] = image
                row["image_capture_end_ns"] = time.monotonic_ns()
                with cache.lock:
                    row["image"] = image.inventory()
                if len(self.images) == len(self.spec["models"]):
                    row["provider_install_start_ns"] = time.monotonic_ns()
                    self.provider = self.api.install_provider(cache, list(self.images.values()), mode=self.mode)
                    # The provider/cache now own the same images. Keep only
                    # lightweight image objects here; release clears views.
                    with cache.lock:
                        self.initial_integrity = self.provider.assert_integrity()
                        if self.initial_integrity.get("verified") is not True:
                            raise RuntimeError("initial authoritative image verification failed")
                    row["provider_install_end_ns"] = time.monotonic_ns()
                    row["installed_provider_identity"] = self.provider.identity
            row["success"] = True
            return result
        except BaseException as exc:
            row["error"] = repr(exc)
            raise
        finally:
            row["end_ns"] = time.monotonic_ns()

    async def executed(self, method, executor, model, inputs, *args, **kwargs):
        if self.provider is None or self.release is not None:
            raise RuntimeError("generation requires the live installed retirement-image provider")
        ordinal = self.forward_count
        if ordinal >= len(self.spec["trace"]):
            raise RuntimeError("undeclared generation beyond the fixed trace")
        key = self.spec["trace"][ordinal]
        identity = self.spec["models"][key]
        if (model.config._name_or_path != identity["model_id"]
                or model.config._commit_hash != identity["revision"]
                or kwargs.get("session_id") != f"r9ab-{ordinal:03d}-{key}"):
            raise RuntimeError("generation model, revision or owner differs from the exact trace")
        result = await method(executor, model, inputs, *args, **kwargs)
        self.forward_count += 1
        return result

    def _inventory(self):
        if self.provider is not None:
            return self.provider.inventory()
        images = [image.inventory() for image in self.images.values()]
        # Empty/pre-install observations disclose exact partial setup ownership.
        unique = {tensor["storage_id"]: tensor["storage_bytes"]
            for image in images for tensor in image["tensors"]}
        return dict(schema="r9ak-retirement-images/1", mode=self.mode,
            provider_identity=None, released=False, poisoned=False, images=images,
            logical_parameter_bytes=sum(image["logical_parameter_bytes"] for image in images),
            unique_storage_bytes=sum(unique.values()), image_view_count=sum(len(image["tensors"]) for image in images))

    def observe(self, snapshot):
        self.observations += 1
        begin = time.monotonic_ns()
        if snapshot["forward_count"] != self.forward_count:
            raise RuntimeError("independent public and provider generation counts disagree")
        final = self.provider is not None and self.forward_count == len(self.spec["trace"]) and not snapshot["registrations"]
        # The base observer has completed its GPU guard. In this serialized
        # profile the client is still waiting for this response; the cache lock
        # additionally covers every image validation and final owner release.
        with self.cache.lock if self.cache is not None else nullcontext():
            if final and self.release is None:
                if snapshot["cached_fingerprints"]:
                    raise RuntimeError("terminal image release precedes model/ring detachment")
                self.final_before_release = self.provider.inventory()
                self.final_integrity = self.provider.assert_integrity()
                if self.final_integrity.get("verified") is not True:
                    raise RuntimeError("terminal authoritative image verification failed")
                self.release = self.provider.release()
                self.final_after_release = self.provider.inventory()
            inventory = self._inventory()
        # The final release intentionally removes only the experiment-owned
        # detached views. Retired models may still own aliases until shutdown.
        census_inventory = self.final_before_release if final else inventory
        union = owner_union(snapshot, census_inventory)
        union["image_owner_lifetime"] = "before_final_release" if final else "live_observation"
        return {**snapshot, "retirement_images": dict(schema="r9ak-worker-image-observation/1",
            mode=self.mode, observation=self.observations, forward_count=self.forward_count,
            provider_installed=self.provider is not None, inventory=inventory,
            ownership_before_final_release=self.final_before_release if final else None,
            owner_union=union, final_integrity=self.final_integrity if final else None,
            release=self.release if final else None, start_ns=begin, end_ns=time.monotonic_ns(),
            scope="CPU metadata/terminal integrity after the existing quiescent observer; outside request timers")}

    def artifact(self, *, restored, failure):
        return dict(schema="r9ak-worker-retirement-images/1", mode=self.mode,
            provider_identity=None if self.provider is None else self.provider.identity,
            completed=bool(self.forward_count == len(self.spec["trace"]) and self.release
                and self.release.get("released") is True and self.final_integrity
                and self.final_integrity.get("verified") is True and restored and failure is None),
            generation_completed=self.forward_count, observations=self.observations,
            events=self.events, provider_events=[] if self.provider is None else self.provider.events,
            initial_integrity=self.initial_integrity, final_integrity=self.final_integrity,
            final_before_release=self.final_before_release, final_after_release=self.final_after_release,
            release=self.release, adapters_restored=restored, failure=failure,
            worker_end_ns=time.monotonic_ns())


class ObservingConnection:
    def __init__(self, raw, probe):
        self.raw, self.probe = raw, probe
    def send(self, value):
        if value.get("ok") is True and isinstance(value.get("result"), dict) and "copy_events" in value["result"]:
            value = {**value, "result": self.probe.observe(value["result"])}
        return self.raw.send(value)
    def recv(self):
        return self.raw.recv()
    def __enter__(self):
        self.raw.__enter__()
        return self
    def __exit__(self, *args):
        return self.raw.__exit__(*args)


class ObservingListener:
    def __init__(self, raw, probe):
        self.raw, self.probe = raw, probe
    def __enter__(self):
        self.raw.__enter__()
        return self
    def __exit__(self, *args):
        return self.raw.__exit__(*args)
    def accept(self):
        return ObservingConnection(self.raw.accept(), self.probe)


@contextmanager
def worker_images(spec, out):
    from . import images
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.model_cache_v23 import ModelCacheV23
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    probe, originals, failure = RetirementProbe(spec, images), [], None
    try:
        with ExitStack() as stack:
            for name, action in (("retire_ring_model", "retire"), ("reactivate_ring_model", "reactivate")):
                method = getattr(ModelCacheV23, name)
                def lifecycle(cache, fingerprint, *args, _method=method, _action=action, **kwargs):
                    return probe.lifecycle(_method, _action, cache, fingerprint, *args, **kwargs)
                originals.append((ModelCacheV23, name, method))
                stack.enter_context(patch.object(ModelCacheV23, name, lifecycle))
            execute, listener = HybridExecutor.execute_with_lazy_outputs, public.Listener
            async def executed(executor, model, inputs, *args, **kwargs):
                return await probe.executed(execute, executor, model, inputs, *args, **kwargs)
            originals += [(HybridExecutor, "execute_with_lazy_outputs", execute), (public, "Listener", listener)]
            stack.enter_context(patch.object(HybridExecutor, "execute_with_lazy_outputs", executed))
            stack.enter_context(patch.object(public, "Listener", lambda *a, **k: ObservingListener(listener(*a, **k), probe)))
            yield probe
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        restored = all(getattr(obj, name) is original for obj, name, original in originals)
        _write(Path(out) / "retirement_images.json", probe.artifact(restored=restored, failure=failure))


@contextmanager
def raw_responses(out):
    """Save original complete body bytes only at existing post-close capture."""
    from djinn.core import enhanced_model_manager as managers
    from djinn.wire.transport.protocol import MessageType
    from OSDI_Evaluation.resubmission_replay.switching_compare import public
    pending, rows, saved, failure = [], [], [], None
    original_manager, original_encode = managers.get_model_manager, public._encode_complete

    def manager(*args, **kwargs):
        value = original_manager(*args, **kwargs)
        coordinator = value.coordinator
        if coordinator is not None and not any(item[0] is coordinator for item in saved):
            original_send = coordinator._send_tcp_request
            async def sent(address, kind, payload, *args, **kwargs):
                response = await original_send(address, kind, payload, *args, **kwargs)
                if kind == MessageType.EXECUTE_MODEL:
                    if pending:
                        raise RuntimeError("previous complete response was not captured before the next execution")
                    pending.append(response)
                return response
            saved.append((coordinator, original_send))
            coordinator._send_tcp_request = sent
        return value

    def encode(value, directory, stem, tensors=None):
        encoded = original_encode(value, directory, stem, tensors)
        if tensors is None:
            if len(pending) != 1 or not isinstance(value, dict) or "message_type" not in value:
                raise RuntimeError("post-close capture lacks exactly one original full wire body")
            kind, payload = pending.pop()
            if int(kind) != value["message_type"] or not isinstance(payload, bytes):
                raise RuntimeError("original wire body/type differs from the decoded response")
            start = time.monotonic_ns()
            path = Path(directory) / (stem + ".wire")
            with path.open("xb") as stream:
                stream.write(payload)
            row = dict(file=path.name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                message_type=int(kind), start_ns=start, end_ns=time.monotonic_ns())
            rows.append(row)
            encoded["raw_wire_receipt"] = row
        return encoded

    try:
        with patch.object(managers, "get_model_manager", manager), patch.object(public, "_encode_complete", encode):
            yield
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        for coordinator, method in saved:
            coordinator._send_tcp_request = method
        restored = (managers.get_model_manager is original_manager and public._encode_complete is original_encode
            and all(coordinator._send_tcp_request is method for coordinator, method in saved))
        _write(Path(out) / "raw_response_capture.json", dict(schema="r9ak-complete-wire-capture/1",
            responses=rows, pending_responses=len(pending), adapters_restored=restored, failure=failure,
            scope="original complete EXECUTE_MODEL body saved after service close, independent of owning decode"))


async def child(role, out):
    out = Path(out)
    spec = p.load_scope(out / "protocol.json", verify_payloads=False)
    previous.inherited.assert_guard(spec)
    with patch.object(previous, "p", p), (worker_images(spec, out) if role == "worker" else raw_responses(out)):
        return await previous.child(role, out)


def run(role, out, scope_path):
    if role not in GPU_ROLES:
        raise ValueError("unknown retirement acquisition role")
    # Reference and capable native baseline never enter worker_images(). The
    # extension stays inactive there; their executable algorithms are unchanged.
    with patch.object(previous, "p", p), patch.object(previous, "MODULE", MODULE), \
         patch.object(previous, "source_files", source_files):
        return previous.run(role, out, scope_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=GPU_ROLES + ("worker", "client", "dry-run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--i-have-gpu-approval", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "dry-run":
        if args.scope is None:
            raise ValueError("dry-run requires --scope")
        spec = p.load_scope(args.scope, verify_payloads=False)
        print(json.dumps(dict(gpu_executed=False, scope_sha256=p.fingerprint(spec),
            mode=spec["retirement_mode"], requests=len(spec["trace"]),
            predictions=p.predictions(spec), requires_main_guard=True)))
        return 0
    if args.role in {"worker", "client"}:
        return asyncio.run(child(args.role, args.out))
    if args.scope is None or not args.i_have_gpu_approval:
        raise RuntimeError("explicit scope, main GPU approval and guard required")
    return run(args.role, args.out, args.scope)


if __name__ == "__main__":
    raise SystemExit(main())
