"""Independent serialized tensor owner using only ordinary PyTorch facilities.

Descriptors resolve against one current full backing. This module imports no
Djinn implementation and owns all value, alias, movement and commit semantics.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
import threading
import time
import uuid

import torch

from .contract import BackendFailure


@dataclass
class Owner:
    authority: str
    active: bool = True


@dataclass
class Handle:
    owner: str
    authority: str
    backing: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int


@dataclass
class Backing:
    tensor: torch.Tensor
    immutable: bool
    parked: bool = False
    version: int = 0

    @property
    def nbytes(self):
        return self.tensor.numel() * self.tensor.element_size()


@dataclass
class IssuedRequest:
    core: "ActorCore"
    owner: str
    references: list = field(default_factory=list)
    complete: bool = False
    issued: bool = False
    staging_bytes: int = 0
    movement_bytes: int = 0
    fault_id: str | None = None
    start_sequence: int = 0

    def retain(self, *values):
        self.references.extend(values)

    def forget(self, value):
        self.references = [item for item in self.references if item is not value]

    def issue(self):
        if not self.issued:
            self.issued = True
            self.core.emit("work_issued", owner=self.owner)

    def join(self):
        if self.complete:
            return
        try:
            if self.issued:
                self.core._join_device()
        except BaseException as error:
            self.core.quarantined = True
            self.core.emit("completion_unknown", owner=self.owner,
                           code=type(error).__name__)
            self.core._refresh_inventory()
            raise BackendFailure("unknown", "CompletionUnknown", str(error)) from None
        self.complete = True
        self.core.emit("completion_known", owner=self.owner)


class ActorCore:
    """One worker generation; callers serialize all payload operations here."""

    def __init__(self, device="cpu", *, hook=None, worker_bytes=64 * 1024**2,
                 session_bytes=16 * 1024**2, host_bytes=128 * 1024**2,
                 max_handles=256):
        self.device = torch.device(device)
        self.lock = threading.RLock()
        self.owners: dict[str, Owner] = {}
        self.handles: dict[str, Handle] = {}
        self.backings: dict[str, Backing] = {}
        self.capabilities: dict[str, tuple] = {}
        self.active_request: IssuedRequest | None = None
        self.quarantined = False
        self.worker_bytes, self.session_bytes = worker_bytes, session_bytes
        self.host_bytes, self.max_handles = host_bytes, max_handles
        self.hook = hook or (lambda point, **metadata: None)
        self._event_lock = threading.Lock()
        self._events = deque(maxlen=8192)
        self._event_sequence = 0
        self._events_dropped = 0
        self._last_fault = None
        self._inventory_lock = threading.Lock()
        self._inventory = {}
        self.counts = dict(staging_copy_bytes=0, snapshot_copy_bytes=0,
                           private_clone_bytes=0, publication_copy_bytes=0,
                           cpu_placement_copy_bytes=0, h2d_copy_bytes=0,
                           d2h_copy_bytes=0, peak_staging_bytes=0,
                           peak_movement_extra_bytes=0)
        self._refresh_inventory()

    def emit(self, name, **metadata):
        if any(not isinstance(value, (str, int, float, bool, type(None)))
               for value in metadata.values()):
            raise TypeError("event metadata must contain scalars only")
        with self._event_lock:
            self._event_sequence += 1
            if len(self._events) == self._events.maxlen:
                self._events_dropped += 1
            event = dict(name=name, t_ns=time.monotonic_ns(), pid=os.getpid(),
                         sequence=self._event_sequence, **metadata)
            self._events.append(event)

    def events(self, after=0):
        with self._event_lock:
            return [dict(item) for item in self._events if item["sequence"] > after]

    def fault_evidence(self):
        with self._event_lock:
            return json.loads(json.dumps(self._last_fault)) if self._last_fault else None

    def _refresh_inventory(self):
        live_owners = {handle.owner for handle in self.handles.values()}
        rows = [dict(backing_id=key, bytes=value.nbytes, parked=value.parked,
                     immutable=value.immutable, version=value.version,
                     owners=sorted({h.owner for h in self.handles.values()
                                    if h.backing == key}))
                for key, value in self.backings.items()]
        active = self.active_request
        snap = dict(owners=len(live_owners), sessions=len(self.owners),
                    handles=len(self.handles), unique_backings=len(rows),
                    unique_backing_count=len(rows),
                    unique_backing_bytes=sum(row["bytes"] for row in rows),
                    resident_bytes=sum(row["bytes"] for row in rows if not row["parked"]),
                    parked_bytes=sum(row["bytes"] for row in rows if row["parked"]),
                    pending_response_bytes=0, staging_bytes=active.staging_bytes if active else 0,
                    movement_extra_bytes=active.movement_bytes if active else 0,
                    active_requests=int(active is not None), quarantined=self.quarantined,
                    persistent_tensor_cache_bytes=0, authority_tombstones=0,
                    response_payload_bytes=0, backings=rows,
                    placement_kind="cpu_metadata_simulation" if self.device.type == "cpu" else "device_transfer",
                    device=str(self.device), pid=os.getpid(), **self.counts)
        with self._inventory_lock:
            self._inventory = snap

    def inventory(self):
        # The cached scalar snapshot is usable while a payload call is paused.
        # It contains no Tensor and never restores a parked dependency.
        with self._inventory_lock:
            result = json.loads(json.dumps(self._inventory))
        with self._event_lock:
            result["events_dropped"] = self._events_dropped
        return result

    def _check(self, owner, authority):
        state = self.owners.get(owner)
        if state is None or state.authority != authority:
            raise BackendFailure("known_uncommitted", "OwnerRevoked", owner)
        if self.quarantined:
            raise BackendFailure("unknown", "WorkerQuarantined")
        return state

    def _handle(self, owner, authority, handle):
        self._check(owner, authority)
        value = self.handles.get(handle)
        if value is None:
            raise BackendFailure("known_uncommitted", "HandleNotFound", handle)
        if value.owner != owner or value.authority != authority:
            raise BackendFailure("known_uncommitted", "ForeignHandle", handle)
        return value

    def _join_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def _request(self, owner):
        if self.active_request is not None:
            raise RuntimeError("payload calls must remain serialized")
        request = IssuedRequest(self, owner)
        with self._event_lock:
            request.start_sequence = self._event_sequence
        self.active_request = request
        self._refresh_inventory()
        try:
            with torch.no_grad():
                yield request
        finally:
            # Even an exception from staging, transfer, execution or output
            # preparation joins issued work before any context references drop.
            request.join()
            if request.complete:
                request.references.clear()
                self.active_request = None
                self.emit("custody_released", owner=owner)
                self._refresh_inventory()
                if request.fault_id:
                    record = dict(fault_id=request.fault_id, events=self.events(request.start_sequence))
                    with self._event_lock:
                        self._last_fault = record

    def _admit(self, extra=0, *, owner=None):
        total = sum(value.nbytes for value in self.backings.values())
        active = self.active_request
        scratch = (active.staging_bytes + active.movement_bytes) if active else 0
        if total + scratch + extra > self.worker_bytes:
            raise BackendFailure("known_uncommitted", "WorkerCapacity")
        if owner is not None:
            ids = {value.backing for value in self.handles.values() if value.owner == owner}
            if sum(self.backings[key].nbytes for key in ids) + extra > self.session_bytes:
                raise BackendFailure("known_uncommitted", "OwnerCapacity")

    def _new_handle(self, owner, authority, backing, tensor):
        if len(self.handles) >= self.max_handles:
            raise BackendFailure("known_uncommitted", "HandleCapacity")
        handle = "h-" + uuid.uuid4().hex
        self.handles[handle] = Handle(owner, authority, backing, tuple(tensor.shape),
                                      tuple(tensor.stride()), tensor.storage_offset())
        return handle

    def _native(self, handle, tensor=None):
        base = self.backings[handle.backing].tensor if tensor is None else tensor
        return torch.as_strided(base, handle.shape, handle.stride, handle.offset)

    def _restore(self, backing_id, request):
        backing = self.backings[backing_id]
        if not backing.parked:
            request.retain(backing.tensor)
            return
        self._admit(backing.nbytes)
        source = backing.tensor
        request.retain(source)
        request.issue()
        new = backing.tensor.to(device=self.device, copy=True)
        request.retain(new)
        request.movement_bytes += backing.nbytes
        self.counts["peak_movement_extra_bytes"] = max(
            self.counts["peak_movement_extra_bytes"], request.movement_bytes)
        self._refresh_inventory()
        self._join_device()
        self.emit("restore_completion_known", owner=request.owner, backing_id=backing_id)
        self.counts["cpu_placement_copy_bytes" if self.device.type == "cpu"
                    else "h2d_copy_bytes"] += backing.nbytes
        backing.tensor = new
        backing.parked = False
        request.forget(source)
        source = None
        request.movement_bytes -= backing.nbytes
        self._refresh_inventory()

    def open(self, owner):
        with self.lock:
            if owner in self.owners:
                raise BackendFailure("known_uncommitted", "OwnerAlreadyOpen", owner)
            if self.quarantined:
                raise BackendFailure("unknown", "WorkerQuarantined")
            authority = uuid.uuid4().hex
            self.owners[owner] = Owner(authority)
            self._refresh_inventory()
            return authority

    def publish_shared(self, owner, value, *, authority):
        with self.lock:
            self._check(owner, authority)
            if (type(value) is not torch.Tensor or value.device.type != "cpu"
                    or value.dtype != torch.float32 or not value.is_contiguous()
                    or value.requires_grad or value.ndim != 2):
                raise BackendFailure("unsupported", "InputLayout")
            self._admit(value.numel() * 4, owner=owner)
            if len(self.handles) >= self.max_handles:
                raise BackendFailure("known_uncommitted", "HandleCapacity")
            with self._request(owner) as request:
                request.retain(value)
                request.issue()
                owned = value.detach().to(device=self.device, copy=True)
                request.retain(owned)
                request.join()
                backing_id, capability = "b-" + uuid.uuid4().hex, "c-" + uuid.uuid4().hex
                self.backings[backing_id] = Backing(owned.reshape(-1), True)
                handle = self._new_handle(owner, authority, backing_id, owned)
                self.capabilities[capability] = (backing_id, tuple(owned.shape), tuple(owned.stride()), 0)
                self.owners[owner].active = True
                self.counts["publication_copy_bytes"] += owned.numel() * 4
                self._refresh_inventory()
                return handle, capability

    def attach(self, owner, capability, *, authority):
        with self.lock:
            state = self._check(owner, authority)
            shared = self.capabilities.get(capability)
            backing_id = shared[0] if shared else None
            if backing_id not in self.backings:
                raise BackendFailure("known_uncommitted", "CapabilityRevoked")
            # Publishing is the only creator of shared backings; attachment
            # preserves the published geometry, even if publisher later closes.
            existing = {h.backing for h in self.handles.values() if h.owner == owner}
            owned_bytes = sum(self.backings[key].nbytes for key in existing)
            extra = 0 if backing_id in existing else self.backings[backing_id].nbytes
            if owned_bytes + extra > self.session_bytes:
                raise BackendFailure("known_uncommitted", "OwnerCapacity")
            with self._request(owner) as request:
                self._restore(backing_id, request)
                native = torch.as_strided(self.backings[backing_id].tensor,
                                          shared[1], shared[2], shared[3])
                request.join()
                handle = self._new_handle(owner, authority, backing_id, native)
                state.active = True
                self._refresh_inventory()
                return handle

    def private_clone(self, owner, handle, *, authority):
        with self.lock:
            info = self._handle(owner, authority, handle)
            self._admit(self._native(info).numel() * 4, owner=owner)
            if len(self.handles) >= self.max_handles:
                raise BackendFailure("known_uncommitted", "HandleCapacity")
            with self._request(owner) as request:
                self._restore(info.backing, request)
                request.issue()
                value = torch.ops.aten.clone.default(
                    self._native(info), memory_format=torch.contiguous_format)
                request.retain(value)
                request.join()
                backing_id = "b-" + uuid.uuid4().hex
                self.backings[backing_id] = Backing(value.reshape(-1), False)
                result = self._new_handle(owner, authority, backing_id, value)
                self.counts["private_clone_bytes"] += value.numel() * 4
                self.owners[owner].active = True
                self._refresh_inventory()
                return result

    def view(self, owner, handle, kind, start=None, stop=None, *, authority):
        with self.lock:
            info = self._handle(owner, authority, handle)
            if kind not in ("transpose", "row_slice"):
                raise BackendFailure("unsupported", "ViewKind")
            if kind == "row_slice" and (start, stop) != (1, 3):
                raise BackendFailure("unsupported", "SliceGeometry")
            if len(self.handles) >= self.max_handles:
                raise BackendFailure("known_uncommitted", "HandleCapacity")
            with self._request(owner) as request:
                self._restore(info.backing, request)
                value = self._native(info)
                result = (torch.ops.aten.t.default(value) if kind == "transpose" else
                          torch.ops.aten.slice.Tensor(value, 0, start, stop, 1))
                if int(torch._debug_has_internal_overlap(result)) != 0:
                    raise BackendFailure("unsupported", "ViewLayout")
                request.join()
                out = self._new_handle(owner, authority, info.backing, result)
                self.owners[owner].active = True
                self._refresh_inventory()
                return out

    def mutate(self, owner, writes, *, authority, expected_versions=None, fault=None):
        with self.lock:
            self._check(owner, authority)
            if fault not in (None, "after_write") or not writes:
                raise BackendFailure("unsupported", "MutationRequest")
            selected = []
            for handle, delta in writes:
                info = self._handle(owner, authority, handle)
                backing = self.backings[info.backing]
                if type(delta) is not int or delta not in (1, 2):
                    raise BackendFailure("unsupported", "Delta")
                if backing.immutable:
                    raise BackendFailure("known_uncommitted", "SharedWriteRefused")
                if expected_versions is not None:
                    if expected_versions.get(handle) != backing.version:
                        raise BackendFailure("known_uncommitted", "StaleVersion")
                selected.append((info, delta))
            with self._request(owner) as request:
                staged = {}
                for info, _ in selected:
                    if info.backing in staged:
                        continue
                    self._restore(info.backing, request)
                    backing = self.backings[info.backing]
                    self._admit(backing.nbytes)
                    request.issue()
                    value = torch.ops.aten.clone.default(backing.tensor)
                    request.retain(value)
                    staged[info.backing] = value
                    request.staging_bytes += backing.nbytes
                    self.counts["staging_copy_bytes"] += backing.nbytes
                    self.counts["peak_staging_bytes"] = max(
                        self.counts["peak_staging_bytes"], request.staging_bytes)
                    self._refresh_inventory()
                for index, (info, delta) in enumerate(selected):
                    torch.ops.aten.add_.Tensor(self._native(info, staged[info.backing]), delta)
                    if index == 0:
                        self.emit("tentative_write", owner=owner)
                        self.hook("after_write", owner=owner)
                        if fault == "after_write":
                            request.fault_id = uuid.uuid4().hex
                            self.emit("fault_injected", owner=owner, fault_id=request.fault_id,
                                      code="InjectedAfterWrite")
                            self.emit("known_uncommitted", owner=owner, code="InjectedAfterWrite")
                            raise BackendFailure("known_uncommitted", "InjectedAfterWrite")
                request.join()
                for backing_id, value in staged.items():
                    self.backings[backing_id].tensor = value
                    self.backings[backing_id].version += 1
                self.owners[owner].active = True
                self.emit("commit", owner=owner)
                self._refresh_inventory()

    def observe(self, owner, handle, *, authority):
        with self.lock:
            info = self._handle(owner, authority, handle)
            with self._request(owner) as request:
                self._restore(info.backing, request)
                request.issue()
                result = torch.empty(info.shape, dtype=torch.float32, device="cpu")
                request.retain(result)
                result.copy_(self._native(info), non_blocking=False)
                self.counts["snapshot_copy_bytes"] += result.numel() * 4
                request.join()
                self.owners[owner].active = True
                self._refresh_inventory()
                return result

    def metadata(self, owner, handle, *, authority):
        with self.lock:
            info = self._handle(owner, authority, handle)
            backing = self.backings[info.backing]
            return dict(shape=list(info.shape), stride=list(info.stride), offset=info.offset,
                        version=backing.version, backing_id=info.backing,
                        immutable=backing.immutable, parked=backing.parked)

    def park(self, owner, *, authority):
        with self.lock:
            state = self._check(owner, authority)
            state.active = False
            parked, blocked = [], []
            ids = {h.backing for h in self.handles.values() if h.owner == owner}
            with self._request(owner) as request:
                for backing_id in sorted(ids):
                    backing = self.backings[backing_id]
                    owners = {h.owner for h in self.handles.values() if h.backing == backing_id}
                    if any(self.owners[key].active for key in owners):
                        blocked.append(backing_id)
                        continue
                    if backing.parked:
                        continue
                    if sum(b.nbytes for b in self.backings.values() if b.parked) + backing.nbytes > self.host_bytes:
                        raise BackendFailure("known_uncommitted", "HostCapacity")
                    self._admit(backing.nbytes)
                    source = backing.tensor
                    request.retain(source)
                    request.issue()
                    value = backing.tensor.to(device="cpu", copy=True)
                    request.retain(value)
                    request.movement_bytes += backing.nbytes
                    self.counts["peak_movement_extra_bytes"] = max(
                        self.counts["peak_movement_extra_bytes"], request.movement_bytes)
                    self._refresh_inventory()
                    self._join_device()
                    self.emit("park_completion_known", owner=owner, backing_id=backing_id)
                    self.counts["cpu_placement_copy_bytes" if self.device.type == "cpu"
                                else "d2h_copy_bytes"] += backing.nbytes
                    backing.tensor, backing.parked = value, True
                    request.forget(source)
                    source = None
                    request.movement_bytes -= backing.nbytes
                    parked.append(backing_id)
                    self._refresh_inventory()
                request.join()
            return dict(parked=parked, blocked=blocked, **self.inventory())

    def _retire_unused(self):
        live = {value.backing for value in self.handles.values()}
        self.backings = {key: value for key, value in self.backings.items() if key in live}
        self.capabilities = {key: value for key, value in self.capabilities.items() if value[0] in live}

    def release(self, owner, handle, *, authority):
        with self.lock:
            self._handle(owner, authority, handle)
            del self.handles[handle]
            self._retire_unused()
            self._refresh_inventory()

    def close(self, owner, *, authority):
        with self.lock:
            self._check(owner, authority)
            self.emit("close_accepted", owner=owner)
            self.handles = {key: value for key, value in self.handles.items()
                            if value.owner != owner}
            del self.owners[owner]
            self._retire_unused()
            self._refresh_inventory()
            self.emit("cleanup_terminal", owner=owner)
