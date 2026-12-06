"""Opt-in eager tensor handles with exact V1 custody and shared immutable backing.

Bounded float32/no-grad operator slice. Private writes use staged storage copies;
only joined results publish. This does not implement Tensor Process replay or
arbitrary PyTorch effects. Session close, not Python tensor GC, retires handles.
"""

from contextlib import nullcontext, contextmanager
import asyncio
import hashlib
import hmac
from collections import deque
from itertools import chain
import os
import secrets
import sys
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field

import torch
from torch.utils import _pytree as pytree
from djinn.core.remote_tensor_contract import SCHEMA, OUTCOME_SCHEMA, RENEWAL_SCHEMA, SHARED_CAPABILITY_SCHEMA, MAX_BYTES, MAX_HANDLES, MAX_REGION_CACHE_BYTES, SUPPORTED_DTYPES, decode_tree, resolve_remote_operator, validate_remote_upload, validate_shared_capability
from djinn.core.remote_tensor_contract import CLOSE_SCHEMA, PHASE_RETAIN_SCHEMA, configured_region_temporary_bytes, validate_region_temporary_bytes
from djinn.core.operator_semantics import schema_argument_values as _schema_argument_values
from djinn.core.remote_tensor_region import REGION_SCHEMA, OBSERVE_SCHEMA, OBSERVE_INPUT_SCHEMA, REGION_BUDGET_SCHEMA
from .remote_tensor_transaction import PreparedTensorOperation, StaticTensorMetadata, prepare_publication, install_publication
from .remote_region_cache import RegionMetadataCache
from .gpu_serialization import gpu_execution_guard
from .completion_safe_launch import (
    run_completion_safe,
    quarantine_if_completion_unknown,
    release_completed_error_frames,
    completion_cleanup_allowed,
    mark_gpu_completion_unknown,
    assert_gpu_completion_known,
    GpuCompletionUnknown,
)
from .gpu_reservation import device_allocation_preflight
from .session_manager import SessionState


@dataclass
class TensorSession:
    lease: object
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    sequence: int = 0
    handles: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    shared: set = field(default_factory=set)
    idle: bool = False
    region_temporary_bytes: int = 0


def _backing_sizes(values, *, backing=None, resident_only=False):
    """Census live tensors with one storage lookup per distinct tensor object."""
    if backing is None:
        backing = {}
    seen = set()
    for value in values:
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        if resident_only and value.device.type == "meta":
            continue
        storage = value.untyped_storage()
        token = storage._cdata
        if token not in backing:
            backing[token] = storage.nbytes()
    return backing


def _retire_completed_private(prepared, record, candidate, *, op, failed, retain_phase):
    """Drop duplicate private bindings; installed tables remain authoritative."""
    if prepared is not None:
        staged = getattr(prepared, "staged", None)
        if staged is not None and (record is None or staged is not record.handles):
            staged.clear()
        private = getattr(prepared, "private_record", None)
        # Successful retained/group tuples may be deliberately held by callers
        # testing output retirement. Production launch captures are detached;
        # a completed abort/observation has no such transferred private owner.
        if private is not None and (failed or op == "observe"
                                    or op == "phase" and not retain_phase):
            if record is None or private.handles is not record.handles:
                private.handles.clear()
                workspace = getattr(private, "transaction_workspace", None)
                if workspace is not None:
                    workspace.failed = True
        prepared.operation = None
        if hasattr(prepared, "shared_get"):
            prepared.shared_get = None
    if op == "observe_many" or getattr(prepared, "observation_rows", False):
        rows = candidate[0] if type(candidate) is tuple else candidate
        if type(rows) is list:
            for row in rows:
                if type(row) is list:
                    row.clear()
            rows.clear()


def _materialized_wire_data(candidate):
    """Own a completed CPU result through response delivery with one copy.

    ``candidate`` is private, contiguous CPU storage produced by the joined
    D2H operation.  Segmented response assembly can send a read-only view of
    that storage directly.  The compatibility switch retains the historical
    immutable bytes representation for the same-source control and fallback.
    Small values remain bytes because the canonical serializer embeds them in
    JSON rather than the binary tail.
    """
    size = int(candidate.numel()) * int(candidate.element_size())
    if (
        size <= 1024
        or os.environ.get('DJINN_REMOTE_TENSOR_SEGMENTED_RESPONSE', '1') != '1'
    ):
        return candidate.numpy().tobytes()
    view = memoryview(candidate.numpy()).cast('B').toreadonly()
    if len(view) != size:
        raise RuntimeError('remote tensor output byte view has inconsistent size')
    return view


def _materialized_cpu_snapshot(value):
    """Return distinct completed CPU backing, contiguous for segmented delivery."""
    # Allocate exactly the logical result. A to(cpu).contiguous() sequence can
    # retain a large strided backing before making its second allocation.
    target = torch.empty_like(value, device="cpu", memory_format=torch.contiguous_format)
    target.copy_(value.detach())
    return target


def _materialize_output_metadata(record, handle, max_bytes):
    """Snapshot one handle's metadata without retaining its physical backing."""
    if type(handle) is not str or handle not in record.handles:
        raise ValueError("stale or foreign tensor handle")
    storage, value = record.handles[handle]
    shape, dtype = tuple(value.shape), str(value.dtype)
    payload_bytes = value.numel() * value.element_size()
    if not 0 < payload_bytes <= max_bytes:
        raise ValueError("invalid remote tensor output bound")
    signature = (handle, storage, shape, tuple(value.stride()), value.storage_offset(),
                 value.untyped_storage().nbytes(), dtype)
    plan = dict(geometry=(((shape, dtype),),), payload_bytes=payload_bytes,
                metadata_bytes=4096 + 512 + 64 * len(shape), terminal_bytes=0)
    return plan, signature


def _pack_cpu_snapshots(rows):
    """Copy values directly into owning dense wire slices where aligned.

    Dense legacy offsets are preserved. Unaligned mixed-dtype slots use one
    independently owned logical snapshot as a bounded compatibility fallback.
    The caller reserves both the destination and this largest possible copy.
    """
    size = sum(value.numel() * value.element_size() for row in rows for value in row)
    flat = torch.empty(size, dtype=torch.uint8, device="cpu")
    descriptions, offset = [], 0
    for row in rows:
        description = []
        for value in row:
            nbytes = value.numel() * value.element_size()
            destination = flat[offset:offset + nbytes]
            if offset % value.element_size() == 0:
                destination.view(value.dtype).reshape(value.shape).copy_(value.detach())
            else:
                snapshot = _materialized_cpu_snapshot(value)
                destination.copy_(snapshot.reshape(-1).view(torch.uint8))
            description.append(dict(shape=list(value.shape), dtype=str(value.dtype),
                                    byte_offset=offset, byte_count=nbytes))
            offset += nbytes
        descriptions.append(description)
    return flat, descriptions


class _QueuedOutputLease:
    """Release host ownership and wake weighted output admission exactly once."""

    def __init__(self, lease, admission):
        self._lease = lease
        self._admission_ref = weakref.ref(admission)
        # Construction does not yet own the caller's reservation or admission
        # counter. Even a failure after finalizer registration is inert until
        # reserve() publishes both ownership fields without further allocation.
        self._state = {"remaining": 0, "active": False}
        self._finalizer = weakref.finalize(
            self, self._release, lease, self._admission_ref, self._state
        )

    @staticmethod
    def _release(lease, admission_ref, state):
        if not state["active"]:
            return
        state["active"] = False
        lease.release()
        admission = admission_ref()
        if admission is not None:
            admission.released(state["remaining"])
        state["remaining"] = 0

    def transfer_pending_to_quota(self, account, nbytes):
        if type(nbytes) is not int or not 0 <= nbytes <= self._state["remaining"]:
            raise ValueError("invalid queued-output reservation transfer")
        if not nbytes:
            return
        remaining = self._state["remaining"] - nbytes
        self._lease.transfer_pending_to_quota(account, nbytes)
        self._state["remaining"] = remaining
        admission = self._admission_ref()
        if admission is not None:
            admission.released(nbytes)

    def release(self):
        if self._finalizer.alive:
            self._finalizer()


class _OutputAdmission:
    """FIFO wait only for capacity currently owned by deliverable responses.

    Persistent parked state is not speculative capacity. A request that cannot
    fit after every in-flight output retires is refused immediately. A request
    that can fit waits without allocating its CPU snapshot, and its eventual
    lease wakes the next waiter on explicit release or collection.
    """

    def __init__(self):
        self._loop = None
        self._waiters = deque()
        self._outstanding_bytes = 0

    def _wake_head(self):
        if self._waiters and not self._waiters[0].done():
            self._waiters[0].set_result(None)

    async def reserve(self, budget, owner, category, nbytes, *, deadline=None):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("output admission cannot span event loops")
        ticket = loop.create_future()
        self._waiters.append(ticket)
        if len(self._waiters) == 1:
            ticket.set_result(None)
        try:
            while True:
                if deadline is None:
                    await ticket
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("request_deadline_exceeded: remote tensor output admission")
                    async with asyncio.timeout(remaining):
                        await ticket
                try:
                    lease = budget.reserve(owner, category, nbytes)
                except Exception as error:
                    from djinn.backend.runtime.host_memory import HostMemoryRejected
                    if not isinstance(error, HostMemoryRejected):
                        raise
                    snapshot = budget.snapshot()
                    limit = snapshot["limit_bytes"]
                    persistent = snapshot["reserved_bytes"] - self._outstanding_bytes
                    if limit is None or persistent + nbytes > limit:
                        raise
                    # The head remains the only contender until a live output
                    # lease retires. This is FIFO and has no polling interval.
                    ticket = loop.create_future()
                    self._waiters[0] = ticket
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    lease.release()
                    raise TimeoutError("request_deadline_exceeded: remote tensor output admission")
                try:
                    outstanding = self._outstanding_bytes + nbytes
                    output = _QueuedOutputLease(lease, self)
                except BaseException:
                    # The staged wrapper has no ownership, including if its
                    # finalizer was installed before construction failed.
                    lease.release()
                    raise
                self._outstanding_bytes = outstanding
                output._state["remaining"] = nbytes
                output._state["active"] = True
                self._waiters.popleft()
                self._wake_head()
                return output
        finally:
            if ticket in self._waiters:
                was_head = self._waiters[0] is ticket
                self._waiters.remove(ticket)
                if was_head:
                    self._wake_head()

    def released(self, nbytes):
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def reconcile():
            if nbytes > self._outstanding_bytes:
                raise RuntimeError("output admission release exceeds ownership")
            self._outstanding_bytes -= nbytes
            self._wake_head()

        try:
            on_owner_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_owner_loop = False
        if on_owner_loop:
            # Finish a release on the request loop before it can send a refusal
            # or admit another request using the updated host budget.
            reconcile()
            return

        # Accounting transfer/release has already succeeded. A closing loop is
        # observational and must not turn that completed transfer into failure.
        try:
            loop.call_soon_threadsafe(reconcile)
        except RuntimeError:
            pass


class RemoteTensorRuntime:
    def __init__(self, manager, device, *, max_bytes=MAX_BYTES, max_handles=MAX_HANDLES,
                 worker_capacity_bytes=None, host_capacity_bytes=None,
                 region_temporary_bytes=None):
        for name, value in (("max_bytes", max_bytes), ("max_handles", max_handles),
                            ("worker_capacity_bytes", worker_capacity_bytes),
                            ("host_capacity_bytes", host_capacity_bytes)):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        self.worker_capacity_bytes = worker_capacity_bytes
        self.host_capacity_bytes = 4 * max_bytes if host_capacity_bytes is None else host_capacity_bytes
        self.manager = manager
        self.device = torch.device(device)
        self.max_bytes = max_bytes
        self.region_temporary_bytes = (
            configured_region_temporary_bytes() if region_temporary_bytes is None
            else validate_region_temporary_bytes(region_temporary_bytes)
        )
        self.max_handles = max_handles
        self.worker_epoch = uuid.uuid4().hex
        self.sessions = {}
        self.shared = {}
        # Capabilities are generation-local bearer authorities.  They do not
        # retain backing: the reverse map is removed with the final owner.
        self.shared_capabilities = {}
        self.shared_capability_by_storage = {}
        self.lock = threading.RLock()
        self.executions = 0
        self.owners = {}
        self.request_phases = {}
        self._request_observation_lock = threading.Lock()
        self.placement_gate = asyncio.Lock()
        self.output_admission = _OutputAdmission()
        self.region_telemetry_batch = os.environ.get("DJINN_REGION_TELEMETRY_BATCH", "1") == "1"
        region_cache_bytes = int(os.environ.get(
            "DJINN_REMOTE_REGION_PLAN_CACHE_BYTES", str(2 * 1024**2)
        ))
        if not 0 < region_cache_bytes <= MAX_REGION_CACHE_BYTES:
            raise ValueError(
                "DJINN_REMOTE_REGION_PLAN_CACHE_BYTES must be within the bounded profile"
            )
        self.region_plan_cache = RegionMetadataCache(
            enabled=os.environ.get("DJINN_REMOTE_REGION_PLAN_CACHE", "1") == "1",
            max_bytes=region_cache_bytes,
        )
        self.region_executor = os.environ.get("DJINN_REMOTE_REGION_EXECUTOR", "off")
        if self.region_executor not in ("off", "fx"):
            raise ValueError("DJINN_REMOTE_REGION_EXECUTOR must be off or fx")
        # Observation only; placement authority remains the existing adapter.
        self._placement_observation = None
        from .remote_tensor_residency import RemoteTensorResidency

        self.residency = RemoteTensorResidency(self)
        manager.register_acknowledged_cleanup_callback(self.cleanup)

    def release_lease(self, lease):
        """Caller has drained exact resource holds; never release a replacement."""
        assert_gpu_completion_known()
        while True:
            with self.manager.lock:
                # A mover may hold runtime metadata while its joined copy runs.
                # Never hold the lease authority while waiting for that lock:
                # unrelated authenticated renewal needs the manager alone.
                acquired = self.lock.acquire(blocking=False)
                if acquired:
                    try:
                        assert_gpu_completion_known()
                        if lease.resource_borrows:
                            raise RuntimeError("remote tensor cleanup before resource drain")
                        record = self.sessions.get(lease.session_id)
                        if record is not None and record.lease is lease:
                            self.residency.release_record(record)
                            self.sessions.pop(lease.session_id)
                        return
                    finally:
                        self.lock.release()
            # Background cleanup can block here, but holds no manager lock.
            # Release runtime before retrying M->R; do not invert their order.
            with self.lock:
                pass

    async def drain_and_release(self, lease):
        completions = [done for owner, done in list(self.owners.values()) if owner is lease]
        if completions:
            await asyncio.shield(asyncio.gather(*completions))
        async with self.placement_gate:
            self.release_lease(lease)

    def cleanup(self, ticket):
        try:
            self.release_lease(ticket.lease)
            ticket.acknowledge()
        except BaseException as error:
            ticket.acknowledge(error)

    def prepare_handle_release(self, record, request):
        """Build retirement metadata before changing any backing ownership."""
        handles = request.get("handles")
        if (type(handles) is not list or not 1 <= len(handles) <= self.max_handles
                or any(type(h) is not str for h in handles)
                or len(set(handles)) != len(handles)
                or any(h not in record.handles for h in handles)):
            raise ValueError("release requires bounded distinct owned handles")
        retired = set(handles)
        table = {h: entry for h, entry in record.handles.items() if h not in retired}
        surviving = {sid for sid, _ in table.values()}
        removed = {sid for sid, _ in record.handles.values()} - surviving
        versions = {sid: version for sid, version in record.versions.items() if sid in surviving}
        return table, versions, removed, dict(released=handles, versions=versions)

    def install_handle_release(self, record, table, versions, removed):
        # Caller owns exact request custody + GPU serialization after prior
        # completion. Unknown completion is refused before this path. There is
        # no implicit restoration and no Python-finalizer GPU deallocation.
        for sid in removed:
            if sid in record.shared:
                _, owners = self.shared[sid]
                if owners == {id(record.lease)}:
                    self.residency.release(sid)
                    self._remove_shared(sid)
                else:
                    owners.discard(id(record.lease))
                record.shared.remove(sid)
            else:
                self.residency.release(sid)
        record.handles = table
        record.versions = versions

    def _remove_shared(self, storage):
        """Drop backing and revoke its bearer authority under ``self.lock``."""
        self.shared.pop(storage)
        token = self.shared_capability_by_storage.pop(storage, None)
        if token is not None:
            self.shared_capabilities.pop(token, None)

    @contextmanager
    def shared_owner_publication(self, record, storage, value):
        """Install shared metadata, with exact recovery before handle publication.

        The caller holds the existing publication/runtime locks. Preparation
        allocates all ordinary metadata before the first live insertion. A
        failure after a handle swap stays conservatively committed/unknown.
        """
        original_handles, original_versions = record.handles, record.versions
        original_memberships = record.shared
        entry = self.shared.get(storage)
        new_entry = entry is None
        owner = id(record.lease)
        entry = (value, {owner}) if new_entry else entry
        owners = entry[1]
        already_owned = owner in owners
        token = self.shared_capability_by_storage.get(storage)
        new_token = token is None
        if new_token:
            token = secrets.token_urlsafe(32)
            if token in self.shared_capabilities:
                raise RuntimeError("shared capability collision")
        capability = dict(schema=SHARED_CAPABILITY_SCHEMA,
                          worker_epoch=self.worker_epoch, token=token)
        memberships = original_memberships | {storage}
        try:
            if new_entry:
                self.shared[storage] = entry
            if new_token:
                self.shared_capability_by_storage[storage] = token
                self.shared_capabilities[token] = storage
            if not already_owned:
                owners.add(owner)
            record.shared = memberships
            yield capability
        except BaseException as error:
            # A successful terminal GPU join is a separate obligation from
            # metadata rollback. Never revoke another owner's identity or
            # remove metadata once a public handle table may depend on it.
            if (completion_cleanup_allowed(error)
                    and record.handles is original_handles
                    and record.versions is original_versions):
                if record.shared is memberships:
                    record.shared = original_memberships
                if not already_owned:
                    owners.discard(owner)
                if new_token:
                    if self.shared_capability_by_storage.get(storage) == token:
                        self.shared_capability_by_storage.pop(storage)
                    if self.shared_capabilities.get(token) == storage:
                        self.shared_capabilities.pop(token)
                if new_entry and self.shared.get(storage) is entry:
                    self.shared.pop(storage)
            raise

    def install_shared_owner(self, record, storage, value):
        """Publish a standalone verified immutable owner."""
        with self.shared_owner_publication(record, storage, value) as capability:
            return capability

    def prepare_shared_attach(self, record, request):
        """Validate and build an immutable attach without changing ownership.

        This path reads no tensor bytes and performs no placement transition.
        Its caller holds the runtime/publication lock, so the backing cannot be
        retired between this preparation and publication.
        """
        token = validate_shared_capability(request.get("capability"), self.worker_epoch)
        storage = self.shared_capabilities.get(token)
        entry = self.shared.get(storage) if storage is not None else None
        if entry is None:
            raise ValueError("expired shared tensor capability")
        value, _ = entry
        already_owned = storage in record.shared
        size = value.untyped_storage().nbytes()
        self._budget(record, 0 if already_owned else size, 1, physical_additional=0)
        handle = uuid.uuid4().hex
        versions = dict(record.versions)
        versions.setdefault(storage, 0)
        table = dict(record.handles)
        table[handle] = (storage, value)
        response = dict(
            result={"tensor": self.descriptor(handle, table[handle], versions)},
            versions=versions,
            shared_capability=dict(schema=SHARED_CAPABILITY_SCHEMA,
                                   worker_epoch=self.worker_epoch, token=token),
        )
        return storage, table, versions, response

    def install_shared_attach(self, record, prepared):
        """Publish a fully validated attach at the explicit commit boundary."""
        storage, table, versions, response = prepared
        record.handles = table
        record.versions = versions
        _, owners = self.shared[storage]
        owners.add(id(record.lease))
        record.shared.add(storage)
        return response

    def authenticate(self, request):
        record = self.sessions.get(request.get("session_id"))
        if (
            record is None
            or record.token != request.get("token")
            or record.lease.epoch != request.get("epoch")
            or request.get("worker_epoch") != self.worker_epoch
        ):
            raise ValueError("stale or foreign remote tensor session")
        return record

    def authenticate_close(self, request):
        """Resolve CLOSE to its exact retained lease, including after cleanup.

        No tensor record or new registry is retained. Lease replacement removes
        this credential together with the old close coordinator; the manager's
        epoch barrier remains authoritative. Caller passes this exact lease to
        the close coordinator after dropping metadata locks.
        """
        with self.manager.lock:
            lease = self.manager.sessions.get(request.get("session_id"))
            token = request.get("token")
            if (request.get("worker_epoch") != self.worker_epoch
                    or lease is None or type(request.get("epoch")) is not int
                    or lease.epoch != request["epoch"]
                    or type(token) is not str or len(token) != 32
                    or lease.remote_close_auth is None):
                raise ValueError("remote close proof unavailable or stale identity")
            generation, opening_epoch, digest = lease.remote_close_auth
            if (generation != self.worker_epoch or opening_epoch != request["epoch"]
                    or not hmac.compare_digest(
                    digest, hashlib.sha256(token.encode()).digest())):
                raise ValueError("stale or foreign remote tensor close credential")
            return lease

    def descriptor(self, handle, entry, versions):
        storage, value = entry
        return dict(
            handle=handle,
            storage_id=storage,
            shape=list(value.shape),
            stride=list(value.stride()),
            storage_offset=value.storage_offset(),
            storage_bytes=value.untyped_storage().nbytes(),
            dtype=str(value.dtype),
            version=versions[storage],
            execution_device=str(value.device),
        )

    def renew(self, request):
        """Authenticated control traffic, independent of GPU/mutation custody.

        Session insertion/removal is protected by the manager lock. Token and
        incarnation are immutable; avoid the runtime lock, which a joined mover
        may hold while the event loop must continue serving heartbeats.
        """
        identity = dict(session_id=request.get("session_id"), epoch=request.get("epoch"),
                        worker_epoch=self.worker_epoch)
        try:
            if request.get("schema") != SCHEMA or request.get("renewal_schema") != RENEWAL_SCHEMA:
                raise ValueError("unsupported renewal schema")
            if type(request.get("epoch")) is not int or request["epoch"] < 0:
                raise ValueError("renewal requires an exact non-negative integer epoch")
            with self.manager.lock:
                record = self.authenticate(request)
                if self.manager.sessions.get(record.lease.session_id) is not record.lease:
                    raise ValueError("session incarnation changed")
                if not self.manager.heartbeat(record.lease.session_id, expected_epoch=record.lease.epoch):
                    raise ValueError("session is closed or expired")
            return dict(status="success", renewed=True, renewal_schema=RENEWAL_SCHEMA, **identity)
        except Exception as error:
            return dict(status="error", renewed=False, code="LEASE_RENEWAL_REFUSED",
                        message=str(error), renewal_schema=RENEWAL_SCHEMA, **identity)

    def resident_bytes(self):
        """Admission-only physical union; never build diagnostic inventories."""
        with self.lock:
            backing = self.residency.resident_backings()
            if not self.shared:
                # With private bindings, a direct storage scan avoids tracking
                # tensor objects solely to deduplicate the shared owners.
                for record in self.sessions.values():
                    for _, value in record.handles.values():
                        if value.device.type != "meta":
                            storage = value.untyped_storage()
                            backing[storage._cdata] = storage.nbytes()
                return sum(backing.values())
            # A partially published immutable upload can be rooted here before
            # any session handle exists. Attached handles may also reference
            # that exact tensor. Distinct views still deduplicate by storage.
            values = chain((value for value, _ in self.shared.values()),
                           (value for record in self.sessions.values()
                            for _, value in record.handles.values()))
            _backing_sizes(values, backing=backing, resident_only=True)
            return sum(backing.values())

    def stats(self):
        # Group preparation runs in the launch thread. Snapshot ownership under
        # the metadata lock so an unrelated lease cleanup cannot mutate iteration.
        with self.lock:
            tables = [record.handles for record in self.sessions.values()]
            shared = list(self.shared.values())
        private = {}
        logical = 0
        for table in tables:
            all_backing = {sid: t.untyped_storage().nbytes() for sid, t in table.values()}
            logical += sum(all_backing.values())
            own = {
                t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                for _, t in table.values()
                if t.device.type != "meta"
            }
            for sid, n in own.items():
                private[sid] = n
        placement = self.residency.store.stats()
        # An interrupted placement publication can retain an authoritative
        # resident store entry before its aliases are repaired. Count it once.
        private.update(self.residency.resident_backings())
        diagnostics = {}
        if os.environ.get("DJINN_REMOTE_TENSOR_DIAGNOSTICS") == "1" and self.device.type == "cuda":
            diagnostics["gpu_allocated_bytes"] = torch.cuda.memory_allocated(self.device)
            # This is process-cumulative allocator telemetry, not a per-request
            # physical peak. It is exposed only under the existing diagnostic
            # opt-in and does not participate in admission.
            from .gpu_reservation import get_gpu_reservation_controller
            diagnostics["gpu_reservation"] = get_gpu_reservation_controller().stats()
            # Observe only existing slabs: get_vmu/slab properties may allocate.
            from djinn.backend.runtime.unified_vmu import _global_vmus

            slabs = []
            for index, vmu in list(_global_vmus.items()):
                for name in ("text_segment", "data_segment", "stack_segment"):
                    segment = getattr(vmu, name)
                    buffer = segment.buffer
                    slabs.append(
                        dict(
                            device=index,
                            segment=name,
                            capacity=segment.capacity,
                            backing_bytes=0 if buffer is None else buffer.untyped_storage().nbytes(),
                        )
                    )
            diagnostics["vmu_slabs"] = slabs
            diagnostics["gpu_reserved_bytes"] = torch.cuda.memory_reserved(self.device)
        return dict(
            **diagnostics,
            region_plan_cache=self.region_plan_cache.stats(),
            pid=os.getpid(),
            worker_epoch=self.worker_epoch,
            execution_device=str(self.device),
            sessions=len(tables),
            handles=sum(len(table) for table in tables),
            unique_tensor_bytes=sum(private.values()) + placement["parked_bytes"],
            resident_tensor_bytes=sum(private.values()),
            parked_tensor_bytes=placement["parked_bytes"],
            host_reserved_bytes=placement["host_reserved_bytes"],
            physical_storages=len(private) + placement["parked_states"],
            logical_tensor_bytes=logical,
            shared_storages=len(shared),
            shared_bytes=sum(v.untyped_storage().nbytes() for v, _ in shared),
            executions=self.executions,
        )

    def inventory(self):
        """Read-only physical inventory; contention is unknown, never zero.

        The reporter owns no backing. This sample is not an admission promise:
        physical IDs are sample-scoped, and later requests revalidate custody.
        """
        from .resource_report import physical_backing_id

        sample = dict(schema="djinn.owner-inventory/1", owner="remote_tensor",
                      worker_epoch=self.worker_epoch, sampled_at_unix_s=time.time(),
                      movement=self._placement_observation, execution_device=str(self.device),
                      scope="registered retained store/shared/live backing roots",
                      exclusions=["execution temporaries", "response buffers",
                                  "quarantine-only private candidates", "allocator reserve"],
                      complete=False, busy=True, storages=[], totals=None)
        if not self.manager.lock.acquire(blocking=False):
            return dict(sample, reason="lease_metadata_busy")
        try:
            if not self.lock.acquire(blocking=False):
                return dict(sample, reason="runtime_metadata_busy")
            try:
                parked = self.residency.store.resource_inventory()
                if not parked.get("complete"):
                    return dict(sample, reason="placement_metadata_busy")
                parked_rows = {sid: row for row in parked["storages"] for sid in row["storage_ids"]}
                healthy = True
                try:
                    assert_gpu_completion_known()
                except GpuCompletionUnknown:
                    healthy = False
                rows = {}
                live_storages = set()
                for record in self.sessions.values():
                    owner = dict(session_id=record.lease.session_id, epoch=record.lease.epoch,
                                 idle=record.idle, resource_borrows=record.lease.resource_borrows,
                                 lease_valid=(self.manager.sessions.get(record.lease.session_id) is record.lease
                                              and record.lease.state is SessionState.ACTIVE
                                              and not record.lease.is_expired and not record.lease.hard_revoked))
                    owner_key = (owner["session_id"], owner["epoch"])
                    for sid, value in record.handles.values():
                        live_storages.add(sid)
                        is_parked = sid in self.residency.parked
                        backing = parked_rows.get(sid)
                        # The store commits before alias/cache installation. A
                        # completed copy can therefore leave two retained roots
                        # after a publication failure. Never silently omit one.
                        if (backing is not None and
                                (backing["residency"] == "parked") != is_parked):
                            return dict(sample, reason="placement_snapshot_changed")
                        if is_parked:
                            if backing is None:
                                return dict(sample, reason="placement_snapshot_changed")
                            if not value.is_meta:
                                return dict(sample, reason="placement_snapshot_changed")
                            identity = backing["physical_id"]
                            size = backing["physical_bytes"]
                            device = backing["device"]
                            pinned = backing["pinned_host_bytes"]
                            pageable = backing["pageable_host_bytes"]
                            entry_busy = backing.get("busy", True)
                        else:
                            if value.device.type == "meta":
                                return dict(sample, reason="unbound_backing")
                            identity = physical_backing_id(value)
                            if backing is not None and identity != backing["physical_id"]:
                                return dict(sample, reason="placement_snapshot_changed")
                            size = value.untyped_storage().nbytes()
                            device = str(value.device)
                            pinned = size if value.device.type == "cpu" and value.is_pinned() else 0
                            pageable = size - pinned if value.device.type == "cpu" else 0
                            entry_busy = backing.get("busy", True) if backing is not None else False
                        row = rows.setdefault(identity, dict(
                            physical_id=identity, storage_ids=set(), device=device,
                            residency="parked" if is_parked else "resident", physical_bytes=size,
                            resident_bytes=0 if is_parked else size, parked_bytes=size if is_parked else 0,
                            pinned_host_bytes=pinned, pageable_host_bytes=pageable,
                            logical_view_bytes=0, view_count=0, owners={}, busy=False,
                            reclaimable_bytes=0,
                        ))
                        row["storage_ids"].add(sid)
                        row["owners"][owner_key] = owner
                        row["view_count"] += 1
                        row["logical_view_bytes"] += value.numel() * value.element_size()
                        row["busy"] |= (entry_busy or owner["resource_borrows"] > 0
                                        or not owner["lease_valid"]
                                        or not healthy or self._placement_observation is not None)
                # Shared roots may outlive a handle, and a store entry can
                # survive interrupted retirement. Without a matching live alias
                # this view cannot establish their complete ownership closure.
                if (not set(parked_rows).issubset(live_storages)
                        or not self.residency.parked.issubset(live_storages)
                        or not self.shared.keys() <= live_storages):
                    return dict(sample, reason="unbound_retained_backing")
                for sid, (value, _) in self.shared.items():
                    if sid in self.residency.parked:
                        if not value.is_meta:
                            return dict(sample, reason="placement_snapshot_changed")
                    elif (value.is_meta
                          or physical_backing_id(value) not in rows
                          or sid not in rows[physical_backing_id(value)]["storage_ids"]):
                        return dict(sample, reason="placement_snapshot_changed")
                for row in rows.values():
                    row["storage_ids"] = sorted(row["storage_ids"])
                    row["owners"] = list(row["owners"].values())
                    row["owner_count"] = len(row["owners"])
                    if (row["device"].startswith("cuda") and row["residency"] == "resident"
                            and not row["busy"] and all(owner["idle"] for owner in row["owners"])):
                        row["reclaimable_bytes"] = row["physical_bytes"]
                totals = {key: sum(row[key] for row in rows.values()) for key in (
                    "physical_bytes", "resident_bytes", "parked_bytes", "pinned_host_bytes",
                    "pageable_host_bytes", "logical_view_bytes", "view_count", "reclaimable_bytes")}
                totals["physical_storages"] = len(rows)
                return dict(sample, complete=True, busy=any(row["busy"] for row in rows.values()),
                            storages=list(rows.values()), totals=totals)
            finally:
                self.lock.release()
        finally:
            self.manager.lock.release()

    def _prepare(self, record, request, *, static_metadata=None, validated_upload=None):
        handles = record.handles
        workspace = getattr(record, "transaction_workspace", None)
        versions = record.versions if workspace is not None else dict(record.versions)
        if workspace is not None:
            workspace.check(workspace.revision)
        new_shared = None
        if request["op"] == "upload":
            raw, shape, dtype, shared_key = (validated_upload if validated_upload is not None
                                           else validate_remote_upload(request, self.max_bytes))
            immutable = shared_key is not None
            key = shared_key if immutable else "private:" + uuid.uuid4().hex
            size = len(raw)
            # Snapshot under the metadata lock before admission; this strong
            # reference survives another owner closing before publication.
            with self.lock:
                shared = self.shared.get(key) if immutable else None
            allocation = size if shared is None else 0
            already_owned = any(storage == key for storage, _ in handles.values())
            self._budget(record, 0 if already_owned else size, 1, physical_additional=allocation)

            def operation():
                nonlocal new_shared
                # The snapshot owns any shared backing while cleanup runs.
                # GPU serialization excludes other publications/moves; copying
                # must not hold the metadata lock needed by admission/renewal.
                if immutable and shared is not None:
                    value = shared[0]
                else:
                    value = (
                        torch.frombuffer(bytearray(raw), dtype=dtype)
                        .reshape(shape)
                        .to(self.device, copy=True)
                    )
                if immutable:
                    new_shared = (key, value)
                return value

            return PreparedTensorOperation(
                operation=operation, staged={}, versions=versions, allocation_bytes=allocation,
                expected_versions=record.versions, upload_storage=key, shared_get=lambda: new_shared)
        from djinn.core.remote_tensor_contract import normalize_remote_operator_call
        func, args_tree, kwargs_tree = normalize_remote_operator_call(
            request["operator"], request["args"], request["kwargs"]
        )
        request = dict(request, args=args_tree, kwargs=kwargs_tree)
        if static_metadata is not None and static_metadata.function is not func:
            raise ValueError("static tensor operator identity changed")
        used = set()

        def get(handle):
            if type(handle) is not str or handle not in handles:
                raise ValueError("stale or foreign tensor handle")
            device = handles[handle][1].device
            if (device.type != self.device.type
                    or (self.device.type == "cuda" and self.device.index is not None
                        and device.index != self.device.index)):
                raise ValueError("tensor dependency is not on the execution device")
            used.add(handle)
            return handles[handle][1]

        args = decode_tree(request["args"], get, device=self.device)
        kwargs = decode_tree(request["kwargs"], get, device=self.device)
        if type(args) is not tuple or type(kwargs) is not dict:
            raise ValueError("invalid operator arguments")
        writes = set()
        for arg, val in _schema_argument_values(func._schema, args, kwargs):
            if arg.alias_info is not None and arg.alias_info.is_write:
                for t in pytree.tree_leaves(val):
                    if torch.is_tensor(t):
                        if workspace is not None:
                            writes.update(workspace.write_storages(t.untyped_storage()._cdata))
                        else:
                            for sid, v in handles.values():
                                if v.untyped_storage()._cdata == t.untyped_storage()._cdata:
                                    writes.add(sid)
        if any(sid.startswith("shared:") for sid in writes):
            raise ValueError("immutable shared tensor cannot be mutated")
        affected = ([h for sid in writes for h in workspace.logical[sid]]
                    if workspace is not None else [h for h, (sid, _) in handles.items() if sid in writes])
        if any(torch._debug_has_internal_overlap(handles[h][1]) != 0 for h in affected):
            raise ValueError("overlapping/uncertain write layout unsupported")
        if static_metadata is None:
            meta_storage = {}
            metas = {}
            for handle in used:
                sid, value = handles[handle]
                if sid not in meta_storage:
                    size = value.untyped_storage().nbytes()
                    if size % value.element_size():
                        raise ValueError("storage size is incompatible with tensor dtype")
                    meta_storage[sid] = torch.empty(
                        size // value.element_size(), device="meta", dtype=value.dtype
                    )
                metas[handle] = meta_storage[sid].as_strided(value.shape, value.stride(), value.storage_offset())
            meta_args = decode_tree(request["args"], metas.__getitem__, device="meta")
            meta_kwargs = decode_tree(request["kwargs"], metas.__getitem__, device="meta")
            before = {h: (tuple(t.shape), tuple(t.stride()), t.storage_offset()) for h, t in metas.items()}
            meta_result = func(*meta_args, **meta_kwargs)
            if any(before[h] != (tuple(t.shape), tuple(t.stride()), t.storage_offset()) for h, t in metas.items()):
                raise ValueError("metadata mutation/resize unsupported")
            outputs = [t for t in pytree.tree_leaves(meta_result) if torch.is_tensor(t)]
            if any(t.device.type != "meta" or str(t.dtype) not in SUPPORTED_DTYPES or t.layout != torch.strided
                   or t.numel() == 0 for t in outputs):
                raise ValueError("unsupported output dtype/layout")
            existing = {t.untyped_storage()._cdata for t in meta_storage.values()}
            output_bytes = sum({t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                                for t in outputs if t.untyped_storage()._cdata not in existing}.values())
            input_objects = {id(t) for t in metas.values()}
            output_handles = len({id(t) for t in outputs if id(t) not in input_objects})
            static_metadata = StaticTensorMetadata(func, output_bytes, output_handles)
        output_bytes, output_handles = static_metadata.output_bytes, static_metadata.output_handles
        # Group originals remain owned by the live record until publication.
        # Once a shadow points at a private copy (or a newly produced backing),
        # subsequent writes may reuse it: rollback discards the entire shadow.
        original = getattr(record, "group_original", None)
        write_backings = {handles[h][0]: handles[h][1] for h in affected}
        copy_writes = {
            sid for sid, value in write_backings.items()
            if original is None or value.untyped_storage()._cdata in original
        }
        write_bytes = sum(write_backings[sid].untyped_storage().nbytes() for sid in copy_writes)
        # Exact object returns (in-place/out) reuse an existing public handle.
        # Distinct views still require distinct descriptors even on one backing.
        self._budget(
            record, write_bytes + output_bytes, output_handles,
            region_temporary=getattr(record, "group_region_temporary", False),
        )
        staged = {}

        def operation():
            copies = {}
            for sid in copy_writes:
                value = write_backings[sid]
                copies[sid] = value.as_strided(
                    (value.untyped_storage().nbytes() // value.element_size(),),
                    (1,), 0,
                ).clone()
            for handle in affected:
                sid, value = handles[handle]
                if sid in copies:
                    staged[handle] = (
                        sid, copies[sid].as_strided(value.shape, value.stride(), value.storage_offset())
                    )

            def concrete(h):
                return staged.get(h, handles[h])[1]

            self.executions += 1
            return func(
                *decode_tree(request["args"], concrete, device=self.device),
                **decode_tree(request["kwargs"], concrete, device=self.device),
            )

        if workspace is None:
            for sid in writes:
                versions[sid] += 1
        return PreparedTensorOperation(
            operation=operation, staged=staged, versions=versions,
            allocation_bytes=write_bytes + output_bytes, expected_versions=record.versions,
            write_set=frozenset(writes), static_metadata=static_metadata,
            expected_revision=workspace.revision if workspace is not None else None)

    def _retained_budget(self, handles):
        """Check the full proposed public backing at the publication boundary."""
        backing = _backing_sizes(value for _, value in handles.values())
        if sum(backing.values()) > self.max_bytes or len(handles) > self.max_handles:
            raise MemoryError("remote tensor session quota")

    def _check_worker_capacity(self, current_bytes, additional_bytes):
        """Check unique managed backing, separately from free-VRAM preflight.

        Callers retain existing GPU/runtime exclusion. Group nodes pass their
        conservative request baseline; restoration samples the current union.
        """
        limit = self.worker_capacity_bytes if self.worker_capacity_bytes is not None else 4 * self.max_bytes
        if current_bytes + additional_bytes > limit:
            raise MemoryError("remote tensor worker quota")

    def _budget(self, record, additional, handles, *, physical_additional=None,
                region_temporary=False):
        if physical_additional is None:
            physical_additional = additional
        workspace = getattr(record, "transaction_workspace", None)
        in_group = hasattr(record, "group_original")
        if workspace is not None:
            workspace.check(workspace.revision)
            extra = workspace.extra_bytes
            public_bytes = workspace.original_bytes
            retained_bytes = public_bytes + extra
            owned_handles = workspace.owned_handles
        else:
            own = _backing_sizes(value for _, value in record.handles.values())
            if in_group:
                original = record.group_original
                originals = record.group_original_handles
                original_objects = {id(record.handles[h][1]) for h in originals}
                private_objects = {id(t) for h, (_, t) in record.handles.items()
                                   if h not in originals} - original_objects
                owned_handles = len(originals) + len(private_objects)
                extra = sum(n for key, n in own.items() if key not in original)
                public_bytes = sum(original.values())
                retained_bytes = sum(own.values()) + sum(n for key, n in original.items() if key not in own)
            else:
                owned_handles = len(record.handles)
                extra = 0
                public_bytes = retained_bytes = sum(own.values())
        if region_temporary and record.region_temporary_bytes:
            # Only server-admitted read-only regions enter this branch. Public
            # backing retains its entitlement; live private overlap is bounded
            # independently, including outputs held by earlier invocations.
            if public_bytes > self.max_bytes or owned_handles + handles > self.max_handles:
                raise MemoryError("remote tensor session quota")
            if extra + additional > record.region_temporary_bytes:
                raise MemoryError("remote tensor region temporary quota")
        elif retained_bytes + additional > self.max_bytes or owned_handles + handles > self.max_handles:
            raise MemoryError("remote tensor session quota")
        worker_bytes = record.group_worker_bytes if in_group else self.resident_bytes()
        self._check_worker_capacity(worker_bytes + extra, physical_additional)

    def request_stats(self):
        """Observational request custody; excludes socket response delivery."""
        with self._request_observation_lock:
            phases = tuple(self.request_phases.values())
        return dict(admitted=len(phases), waiting=phases.count("waiting"),
                    executing=phases.count("executing"))

    async def handle(self, request):
        if request.get("op") == "renew":
            return self.renew(request)
        sid = request.get("session_id")
        op = request.get("op")
        hold = None
        record = prepared = publication = operation = tensor_operation = None
        value = snapshot = phase_response = response = None
        work_completion_known = True  # no value/copy work submitted yet
        candidate = None
        output_lease = None
        output_plan = None
        output_base = None
        output_signature = None
        certified_inputs = live_region_descriptors = None
        validated_upload = observe_input = None
        output_transferred = False
        terminal_park_reserved_bytes = 0
        phase_handle = None
        retain_phase = op == "phase" and request.get("terminal_placement") == "retain"
        done = None
        commit_state = "uncommitted"
        completion_state = "not_launched"
        placement_state = "unchanged"
        request_consumed = False
        profile_tag = request.get("_profile_tag")
        profile = {} if type(profile_tag) is str else None
        if profile is not None:
            for source, target in (
                ("_profile_worker_ingress_ms", "worker_internal_ingress_ms"),
                ("_profile_worker_deserialize_ms", "worker_deserialize_ms"),
            ):
                value = request.pop(source, None)
                if type(value) in (int, float) and value >= 0:
                    profile[target] = value
        profile_started_ns = time.perf_counter_ns() if profile is not None else 0
        profile_emitted = False

        def outcome(payload, *, failed=False, worker_health="usable"):
            return dict(
                payload, status="error" if failed else "success",
                outcome_schema=OUTCOME_SCHEMA,
                outcome_identity=dict(session_id=sid, epoch=request.get("epoch"),
                                      sequence=request.get("sequence"), worker_epoch=self.worker_epoch),
                commit_state=commit_state, completion_state=completion_state,
                placement_state=placement_state, request_consumed=request_consumed,
                worker_health=worker_health,
            )

        def diagnostics():
            # Observability cannot revoke a completed publication. Stats are an
            # optional snapshot, never the acknowledgement or ownership proof.
            if request.get("include_stats", True) is False:
                return {}
            try:
                return {"stats": self.stats()}
            except Exception as error:
                assert_gpu_completion_known()
                if isinstance(error, GpuCompletionUnknown):
                    raise
                return {"diagnostics_unavailable": True}

        def emit_profile(*, response_bytes=0):
            """Emit local durations once; callers have already joined GPU work."""
            nonlocal profile_emitted
            if profile is None or profile_emitted:
                return
            from djinn.core.remote_tensor_profile import emit
            profile["worker_handle_ms"] = (
                time.perf_counter_ns() - profile_started_ns
            ) / 1e6
            emit("worker", dict(
                profile, tag=profile_tag, op=op,
                session_id=sid, sequence=request.get("sequence"),
                response_bytes=response_bytes,
            ))
            profile_emitted = True

        def geometry_signature(current):
            if op == "materialize":
                return _materialize_output_metadata(current, request.get("handle"), self.max_bytes)[1]
            return tuple((handle, storage, tuple(value.shape), tuple(value.stride()),
                          value.storage_offset(), value.untyped_storage().nbytes(), str(value.dtype))
                         for handle, (storage, value) in current.handles.items())

        def check_pending():
            # check_request_authority deliberately requires STARTED. Capacity
            # planning/waiting owns a pending hold and must not start it early.
            lease = hold.lease
            if time.monotonic() >= hold.deadline_monotonic:
                raise ValueError("request_deadline_exceeded")
            if (hold.released or hold.state != "pending"
                    or self.manager.sessions.get(sid) is not lease
                    or lease.request_holds.get(hold.request_id) is not hold
                    or lease.epoch != hold.epoch or lease.state is not SessionState.ACTIVE
                    or not lease.is_alive or lease.hard_revoked):
                raise ValueError("remote tensor pending request authority expired or revoked")

        def check_output_geometry(rows):
            if op == "materialize":
                value = rows[0][0]
                actual = (((tuple(value.shape), str(value.dtype)),),)
                if actual != output_plan["geometry"]:
                    raise ValueError("remote tensor output metadata changed after admission")
                return
            from .remote_tensor_groups import output_geometry
            if tuple(tuple(output_geometry(value) for value in row) for row in rows) != output_plan["geometry"]:
                raise ValueError("remote tensor output metadata changed after admission")

        async def reserve_output(plan):
            from djinn.backend.runtime.host_memory import get_host_memory_budget
            from djinn.wire.response_framing import RESPONSE_MAX_QUEUED_BYTES

            # Every wait occurs before execution exclusion and before any
            # restore/launch. Logical snapshots do not retain source backing.
            payload_bytes = plan["payload_bytes"]
            metadata_bytes = plan["metadata_bytes"] + 12 * sum(len(str(request.get(key, ""))) for key in
                ("session_id", "epoch", "sequence", "worker_epoch"))
            payload_copies = (2 if os.environ.get(
                "DJINN_REMOTE_TENSOR_SEGMENTED_RESPONSE", "1") == "1" else 4)
            charge = (
                payload_copies * payload_bytes + 2 * metadata_bytes
                + min(RESPONSE_MAX_QUEUED_BYTES, payload_bytes + metadata_bytes)
                + plan["terminal_bytes"]
                + (len(observe_input.data) if observe_input is not None else 0)
            )
            admission_started_ns = time.perf_counter_ns() if profile is not None else 0
            remaining = hold.deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("request_deadline_exceeded: remote tensor output admission")
            try:
                async with asyncio.timeout(remaining):
                    lease = await self.output_admission.reserve(
                        get_host_memory_budget(),
                        "remote-materialize:" + hold.request_id, "remote_tensor_output", charge,
                    )
            except TimeoutError as error:
                raise TimeoutError("request_deadline_exceeded: remote tensor output admission") from error
            if time.monotonic() >= hold.deadline_monotonic:
                lease.release()
                raise TimeoutError("request_deadline_exceeded: remote tensor output admission")
            if profile is not None:
                profile["worker_output_admission_wait_ms"] = (
                    time.perf_counter_ns() - admission_started_ns
                ) / 1e6
                profile["worker_output_admission_charge_bytes"] = charge
            return lease

        try:
            assert_gpu_completion_known()
            if request.get("schema") != SCHEMA:
                raise ValueError("remote tensor schema mismatch")
            if request.get("outcome_schema", OUTCOME_SCHEMA) != OUTCOME_SCHEMA:
                raise ValueError("remote outcome schema mismatch")
            if op == "execute":
                from djinn.core.remote_tensor_contract import normalize_remote_operator_call
                _, args_tree, kwargs_tree = normalize_remote_operator_call(
                    request["operator"], request["args"], request["kwargs"]
                )
                request = dict(request, args=args_tree, kwargs=kwargs_tree)
            if "include_stats" in request and type(request["include_stats"]) is not bool:
                raise ValueError("include_stats must be a boolean")
            expected_max_bytes = request.get("expected_max_bytes")
            if op == "open" and expected_max_bytes is not None and (
                    type(expected_max_bytes) is not int
                    or expected_max_bytes != self.max_bytes):
                raise ValueError("remote tensor capacity profile mismatch")
            if op == "open":
                if request.get("close_schema", CLOSE_SCHEMA) != CLOSE_SCHEMA:
                    raise ValueError("remote close schema mismatch")
                region_temporary_bytes = validate_region_temporary_bytes(
                    request.get("region_temporary_bytes", 0)
                )
                if (region_temporary_bytes and (
                        request.get("region_budget_schema") != REGION_BUDGET_SCHEMA
                        or region_temporary_bytes > self.region_temporary_bytes
                        or self.region_executor != "fx")):
                    raise ValueError("remote tensor region temporary profile mismatch")
            async with self.placement_gate:
                with self.manager.lock, self.lock:
                    if op == "open":
                        existing = self.manager.sessions.get(sid)
                        if sid in self.sessions or (
                            existing is not None and existing.state is not SessionState.CLEANED
                        ):
                            raise ValueError("session already open or owned by another protocol")
                    else:
                        record = self.authenticate(request)
                        seq = request.get("sequence")
                        if type(seq) is not int or seq != record.sequence + 1:
                            raise ValueError("request sequence mismatch; no replay")
                        record.sequence = seq
                        request_consumed = True
                    hold = self.manager.admit_request(
                        sid, request.get("epoch"), uuid.uuid4().hex, time.monotonic() + 30,
                        uses_vmu_arena=False,
                    )
                    request_consumed = True
            done = asyncio.get_running_loop().create_future()
            self.owners[hold.request_id] = (hold.lease, done)
            with self._request_observation_lock:
                self.request_phases[hold.request_id] = "waiting"
            if op == "upload":
                # Immutable wire bytes are validated/hashed once per request.
                # These local facts never replace current ownership checks.
                raw, shape, dtype, shared_key = validate_remote_upload(request, self.max_bytes)
                validated_upload = (raw, tuple(shape), dtype, shared_key)
            if "input_override" in request or "input_data" in request:
                from .remote_tensor_groups import parse_observation_input
                observe_input = parse_observation_input(self, request)
            if op in ("materialize", "observe", "observe_many", "phase"):
                if op != "materialize":
                    from .remote_tensor_groups import (
                        certified_observation_inputs, metadata_record, plan_output, region_input_descriptors,
                    )
                with self.manager.lock, self.lock:
                    check_pending()
                    if record.lease is not hold.lease:
                        raise ValueError("remote tensor incarnation changed")
                    output_base = record.versions
                    if op == "materialize":
                        output_plan, output_signature = _materialize_output_metadata(
                            record, request.get("handle"), self.max_bytes)
                        from .remote_tensor_groups import validate_output_metadata
                        validate_output_metadata(self, request, output_plan)
                    else:
                        certified_inputs = certified_observation_inputs(self, record, request)
                        if observe_input is not None:
                            if certified_inputs is None:
                                raise ValueError("observation input requires certified input geometry")
                            observe_input.check_bindings(certified_inputs[2])
                        if certified_inputs is None:
                            output_signature = geometry_signature(record)
                            meta_record = metadata_record(record)
                        else:
                            output_signature = certified_inputs[2]
                            meta_record = None
                if op != "materialize":
                    output_plan = await asyncio.to_thread(
                        plan_output, self, meta_record, request, certified_inputs=certified_inputs,
                    )
                terminal_park_reserved_bytes = output_plan["terminal_bytes"]
                output_lease = await reserve_output(output_plan)
            guard_started_ns = time.perf_counter_ns() if profile is not None else 0
            async with gpu_execution_guard(
                    phase="remote_tensor", timeout_seconds=max(.001, hold.deadline_monotonic - time.monotonic())):
                try:
                    if profile is not None:
                        profile["worker_gpu_guard_wait_ms"] = (
                            time.perf_counter_ns() - guard_started_ns
                        ) / 1e6
                    assert_gpu_completion_known()
                    with self.manager.lock, self.lock:
                        check_pending()
                        if op != "open" and record.lease is not hold.lease:
                            raise ValueError("remote tensor incarnation changed")
                        if output_plan is not None:
                            if certified_inputs is not None:
                                try:
                                    live_region_descriptors = region_input_descriptors(record, output_signature)
                                except KeyError:
                                    raise ValueError("remote tensor output base changed during admission") from None
                                live_signature = live_region_descriptors
                            else:
                                live_signature = geometry_signature(record)
                            if record.versions is not output_base or live_signature != output_signature:
                                raise ValueError("remote tensor output base changed during admission")
                        hold.grant_started()
                    with self._request_observation_lock:
                        self.request_phases[hold.request_id] = "executing"

                    def fence():
                        nonlocal completion_state, work_completion_known
                        if self.device.type == "cuda":
                            torch.cuda.synchronize(self.device)
                        completion_state = "completed"
                        work_completion_known = True

                    placement = None
                    transient_handle = observe_input.handle if observe_input is not None else None
                    if op in ("park", "restore") or (
                        self.residency.has_retained_backing()
                        and op in ("execute", "upload", "materialize", "group", "phase", "observe", "observe_many")
                        and self.residency.needs_restore(record, request, validated_upload=validated_upload,
                                                         transient_input_handle=transient_handle)
                    ):
                        if record.lease is not hold.lease:
                            raise ValueError("remote tensor incarnation changed")
                        async with self.placement_gate:
                            placement_state = "unknown"
                            self._placement_observation = dict(
                                operation=op, session_id=sid, epoch=hold.lease.epoch,
                                request_id=hold.request_id, state="in_flight")
                            try:
                                work_completion_known = False
                                placement = await run_completion_safe(
                                    lambda: self.residency.prepare(record, request, validated_upload=validated_upload,
                                                                   transient_input_handle=transient_handle),
                                    fence,
                                    cuda_device=self.device if self.device.type == "cuda" else None,
                                    dedicated_cuda_executor=True,
                                )
                            finally:
                                try:
                                    assert_gpu_completion_known()
                                except GpuCompletionUnknown:
                                    self._placement_observation = dict(self._placement_observation,
                                                                      state="completion_unknown")
                                else:
                                    self._placement_observation = None
                            placement_state = "completed"
                            completion_state = "completed"
                    with self.manager.request_publication_guard(hold), self.lock:
                        if op not in ("open", "stats", "park", "release"):
                            record.idle = False
                        if op == "open":
                            record = TensorSession(
                                hold.lease, region_temporary_bytes=region_temporary_bytes
                            )
                            commit_state = "unknown"
                            hold.lease.remote_close_auth = (
                                self.worker_epoch, hold.epoch,
                                hashlib.sha256(record.token.encode()).digest()
                            )
                            self.sessions[sid] = record
                            commit_state = "committed"
                            response = outcome(dict(
                                schema=SCHEMA,
                                token=record.token,
                                worker_epoch=self.worker_epoch,
                                execution_device=str(self.device),
                                region_schema=REGION_SCHEMA,
                                observe_schema=OBSERVE_SCHEMA,
                                observe_input_schema=(OBSERVE_INPUT_SCHEMA if self.region_executor == "fx" else None),
                                max_bytes=self.max_bytes,
                                region_budget_schema=REGION_BUDGET_SCHEMA,
                                region_temporary_bytes=record.region_temporary_bytes,
                                renewal_schema=RENEWAL_SCHEMA,
                                close_schema=CLOSE_SCHEMA,
                                phase_retain_schema=PHASE_RETAIN_SCHEMA,
                                lease_timeout_seconds=record.lease.timeout_secs,
                            ))
                            emit_profile()
                            return response
                        if record.lease is not hold.lease:
                            raise ValueError("remote tensor incarnation changed")
                        if op == "stats":
                            response = self.stats()
                            commit_state = "committed"
                            response = outcome(response)
                            emit_profile()
                            return response
                        if op in ("park", "restore"):
                            commit_state = "committed"
                            response = outcome(dict(**placement, **diagnostics()))
                            emit_profile()
                            return response
                        if op == "release":
                            table, versions, removed, response = self.prepare_handle_release(record, request)
                            commit_state = "unknown"
                            self.install_handle_release(record, table, versions, removed)
                            commit_state = "committed"
                            response = outcome(response)
                            emit_profile()
                            return response
                        if op == "attach_shared":
                            prepared_attach = self.prepare_shared_attach(record, request)
                            commit_state = "unknown"
                            response = self.install_shared_attach(record, prepared_attach)
                            commit_state = "committed"
                            response = outcome(response)
                            emit_profile()
                            return response
                        if op == "materialize":
                            if request.get("handle") not in record.handles:
                                raise ValueError("stale or foreign tensor handle")
                            value = record.handles[request["handle"]][1]
                            operation = lambda: _materialized_cpu_snapshot(value)
                            prepared = None
                            allocation_bytes = 0
                        elif op in ("group", "phase", "observe", "observe_many"):
                            from .remote_tensor_groups import prepare_group, prepare_observe_many, validate_phase_request

                            if op == "phase":
                                phase_handle = validate_phase_request(self, record, request)
                            # Placement can replace a TensorImpl. Rebind after
                            # any restore using the current physical tensors.
                            checked_executable = (certified_inputs[0]
                                                  if placement is None and certified_inputs is not None else None)
                            prepared = (prepare_observe_many(
                                            self, record, request, checked_executable=checked_executable)
                                        if op == "observe_many"
                                        else prepare_group(
                                            self, record, request,
                                            checked_executable=checked_executable,
                                            observe_input=observe_input,
                                            observation_geometry=(output_plan["geometry"][0]
                                                                  if op == "observe" else None)))
                            operation = prepared.operation
                            allocation_bytes = prepared.allocation_bytes
                        elif op in ("upload", "execute"):
                            prepared = None  # populated by the joined worker below
                            launch_started = False

                            def operation():
                                nonlocal prepared, launch_started
                                # Eager and grouped preparation both run off-loop.
                                # The started hold protects this record; the GPU
                                # guard excludes other execution/placement changes.
                                prepare_started_ns = time.perf_counter_ns() if profile is not None else 0
                                prepared = (self._prepare(record, request, validated_upload=validated_upload)
                                            if op == "upload" else self._prepare(record, request))
                                if profile is not None:
                                    profile["worker_prepare_ms"] = (
                                        time.perf_counter_ns() - prepare_started_ns
                                    ) / 1e6
                                with device_allocation_preflight(self.device, prepared.allocation_bytes,
                                                                 phase="remote_tensor"):
                                    launch_started = True
                                    launch_started_ns = time.perf_counter_ns() if profile is not None else 0
                                    value = prepared.operation()
                                    if profile is not None:
                                        profile["worker_launch_ms"] = (
                                            time.perf_counter_ns() - launch_started_ns
                                        ) / 1e6
                                    return value

                            allocation_bytes = 0
                        else:
                            raise ValueError("unsupported remote tensor request")

                    reservation = (
                        nullcontext()
                        if op in ("group", "observe", "observe_many", "upload", "execute")
                        else device_allocation_preflight(self.device, allocation_bytes, phase="remote_tensor")
                    )
                    if retain_phase:
                        tensor_operation = operation

                        def compute_and_snapshot():
                            # The new retain contract publishes neither mutations
                            # nor retirement until this combined operation joins.
                            # Keep the entire shadow and snapshot through its fence.
                            private = tensor_operation()
                            value = private.handles[phase_handle][1]
                            check_output_geometry([[value]])
                            snapshot_started_ns = time.perf_counter_ns() if profile is not None else 0
                            snapshot = _materialized_cpu_snapshot(value)
                            if profile is not None:
                                profile["worker_d2h_ms"] = (
                                    time.perf_counter_ns() - snapshot_started_ns
                                ) / 1e6
                            return private, snapshot

                        operation = compute_and_snapshot
                    elif op in ("observe", "observe_many"):
                        tensor_operation = operation

                        def compute_and_snapshot():
                            # These routes publish no tensor handles. Same-stream
                            # compute and D2H can share one terminal join; geometry
                            # validation does not require device completion.
                            private = tensor_operation()
                            rows = (private if prepared.observation_rows else
                                    [[private.handles[h][1] for h in request["region"]["exports"]]])
                            payload_bytes = sum(value.numel() * value.element_size()
                                                for row in rows for value in row)
                            hint = request.get("materialize_bytes")
                            if (type(hint) is not int or hint != payload_bytes
                                    or not 0 < payload_bytes <= self.max_bytes):
                                raise ValueError("region observation size mismatch")
                            check_output_geometry(rows)
                            snapshot_started_ns = time.perf_counter_ns() if profile is not None else 0
                            snapshot, descriptions = _pack_cpu_snapshots(rows)
                            if profile is not None:
                                profile["worker_d2h_ms"] = (
                                    time.perf_counter_ns() - snapshot_started_ns
                                ) / 1e6
                            # Keep GPU candidates in the outcome until the fence.
                            # Unknown completion quarantines this entire outcome;
                            # failed packing retains candidates in error frames.
                            return private, snapshot, descriptions

                        operation = compute_and_snapshot

                    def join():
                        nonlocal work_completion_known
                        # Metadata/preflight refusal issued no tensor work. Keep
                        # its old not-launched outcome and avoid a new CUDA fence.
                        if op not in ("upload", "execute") or launch_started:
                            fence()
                        else:
                            work_completion_known = True  # eager preparation/preflight refused

                    with reservation:
                        operation_started_ns = time.perf_counter_ns() if profile is not None else 0
                        work_completion_known = False
                        candidate = await run_completion_safe(
                            operation, join, cuda_device=self.device if self.device.type == "cuda" else None,
                            cpu_default_is_immutable=True, dedicated_cuda_executor=True,
                        )
                        if profile is not None:
                            profile["worker_operation_ms"] = (
                                time.perf_counter_ns() - operation_started_ns
                            ) / 1e6
                            if op in ("group", "observe", "observe_many", "phase") and prepared.operation_profile is not None:
                                profile.update(prepared.operation_profile)
                        completion_state = "completed"
                        if retain_phase:
                            from .remote_tensor_groups import prepare_group_publication

                            candidate, snapshot = candidate
                            with self.manager.request_publication_guard(hold), self.lock:
                                if record.versions is not prepared.expected_versions:
                                    raise ValueError("tensor publication base changed during execution")
                                retire = request.get("retire_outputs", False)
                                publication = prepare_group_publication(
                                    self, record, candidate, retire_outputs=retire,
                                )
                                publication.response.update(
                                    phase_retain_schema=PHASE_RETAIN_SCHEMA,
                                    terminal_placement="retain", retire_outputs=retire,
                                    retired_outputs=([h for node in request["nodes"] for h in node["outputs"]]
                                                     if retire else []),
                                    shape=list(snapshot.shape), dtype=str(snapshot.dtype),
                                    data=_materialized_wire_data(snapshot),
                                    placement=dict(phase="retained", moved_storages=[], failed_storages=[]),
                                )
                                if retire:
                                    # A completed thread Future/_Outcome may retain
                                    # this shadow after the awaiting task returns.
                                    # Remove its private bindings in place after the
                                    # fence, rather than relying on future/closure GC.
                                    # The already-built publication owns every original
                                    # survivor; failure here remains uncommitted.
                                    candidate.transaction_workspace.retire(
                                        publication.response["retired_outputs"]
                                    )
                                commit_state = "unknown"
                                response = install_publication(self, record, publication)
                                commit_state = "committed"
                                response = outcome(response)
                                response["_remote_tensor_output_lease"] = output_lease
                                output_transferred = True
                                emit_profile(response_bytes=output_plan["payload_bytes"])
                                return response
                    if op == "observe":
                        candidate, snapshot, packed_descriptions = candidate
                        names = request["region"]["exports"]
                        descriptions = dict(zip(names, packed_descriptions[0]))
                        payload_bytes = output_plan["payload_bytes"]
                        with self.manager.request_publication_guard(hold), self.lock:
                            if record.versions is not prepared.expected_versions:
                                raise ValueError("region base changed before observation")
                            response = dict(region_schema=REGION_SCHEMA, observe_schema=OBSERVE_SCHEMA,
                                            observations=descriptions, data=_materialized_wire_data(snapshot))
                            if observe_input is not None:
                                response["observe_input_schema"] = OBSERVE_INPUT_SCHEMA
                            key = prepared.region_plan_key or getattr(candidate, "group_region_plan_key", None)
                            if key is not None:
                                response["region_plan_key"] = key
                            commit_state = "committed"
                            response = outcome(response)
                            response["_remote_tensor_output_lease"] = output_lease
                            output_transferred = True
                            emit_profile(response_bytes=payload_bytes)
                            return response
                    if op == "observe_many":
                        candidate, snapshot, descriptions = candidate
                        payload_bytes = output_plan["payload_bytes"]
                        with self.manager.request_publication_guard(hold), self.lock:
                            if record.versions is not prepared.expected_versions:
                                raise ValueError("region base changed before observation")
                            response = dict(
                                region_schema=REGION_SCHEMA,
                                observe_schema=OBSERVE_SCHEMA,
                                invocation_observations=descriptions,
                                data=_materialized_wire_data(snapshot),
                                region_plan_key=prepared.region_plan_key,
                            )
                            commit_state = "committed"
                            response = outcome(response)
                            response["_remote_tensor_output_lease"] = output_lease
                            output_transferred = True
                            emit_profile(response_bytes=payload_bytes)
                            return response
                    if op == "phase":
                        # Capacity was admitted from the prospective meta union
                        # before launch. Verify actual retained backing before any
                        # publication or transfer; never wait with a private shadow.
                        check_output_geometry([[candidate.handles[phase_handle][1]]])
                        terminal_bytes = sum(
                            self.residency.terminal_park_plan(
                                record, handles=candidate.handles
                            ).values()
                        )
                        if terminal_bytes > terminal_park_reserved_bytes:
                            raise RuntimeError("terminal park exceeded its admitted host bound")
                    with self.manager.request_publication_guard(hold), self.lock:
                        if op == "materialize":
                            check_output_geometry([[candidate]])
                            response = dict(
                                shape=list(candidate.shape),
                                dtype=str(candidate.dtype),
                                data=_materialized_wire_data(candidate),
                            )
                            commit_state = "committed"
                            response = outcome(response)
                            # Private ownership handoff: dispatcher removes this before
                            # serialization and releases only after delivery/abandonment.
                            # Direct callers own this lease with the returned response;
                            # explicit release or response collection retires its charge.
                            response["_remote_tensor_output_lease"] = output_lease
                            output_transferred = True
                            emit_profile(response_bytes=len(response["data"]))
                            return response
                        if op in ("group", "phase"):
                            from .remote_tensor_groups import prepare_group_publication

                            if record.versions is not prepared.expected_versions:
                                raise ValueError("tensor publication base changed during execution")
                            publication = prepare_group_publication(self, record, candidate)
                        else:
                            publication = prepare_publication(self, record, prepared, candidate)
                        # All bindings/descriptors are built before the shared live
                        # installation boundary. Failure during installation remains
                        # conservatively unknown, never a rollback acknowledgement.
                        commit_state = "unknown"
                        response = install_publication(self, record, publication)
                        commit_state = "committed"
                        if op == "phase":
                            phase_response = response
                        elif op != "group":
                            response.update(diagnostics())
                        if op != "phase":
                            response = outcome(response)
                            emit_profile()
                            return response

                    # One worker-owned phase retains GPU exclusion through output
                    # capture and terminal placement. Socket serialization/delivery
                    # starts only after this scope returns and never holds the guard.
                    if op == "phase":
                        with self.lock:
                            if record.lease is not hold.lease or phase_handle not in record.handles:
                                raise ValueError("phase output ownership changed after publication")
                            value = record.handles[phase_handle][1]
                        d2h_started_ns = time.perf_counter_ns() if profile is not None else 0
                        work_completion_known = False
                        candidate = await run_completion_safe(
                            lambda: _materialized_cpu_snapshot(value), fence,
                            cuda_device=self.device if self.device.type == "cuda" else None,
                            cpu_default_is_immutable=True, dedicated_cuda_executor=True,
                        )
                        if profile is not None:
                            profile["worker_d2h_ms"] = (
                                time.perf_counter_ns() - d2h_started_ns
                            ) / 1e6
                        completion_state = "completed"
                        async with self.placement_gate:
                            placement_state = "unknown"
                            self._placement_observation = dict(
                                operation="phase", session_id=sid, epoch=hold.lease.epoch,
                                request_id=hold.request_id, state="in_flight",
                            )
                            park_started_ns = time.perf_counter_ns() if profile is not None else 0
                            reserved_states = self.residency.terminal_park_reservation(
                                record, terminal_park_reserved_bytes
                            )
                            try:
                                work_completion_known = False
                                placement = await run_completion_safe(
                                    lambda: self.residency.prepare(
                                        record, {"op": "park"},
                                        reserved_state_ids=reserved_states,
                                        reservation_lease=output_lease,
                                    ),
                                    fence,
                                    cuda_device=self.device if self.device.type == "cuda" else None,
                                    dedicated_cuda_executor=True,
                                )
                            finally:
                                try:
                                    assert_gpu_completion_known()
                                except GpuCompletionUnknown:
                                    self._placement_observation = dict(
                                        self._placement_observation, state="completion_unknown")
                                else:
                                    self._placement_observation = None
                            placement_state = "completed"
                            if profile is not None:
                                profile["worker_park_ms"] = (
                                    time.perf_counter_ns() - park_started_ns
                                ) / 1e6
                        with self.manager.request_publication_guard(hold), self.lock:
                            if record.lease is not hold.lease:
                                raise ValueError("remote tensor incarnation changed")
                            phase_response.update(
                                shape=list(candidate.shape),
                                dtype=str(candidate.dtype),
                                data=_materialized_wire_data(candidate),
                                placement=placement,
                            )
                            response = outcome(phase_response)
                            response["_remote_tensor_output_lease"] = output_lease
                            output_transferred = True
                            emit_profile(response_bytes=len(response["data"]))
                            return response
                finally:
                    terminal_error = sys.exception()
                    if not work_completion_known and terminal_error is not None:
                        # The helper can explicitly prove failure before any
                        # submission (thread-state capture), as well as joins.
                        work_completion_known = release_completed_error_frames(terminal_error)
                    if terminal_error is not None and not completion_cleanup_allowed(terminal_error):
                        try:
                            assert_gpu_completion_known()
                        except GpuCompletionUnknown:
                            pass
                        else:
                            # A wrapped unknown raised during publication is
                            # still an unknown, even after a successful outer
                            # fence. Preserve accounting as well as references.
                            mark_gpu_completion_unknown(
                                terminal_error,
                                owners=(self, hold, record, prepared, publication,
                                        candidate, snapshot, operation, output_lease),
                            )
                    if work_completion_known and completion_cleanup_allowed(terminal_error):
                        if terminal_error is not None:
                            release_completed_error_frames(terminal_error, completion_proven=True)
                        _retire_completed_private(
                            prepared, record, candidate, op=op,
                            failed=terminal_error is not None, retain_phase=retain_phase,
                        )
                        if terminal_error is not None:
                            output_transferred = False
                        # Tracebacks retain this active frame and its cells;
                        # traceback.clear_frames cannot clear an executing frame.
                        candidate = prepared = publication = None
                        operation = tensor_operation = compute_and_snapshot = None
                        value = snapshot = record = None
                        prepared_attach = table = None
                        phase_response = None
                        # The returned response owns its CPU payload/lease. A
                        # duplicate local is unnecessary after that handoff.
                        response = None
                        output_base = None
                    terminal_error = None
        except Exception as error:
            from .remote_tensor_residency import PlacementRefused

            # run_completion_safe joins failed launches too. A poisoned fence
            # is separate from whether a value publication happened.
            worker_health = "usable"
            try:
                assert_gpu_completion_known()
            except GpuCompletionUnknown:
                worker_health = "restart_required"
                completion_state = "unknown"
            if isinstance(error, GpuCompletionUnknown):
                worker_health = "restart_required"
                completion_state = "unknown"
            if isinstance(error, PlacementRefused) and completion_state == "completed":
                # Earlier restores may remain resident; the refused entry is
                # still authoritative on host. No value operation was launched.
                placement_state = "partial"
            message = str(error)
            release_completed_error_frames(error)
            refusal = dict(error=message, error_type=type(error).__name__)
            if op in ("group", "phase", "observe", "observe_many"):
                if commit_state != "unknown":
                    refusal["group_committed"] = commit_state == "committed"
            return outcome(refusal, failed=True, worker_health=worker_health)
        finally:
            # Keep the existing quarantine tuple shape for exact-hold recovery;
            # its candidate slot owns the pending output charge as well as data.
            quarantine_candidate = (candidate, output_lease) if output_lease is not None else candidate
            quarantined = hold is not None and quarantine_if_completion_unknown((self, hold, quarantine_candidate))
            if not quarantined and work_completion_known:
                # Admission/guard-wait cancellation submitted no tensor work,
                # but its traceback can still capture the authenticated record.
                record = None
            if hold is not None and not quarantined:
                hold.release()
            if output_lease is not None and not output_transferred and not quarantined:
                output_lease.release()
            if done is not None:
                self.owners.pop(hold.request_id, None)
                with self._request_observation_lock:
                    self.request_phases.pop(hold.request_id, None)
                if not done.done():
                    done.set_result(None)
