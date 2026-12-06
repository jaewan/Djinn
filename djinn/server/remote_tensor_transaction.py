"""Prepared remote operations and publication candidates, not storage owners.

The runtime/session tables remain authoritative. These objects keep private
staging alive until the existing joined launch and exact publication boundary.
Groups use the same output binding against a private shadow table.
"""

from dataclasses import dataclass, field
from typing import Callable, Any
import uuid

from djinn.core.remote_tensor_contract import encode_tree


@dataclass(frozen=True)
class StaticTensorMetadata:
    function: Callable
    output_bytes: int
    output_handles: int


@dataclass
class PreparedTensorOperation:
    operation: Callable[[], Any]
    staged: dict
    versions: dict
    allocation_bytes: int
    expected_versions: dict
    write_set: frozenset = field(default_factory=frozenset)
    upload_storage: str | None = None
    shared_get: Callable = field(default=lambda: None)
    static_metadata: StaticTensorMetadata | None = None
    expected_revision: int | None = None


@dataclass
class TensorPublication:
    handles: dict
    versions: dict
    response: dict
    shared: tuple | None = None
    private_delta: object | None = None


@dataclass
class PreparedTensorGroup:
    operation: Callable[[], Any]
    expected_versions: dict
    allocation_bytes: int = 0  # each node reserves its own allocation bound
    operation_profile: dict | None = None
    region_plan_key: str | None = None
    # An alias to the shadow already owned by operation's closure, so a joined
    # abort can drop unpublished bindings even when operation did not return.
    private_record: object | None = None
    observation_rows: bool = False


@dataclass(frozen=True)
class PrivateBindingDelta:
    revision: int
    bindings: dict
    versions: dict


class TransactionWorkspace:
    """Derived request-local indexes over the existing private shadow tables.

    Memberships contain handles and numeric identities, never tensor/storage
    representatives. The shadow table owns tensors; original live state remains
    independently owned until final publication. No index survives this request.
    """

    def __init__(self, record):
        self.handles = record.handles
        self.versions = record.versions
        self.original_handles = record.group_original_handles
        self.original_backing = record.group_original
        self.original_bytes = sum(self.original_backing.values())
        self.logical = {}
        self.physical = {}
        self.objects = {}
        self.geometry = {}
        self.extra_bytes = 0
        self.private_object_count = 0
        self.revision = 0
        self.failed = False
        for handle, entry in self.handles.items():
            self._add(handle, entry)

    @property
    def owned_handles(self):
        # Original public handles retain independent ownership, including two
        # shared uploads that happen to refer to the same exact tensor object.
        return len(self.original_handles) + self.private_object_count

    def _add(self, handle, entry):
        sid, tensor = entry
        storage = tensor.untyped_storage()
        token, size, obj = storage._cdata, storage.nbytes(), id(tensor)
        self.geometry[handle] = (sid, token, obj, size)
        self.logical.setdefault(sid, {})[handle] = None
        physical = self.physical.get(token)
        if physical is None:
            physical = self.physical[token] = {}
            if token not in self.original_backing:
                self.extra_bytes += size
        physical[handle] = None
        members = self.objects.setdefault(obj, [0, {}])
        was_private = not members[0] and bool(members[1])
        members[0] += handle in self.original_handles
        members[1][handle] = None
        self.private_object_count += (not members[0] and bool(members[1])) - was_private

    def _remove(self, handle):
        sid, token, obj, size = self.geometry.pop(handle)
        members = self.logical[sid]
        del members[handle]
        if not members:
            del self.logical[sid]
        physical = self.physical[token]
        del physical[handle]
        if not physical:
            del self.physical[token]
            if token not in self.original_backing:
                self.extra_bytes -= size
        members = self.objects[obj]
        was_private = not members[0] and bool(members[1])
        members[0] -= handle in self.original_handles
        del members[1][handle]
        self.private_object_count += (not members[0] and bool(members[1])) - was_private
        if not members[1]:
            del self.objects[obj]
        return sid

    def check(self, revision):
        if self.failed or revision != self.revision:
            raise ValueError("stale or failed private tensor transaction")

    def storage_for(self, token):
        members = self.physical.get(token)
        return self.geometry[next(iter(members))][0] if members else None

    def write_storages(self, token):
        return {self.geometry[h][0] for h in self.physical.get(token, ())}

    def apply(self, delta, *, retire=()):
        self.check(delta.revision)
        if any(h in self.original_handles for h in retire):
            raise ValueError("cannot retire an original transaction handle")
        # A partial Python failure invalidates this whole private workspace.
        # The caller aborts and joins/quarantines all launched work; no live
        # authority is changed, and execution/certification must not continue.
        self.failed = True
        for handle, entry in delta.bindings.items():
            if handle in self.handles:
                self._remove(handle)
            self.handles[handle] = entry
            self._add(handle, entry)
        self.versions.update(delta.versions)
        for handle in retire:
            sid = self._remove(handle)
            del self.handles[handle]
            if sid not in self.logical:
                self.versions.pop(sid, None)
        self.revision += 1
        self.failed = False

    def retire(self, handles):
        if handles:
            self.apply(PrivateBindingDelta(self.revision, {}, {}), retire=handles)


def prepare_publication(runtime, record, prepared, result, *, output_names=None):
    """Build one binding delta; materialize tables only at live boundaries."""
    if record.versions is not prepared.expected_versions:
        raise ValueError("tensor publication base changed during execution")
    workspace = getattr(record, "transaction_workspace", None)
    if workspace is not None:
        workspace.check(prepared.expected_revision)
        table = None
        versions = record.versions
        version_changes = {sid: versions[sid] + 1 for sid in prepared.write_set}
        by_storage = {t.untyped_storage()._cdata: sid for sid, t in prepared.staged.values()}
        by_object = {}  # symbolic group outputs always have explicit names
        if output_names is None:
            raise ValueError("private publication requires explicit output bindings")
    else:
        table = dict(record.handles)
        table.update(prepared.staged)
        versions = prepared.versions
        version_changes = versions
        by_storage = {t.untyped_storage()._cdata: sid for sid, t in table.values()}
        by_object = {id(t): handle for handle, (_, t) in table.items()}
    changes = dict(prepared.staged)
    names = iter(output_names) if output_names is not None else None
    count = 0

    def bind(t):
        nonlocal count
        token = t.untyped_storage()._cdata
        storage = prepared.upload_storage or by_storage.get(token)
        if storage is None and workspace is not None:
            storage = workspace.storage_for(token)
        if storage is None:
            storage = "private:" + uuid.uuid4().hex
        by_storage[token] = storage
        if storage not in versions:
            version_changes.setdefault(storage, 0)
        if names is None:
            handle = (by_object.get(id(t)) if prepared.upload_storage is None else None) or uuid.uuid4().hex
        else:
            try:
                handle = next(names)
            except StopIteration:
                raise ValueError("group output count mismatch") from None
        count += 1
        changes[handle] = (storage, t)
        if table is not None:
            table[handle] = (storage, t)
        by_object[id(t)] = handle
        return runtime.descriptor(handle, (storage, t), versions) if names is None else handle

    encoded = encode_tree(result, bind)
    if output_names is not None and count != len(output_names):
        raise ValueError("group output count mismatch")
    delta = (PrivateBindingDelta(prepared.expected_revision, changes, version_changes)
             if workspace is not None else None)
    return TensorPublication(record.handles if table is None else table, versions,
                             dict(result=encoded, versions=versions), prepared.shared_get(), delta)


def install_publication(runtime, record, publication):
    """Install a built candidate under caller-owned publication exclusion.

    Live callers hold the exact SessionManager publication guard and runtime
    lock after completion. Group callers own only their private shadow record.
    """
    if publication.private_delta is not None:
        if publication.shared is not None:
            raise ValueError("private publication cannot install shared ownership")
        record.transaction_workspace.apply(publication.private_delta)
        return publication.response
    if publication.shared is not None:
        key, value = publication.shared
        with runtime.shared_owner_publication(record, key, value) as capability:
            publication.response["shared_capability"] = capability
            record.handles = publication.handles
            record.versions = publication.versions
            return publication.response
    record.handles = publication.handles
    record.versions = publication.versions
    return publication.response
