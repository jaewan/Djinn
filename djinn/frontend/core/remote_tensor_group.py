"""Bounded metadata capture for the existing eager remote operator contract."""

import asyncio
import threading
import uuid

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import return_and_correct_aliasing
from djinn.core.remote_tensor_contract import (
    ALLOWED, MAX_GROUP_OPS, MAX_REGION_OPS, SUPPORTED_DTYPES, PHASE_RETAIN_SCHEMA,
    dtype_from_name, encode_tree, decode_tree, normalize_remote_operator_call,
)
from .operator_identity import identity_from_callable
from .remote_tensor_v2 import RemoteTensorV2, RemoteTensorV2Error, _schema_argument_values


def _owner():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), task


class RemoteTensorGroup:
    def __init__(self, session, phase_output=None, *, capture_only=False,
                 max_ops=MAX_GROUP_OPS, terminal_placement="park", retire_outputs=False):
        if type(max_ops) is not int or not 1 <= max_ops <= MAX_REGION_OPS:
            raise ValueError("invalid capture operation bound")
        self.session = session
        self.phase_output = phase_output
        self.terminal_placement = terminal_placement
        self.retire_outputs = retire_outputs
        self.materialized = None
        self.placement = None
        self.nodes = []
        self.values = {}
        self.backings = {}
        self.logical = {}
        self.wrappers = []
        self.failed = False
        self.owner = None
        self.capture_only = capture_only
        self.max_ops = max_ops

    def __enter__(self):
        s = self.session
        s._lock.acquire()
        try:
            if s._group is not None:
                s._group.failed = True
            if (self.owner is not None or s._group is not None or s._closed or s._ambiguous
                    or s._disposal_state != "OPEN"):
                raise RemoteTensorV2Error("group requires an open, unambiguous session; nesting unsupported")
            if self.phase_output is not None:
                s._check_phase_support(self.terminal_placement, self.retire_outputs)
            if self.phase_output is not None and (
                not isinstance(self.phase_output, RemoteTensorV2)
                or self.phase_output.runtime_id != s.runtime_id
                or self.phase_output.handle_id not in s._views
            ):
                raise RemoteTensorV2Error("phase output requires one live owned remote tensor")
            self.saved_views = dict(s._views)
            self.saved_versions = dict(s._versions)
            self.owner = _owner()
            s._group = self
            return self
        except BaseException:
            s._lock.release()
            raise

    def _tensor(self, handle):
        if handle not in self.values:
            info = self.session._views[handle]
            sid = info["storage_id"]
            if sid not in self.backings:
                dtype = dtype_from_name(info["dtype"])
                if info["storage_bytes"] % dtype.itemsize:
                    raise RemoteTensorV2Error("invalid typed storage geometry")
                flat = torch.empty(
                    info["storage_bytes"] // dtype.itemsize,
                    device="meta", dtype=dtype,
                )
                self.backings[sid] = flat
                self.logical[flat.untyped_storage()._cdata] = sid
            self.values[handle] = self.backings[sid].as_strided(info["shape"], info["stride"], info["storage_offset"])
        return self.values[handle]

    def record(self, func, args, kwargs):
        try:
            return self._record(func, args, kwargs)
        except BaseException:
            self.failed = True
            raise

    def _record(self, func, args, kwargs):
        s = self.session
        if self.owner != _owner():
            raise RemoteTensorV2Error("operator group belongs to another task")
        if self.failed:
            raise RemoteTensorV2Error("operator group already failed")
        identity = identity_from_callable(func)
        name = f"{identity.namespace}.{identity.name}.{identity.overload}" if identity else ""
        if name not in ALLOWED or len(self.nodes) >= self.max_ops:
            raise RemoteTensorV2Error("unsupported or oversized operator group")

        def handle(t):
            if (
                not isinstance(t, RemoteTensorV2)
                or t.runtime_id != s.runtime_id
                or t.requires_grad
                or t.handle_id not in s._views
            ):
                raise RemoteTensorV2Error("group requires owned no-grad remote handles")
            return t.handle_id

        encoded_args = encode_tree(args, handle)
        encoded_kwargs = encode_tree(dict(kwargs), handle)
        func, encoded_args, encoded_kwargs = normalize_remote_operator_call(
            identity.to_dict(), encoded_args, encoded_kwargs)
        concrete_args = decode_tree(encoded_args, self._tensor, device="meta")
        concrete_kwargs = decode_tree(encoded_kwargs, self._tensor, device="meta")
        writes = set()
        for argument, value in _schema_argument_values(func._schema, concrete_args, concrete_kwargs):
            if argument.alias_info is not None and argument.alias_info.is_write:
                for t in pytree.tree_leaves(value):
                    if torch.is_tensor(t):
                        writes.add(self.logical[t.untyped_storage()._cdata])
        if any(sid.startswith("shared:") for sid in writes):
            raise RemoteTensorV2Error("immutable shared tensor cannot be mutated")
        # Admitted ATen operators can change metadata only on tensor objects
        # supplied as arguments (including keyword/out arguments). Distinct views
        # have independent geometry; exact-object aliases are deduplicated here.
        # Inspecting every earlier symbolic result makes capture quadratic.
        inputs = {id(t): t for t in pytree.tree_leaves((concrete_args, concrete_kwargs))
                  if torch.is_tensor(t)}
        before = {key: (tuple(t.shape), tuple(t.stride()), t.storage_offset())
                  for key, t in inputs.items()}
        result = func(*concrete_args, **concrete_kwargs)
        if any(before[key] != (tuple(t.shape), tuple(t.stride()), t.storage_offset())
               for key, t in inputs.items()):
            raise RemoteTensorV2Error("group metadata mutation/resize unsupported")
        for sid in writes:
            s._versions[sid] += 1
        outputs = []

        def wrap(t):
            if (t.device.type != "meta" or str(t.dtype) not in SUPPORTED_DTYPES
                    or t.layout != torch.strided or not t.numel()):
                raise RemoteTensorV2Error("unsupported group output")
            token = t.untyped_storage()._cdata
            sid = self.logical.setdefault(token, "pending:" + uuid.uuid4().hex)
            s._versions.setdefault(sid, 0)
            h = "group:" + uuid.uuid4().hex
            outputs.append(h)
            self.values[h] = t
            s._views[h] = dict(
                handle=h,
                storage_id=sid,
                shape=list(t.shape),
                stride=list(t.stride()),
                storage_offset=t.storage_offset(),
                storage_bytes=t.untyped_storage().nbytes(),
                dtype=str(t.dtype),
            )
            value = RemoteTensorV2._from_handle(s, h, sid)
            self.wrappers.append(value)
            return value

        wrapped = pytree.tree_map_only(torch.Tensor, wrap, result)
        self.nodes.append(dict(operator=identity.to_dict(), args=encoded_args, kwargs=encoded_kwargs, outputs=outputs))
        return return_and_correct_aliasing(func, args, dict(kwargs), wrapped)

    def __exit__(self, exc_type, exc, tb):
        s = self.session
        try:
            s._group = None
            if s._disposal_state != "OPEN":
                # Local disposal invalidates every wrapper, even when it happens
                # during capture. Never resurrect saved bindings or submit the
                # pending transaction while unwinding this context.
                if exc_type is not None:
                    return False
                raise RemoteTensorV2Error("operator group aborted after session disposal")
            # Capture predicts versions on the local symbolic storage map. Save
            # those values before restoring the original public handle table.
            predicted_original_versions = None
            if self.phase_output is not None and self.retire_outputs:
                original_storages = {info["storage_id"] for info in self.saved_views.values()}
                predicted_original_versions = {
                    sid: s._versions[sid] for sid in original_storages
                }
            s._views = self.saved_views
            s._versions = self.saved_versions
            if exc_type is not None:
                return False
            if self.failed:
                raise RemoteTensorV2Error("operator group aborted after capture failure")
            if self.capture_only:
                return False
            if not self.nodes:
                if self.phase_output is not None:
                    raise RemoteTensorV2Error("phase requires at least one captured operator")
                return False
            fields = dict(nodes=self.nodes, expected_versions=self.saved_versions)
            operation = "group"
            if self.phase_output is not None:
                operation = "phase"
                fields.update(materialize_handle=self.phase_output.handle_id,
                              materialize_bytes=(self.phase_output.numel()
                                                 * self.phase_output.element_size()),
                              terminal_placement=self.terminal_placement)
                if self.terminal_placement == "retain":
                    fields.update(phase_retain_schema=PHASE_RETAIN_SCHEMA,
                                  retire_outputs=self.retire_outputs)
            reply = s._call(operation, **fields)
            try:
                if reply.get("group_committed") is not True:
                    raise ValueError("missing group commit acknowledgement")
                bindings = reply["bindings"]
                retired = self.phase_output is not None and self.retire_outputs
                if self.phase_output is not None and self.terminal_placement == "retain":
                    expected_retired = ([handle for node in self.nodes for handle in node["outputs"]]
                                        if retired else [])
                    if (type(reply.get("retired_outputs")) is not list
                            or reply["retired_outputs"] != expected_retired):
                        raise ValueError("invalid phase output retirement acknowledgement")
                if type(bindings) is not dict or set(bindings) != (
                    set() if retired else {w.handle_id for w in self.wrappers}
                ):
                    raise ValueError("incomplete group bindings")
                if retired:
                    versions = reply.get("versions")
                    if (type(versions) is not dict
                            or versions != predicted_original_versions
                            or any(type(version) is not int for version in versions.values())):
                        raise ValueError("invalid retired phase version acknowledgement")
                next_views = dict(self.saved_views)
                next_versions = dict(self.saved_versions)
                next_versions.update(reply["versions"])
                wrapper_updates = []
                for w in (() if retired else self.wrappers):
                    info = bindings[w.handle_id]
                    if (
                        tuple(info["shape"]) != tuple(w.shape)
                        or tuple(info["stride"]) != tuple(w.stride())
                        or info["storage_offset"] != w.storage_offset()
                        or info["dtype"] != str(w.dtype)
                    ):
                        raise ValueError("group output metadata mismatch")
                    wrapper_updates.append((w, info["handle"], info["storage_id"]))
                    next_views[info["handle"]] = info
                materialized = None
                placement = None
                if self.phase_output is not None:
                    expected = self.saved_views[self.phase_output.handle_id]
                    if (tuple(reply["shape"]) != tuple(expected["shape"])
                            or reply["dtype"] != expected["dtype"]):
                        raise ValueError("phase output metadata mismatch")
                    from .owned_output import owned_cpu_tensor
                    materialized = owned_cpu_tensor(
                        reply["data"], dtype_from_name(reply["dtype"]), reply["shape"]
                    )
                    placement = reply["placement"]
                    expected_phase = ("retained" if self.terminal_placement == "retain"
                                      else "idle")
                    if (placement.get("phase") != expected_phase
                            or placement.get("failed_storages")):
                        raise ValueError(
                            f"phase did not complete terminal placement: {placement}"
                        )
                # Prepare every map allocation and owned output before changing
                # local bindings. A malformed committed reply fences the client
                # with saved metadata intact; remote work is never rolled back.
                # Retired wrappers receive no update, even when their tensor
                # objects alias an original handle.
                for w, handle, storage_id in wrapper_updates:
                    w.handle_id = handle
                    w.storage_id = storage_id
                s._views = next_views
                s._versions = next_versions
                self.materialized = materialized
                self.placement = placement
            except BaseException:
                s._ambiguous = True
                raise
            return False
        finally:
            s._lock.release()
