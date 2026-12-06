"""Reusable client capture for bounded functional groups with selected roots.

Capture runs reviewed client Python once; invocation rebinds its tensor IR.
Worker metadata reuse is transparent; observe returns owned snapshots. Neither
path replays arbitrary Python or introduces another persistent state owner.
"""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from djinn.core.remote_tensor_contract import (
    encode_tree, decode_tree, dtype_from_name, MAX_REGION_OPS,
    MAX_REGION_INVOCATIONS,
    normalize_remote_group_nodes, REMOTE_CALL_POLICY,
)
from djinn.core.remote_tensor_region import REGION_SCHEMA, OBSERVE_SCHEMA, OBSERVE_INPUT_SCHEMA, framework_abi_version, input_signature, rewrite_references as _rewrite
from .remote_tensor_group import RemoteTensorGroup
from .remote_tensor_v2 import RemoteTensorV2, RemoteTensorV2Error


def _inputs(session, values):
    if not values:
        raise RemoteTensorV2Error("region requires explicit managed inputs")
    handles = []
    for value in values:
        if (not isinstance(value, RemoteTensorV2) or value.runtime_id != session.runtime_id
                or value.handle_id not in session._views or value.requires_grad):
            raise RemoteTensorV2Error("region requires live owned no-grad inputs")
        handles.append(value.handle_id)
    return handles, input_signature([session._views[h] for h in handles])


def _object_signature(values):
    identities = {}
    return [identities.setdefault(id(value), len(identities)) for value in values]


@dataclass(frozen=True)
class RemoteTensorPlan:
    """An immutable address-independent description, not a lifetime owner."""
    _serialized: str

    @cached_property
    def _spec(self):
        """Parsed immutable IR; contains no tensor, handle or session owner."""
        spec = json.loads(self._serialized)
        policy = spec.get("call_policy")
        if policy is not None and policy != REMOTE_CALL_POLICY:
            raise RemoteTensorV2Error("region call policy mismatch")
        # Old saved cold IR is syntax-normalized before any use. Worker keys
        # remain opaque; their policy is independently checked by the worker.
        spec["nodes"] = normalize_remote_group_nodes(spec["nodes"])
        spec["call_policy"] = REMOTE_CALL_POLICY
        return spec

    @cached_property
    def _local_plan_key(self):
        return hashlib.sha256(self._serialized.encode()).hexdigest()

    @cached_property
    def _exports(self):
        """One canonical wire order, independent of the client's result tree."""
        exports = self._spec["exports"]
        order = self._spec.get("export_order")
        if (type(exports) is not dict or type(order) is not list
                or any(type(handle) is not str for handle in order)
                or order != sorted(exports)):
            raise RemoteTensorV2Error("invalid canonical region export order")
        return tuple((handle, exports[handle]) for handle in order)

    @classmethod
    def capture(cls, session, function, *inputs):
        with session._lock:
            if session.region_schema != REGION_SCHEMA:
                raise RemoteTensorV2Error("worker does not support managed regions")
            handles, guards = _inputs(session, inputs)
            # Repeated handle inputs intentionally bind one logical reference.
            names = {}
            for i, h in enumerate(handles):
                names.setdefault(h, f"input:{i}")
            with RemoteTensorGroup(
                    session, capture_only=True, max_ops=MAX_REGION_OPS) as group:
                class RegionFactoryMode(TorchDispatchMode):
                    factories = frozenset((
                        "aten.arange.start", "aten.full.default",
                    ))

                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        name = str(func)
                        if name in self.factories:
                            return group.record(func, args, kwargs or {})
                        return func(*args, **(kwargs or {}))

                with RegionFactoryMode():
                    result = function(*inputs)

                def output(value):
                    if (not isinstance(value, RemoteTensorV2)
                            or value.runtime_id != session.runtime_id
                            or value.handle_id not in session._views):
                        raise RemoteTensorV2Error("region output is not a live owned tensor")
                    return value.handle_id

                tree = encode_tree(result, output)
                descriptors = dict(session._views)
            if not group.nodes:
                raise RemoteTensorV2Error("region requires captured operations")
            nodes = []

            def reference(h):
                if h not in names:
                    raise RemoteTensorV2Error("region used an undeclared managed input")
                return names[h]

            for i, node in enumerate(group.nodes):
                args = _rewrite(node["args"], reference)
                kwargs = _rewrite(node["kwargs"], reference)
                for j, h in enumerate(node["outputs"]):
                    names[h] = f"group:{i}:{j}"
                nodes.append(dict(operator=node["operator"], args=args, kwargs=kwargs,
                                  outputs=[names[h] for h in node["outputs"]]))
            exports = {}

            def export(h):
                name = reference(h)
                info = descriptors[h]
                exports[name] = {
                    k: info[k] for k in (
                        "shape", "stride", "storage_offset", "storage_bytes", "dtype"
                    )
                }
                return name

            tree = _rewrite(tree, export)
            inverse = {name: h for h, name in names.items()}
            export_order = sorted(exports)
            # Preserve observable dictionary order in the client result tree.
            # Wire exports and the worker's executable key are canonicalized
            # separately; this local fingerprint covers the exact ordered plan.
            return cls(json.dumps(dict(
                nodes=nodes, inputs=[names[h] for h in handles], guards=guards,
                input_objects=_object_signature(inputs),
                exports=exports, export_order=export_order, result=tree,
                device=session.execution_device,
                result_guards=input_signature(
                    [descriptors[h] for h in handles]
                    + [descriptors[inverse[h]] for h in export_order]),
                torch_version=framework_abi_version(), schema=REGION_SCHEMA,
                call_policy=REMOTE_CALL_POLICY,
            )))

    def run(self, session, *inputs):
        return self._invoke(session, inputs, observe=False)

    def observe(self, session, *inputs):
        """Execute and return owned CPU snapshots without publishing handles."""
        return self._invoke(session, inputs, observe=True)

    def observe_with_input(self, session, input_index, value, *inputs):
        """Use request-owned CPU data for the binding at input_index in a cached observation.

        Repeated occurrences of that same managed handle use the same data.
        """
        return self._invoke(session, inputs, observe=True, input_override=(input_index, value))

    def observe_many(self, session, input_sets):
        """Observe up to eight bindings under one execution/completion scope.

        The executable must already have completed cold certification. This
        method never silently performs a first invocation or retries an evicted
        reference, because either action could make failure attribution and
        client-visible work counts ambiguous.
        """
        with session._lock:
            if (type(input_sets) not in (list, tuple)
                    or not 1 <= len(input_sets) <= MAX_REGION_INVOCATIONS):
                raise RemoteTensorV2Error("invalid bounded region invocation list")
            spec = self._spec
            exports = self._exports
            if session.observe_schema != OBSERVE_SCHEMA:
                raise RemoteTensorV2Error("worker does not support region observation")
            local_plan_key = self._local_plan_key
            region_keys = session.__dict__.setdefault("_region_plan_keys", {})
            cached_region_key = region_keys.get(local_plan_key)
            if cached_region_key is None:
                raise RemoteTensorV2Error(
                    "region requires one explicit certified invocation before observe_many"
                )
            invocations = []
            for values in input_sets:
                if type(values) not in (list, tuple):
                    raise RemoteTensorV2Error("invalid region invocation inputs")
                handles, guards = _inputs(session, tuple(values))
                if (session.region_schema != REGION_SCHEMA
                        or spec["schema"] != REGION_SCHEMA
                        or session.execution_device != spec["device"]
                        or _object_signature(values) != spec["input_objects"]
                        or framework_abi_version() != spec["torch_version"]
                        or guards != spec["guards"]):
                    raise RemoteTensorV2Error(
                        "region invocation target, metadata or alias topology mismatch"
                    )
                invocations.append(handles)
            output_bytes = sum(
                math.prod(value["shape"])
                * torch.empty((), dtype=dtype_from_name(value["dtype"])).element_size()
                for _, value in exports
            )
            total_bytes = output_bytes * len(invocations)
            if not 0 < total_bytes <= session.max_bytes:
                raise RemoteTensorV2Error("region invocation observations exceed response profile")
            try:
                reply = session._call(
                    "observe_many", expected_versions=dict(session._versions),
                    region_plan_key=cached_region_key,
                    invocations=invocations, materialize_bytes=total_bytes,
                )
            except RemoteTensorV2Error as error:
                if "region executable cache miss" in str(error):
                    region_keys.pop(local_plan_key, None)
                raise
            try:
                if (reply.get("observe_schema") != OBSERVE_SCHEMA
                        or reply.get("region_schema") != REGION_SCHEMA
                        or reply.get("region_plan_key") != cached_region_key
                        or len(reply.get("data", b"")) != total_bytes
                        or type(reply.get("invocation_observations")) is not list
                        or len(reply["invocation_observations"]) != len(invocations)):
                    raise ValueError("invalid region invocation acknowledgement")
                payload = memoryview(reply["data"])
                results = []
                byte_offset = 0
                for row in reply["invocation_observations"]:
                    if type(row) is not list or len(row) != len(exports):
                        raise ValueError("invalid region invocation observations")
                    observed = {}
                    for (handle, info), description in zip(exports, row):
                        dtype = dtype_from_name(info["dtype"])
                        byte_count = math.prod(info["shape"]) * torch.empty(
                            (), dtype=dtype
                        ).element_size()
                        expected = dict(
                            shape=info["shape"], dtype=info["dtype"],
                            byte_offset=byte_offset, byte_count=byte_count,
                        )
                        if description != expected:
                            raise ValueError("region invocation geometry mismatch")
                        from .owned_output import owned_cpu_tensor
                        value = owned_cpu_tensor(
                            payload[byte_offset:byte_offset + byte_count], dtype, info["shape"]
                        )
                        observed[handle] = value
                        byte_offset += byte_count
                    results.append(decode_tree(spec["result"], observed.__getitem__))
                if byte_offset != total_bytes:
                    raise ValueError("region invocation payload length mismatch")
                return results
            except BaseException:
                session._ambiguous = True
                raise

    def _invoke(self, session, inputs, *, observe, input_override=None):
        with session._lock:
            spec = self._spec
            exports = self._exports
            local_plan_key = self._local_plan_key
            region_keys = session.__dict__.setdefault("_region_plan_keys", {})
            cached_region_key = region_keys.get(local_plan_key)
            handles, guards = _inputs(session, inputs)
            if (session.region_schema != REGION_SCHEMA or spec["schema"] != REGION_SCHEMA
                    or session.execution_device != spec["device"]
                    or _object_signature(inputs) != spec["input_objects"]
                    or framework_abi_version() != spec["torch_version"] or guards != spec["guards"]):
                raise RemoteTensorV2Error("region target, metadata or alias topology mismatch")
            bindings = dict(zip(spec["inputs"], handles))
            wrappers = dict(zip(spec["inputs"], inputs))
            extra = {}
            if input_override is not None:
                index, value = input_override
                if (getattr(session, "observe_input_schema", None) != OBSERVE_INPUT_SCHEMA
                        or cached_region_key is None):
                    raise RemoteTensorV2Error("observation input requires a cached capable worker")
                if type(index) is not int or not 0 <= index < len(handles):
                    raise RemoteTensorV2Error("invalid observation input index")
                handle = handles[index]
                descriptor = session._views[handle]
                if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.requires_grad
                        or not value.is_contiguous() or tuple(value.shape) != tuple(descriptor["shape"])
                        or str(value.dtype) != descriptor["dtype"]
                        or not 0 < value.numel() * value.element_size() <= session.max_bytes):
                    raise RemoteTensorV2Error("observation input requires matching contiguous no-grad CPU data")
                extra.update(input_override=dict(schema=OBSERVE_INPUT_SCHEMA, handle=handle,
                                                 shape=list(value.shape), dtype=str(value.dtype)),
                             input_data=value.numpy().tobytes())
            if observe:
                if session.observe_schema != OBSERVE_SCHEMA:
                    raise RemoteTensorV2Error("worker does not support region observation")
                nbytes = sum(
                    math.prod(value["shape"])
                    * torch.empty((), dtype=dtype_from_name(value["dtype"])).element_size()
                    for _, value in exports
                )
                if not 0 < nbytes <= session.max_bytes:
                    raise RemoteTensorV2Error("region observation exceeds response profile")
                extra["materialize_bytes"] = nbytes
            nodes = None
            if cached_region_key is None:
                nodes = []
                for node in spec["nodes"]:
                    nodes.append(dict(
                        node,
                        args=_rewrite(
                            node["args"], lambda h: bindings.get(h, h)
                        ),
                        kwargs=_rewrite(
                            node["kwargs"], lambda h: bindings.get(h, h)
                        ),
                    ))
            fields = dict(
                extra, expected_versions=dict(session._versions),
                region=dict(
                    schema=REGION_SCHEMA, inputs=handles, guards=guards,
                    exports=[bindings.get(h, h) for h, _ in exports],
                    effect="functional", device=spec["device"],
                ),
            )
            if cached_region_key is None:
                fields["nodes"] = nodes
            else:
                fields["region_plan_key"] = cached_region_key
            try:
                reply = session._call("observe" if observe else "group", **fields)
            except RemoteTensorV2Error as error:
                if (cached_region_key is not None
                        and "region executable cache miss" in str(error)):
                    # The worker explicitly refused before launch. Forget only
                    # the code reference; the next user invocation may resend
                    # IR and cold-certify. Never replay this request here.
                    region_keys.pop(local_plan_key, None)
                raise
            try:
                returned_key = reply.get("region_plan_key")
                if returned_key is not None and (
                        type(returned_key) is not str
                        or len(returned_key) != 71
                        or not returned_key.startswith("sha256:")
                        or (cached_region_key is not None
                            and returned_key != cached_region_key)):
                    raise ValueError("invalid region executable acknowledgement")
                if observe:
                    if (reply.get("observe_schema") != OBSERVE_SCHEMA
                            or reply.get("region_schema") != REGION_SCHEMA
                            or (input_override is not None
                                and reply.get("observe_input_schema") != OBSERVE_INPUT_SCHEMA)
                            or type(reply.get("observations")) is not dict
                            or set(reply["observations"]) != {bindings.get(h, h) for h, _ in exports}
                            or len(reply["data"]) != nbytes):
                        raise ValueError("invalid region observation acknowledgement")
                    payload = memoryview(reply["data"])
                    observed = {}
                    byte_offset = 0
                    for h, info in exports:
                        dtype = dtype_from_name(info["dtype"])
                        count = math.prod(info["shape"])
                        description = reply["observations"][bindings.get(h, h)]
                        expected = dict(
                            shape=info["shape"], dtype=info["dtype"],
                            byte_offset=byte_offset,
                            byte_count=count * torch.empty((), dtype=dtype).element_size(),
                        )
                        if description != expected:
                            raise ValueError("region observation geometry mismatch")
                        start = description["byte_offset"]
                        stop = start + description["byte_count"]
                        from .owned_output import owned_cpu_tensor
                        value = owned_cpu_tensor(payload[start:stop], dtype, info["shape"])
                        observed[h] = value
                        byte_offset = stop
                    if returned_key is not None:
                        region_keys[local_plan_key] = returned_key
                    return decode_tree(spec["result"], observed.__getitem__)
                expected = {h for h, _ in exports if h not in bindings}
                if (reply.get("group_committed") is not True
                        or reply.get("region_schema") != REGION_SCHEMA
                        or set(reply["bindings"]) != expected):
                    raise ValueError("incomplete region publication")
                for h in expected:
                    info = reply["bindings"][h]
                    if (any(info[k] != v for k, v in spec["exports"][h].items())
                            or info["dtype"] != spec["exports"][h]["dtype"]):
                        raise ValueError("region result metadata mismatch")
                observed = [session._views[h] for h in handles] + [
                    session._views[bindings[h]] if h in bindings else reply["bindings"][h]
                    for h, _ in exports]
                if input_signature(observed) != spec["result_guards"]:
                    raise ValueError("region result alias topology mismatch")
                session._versions.update(reply["versions"])
                for h in expected:
                    info = reply["bindings"][h]
                    session._views[info["handle"]] = info
                    wrappers[h] = RemoteTensorV2._from_handle(session, info["handle"], info["storage_id"])
                if returned_key is not None:
                    region_keys[local_plan_key] = returned_key
                return decode_tree(spec["result"], wrappers.__getitem__)
            except BaseException:
                session._ambiguous = True
                raise
