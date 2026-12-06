"""Ordered groups reuse eager validation/staging and publish only after one join."""

from dataclasses import dataclass, replace
from contextlib import nullcontext
import json
import math
import uuid
import time
import torch
from torch.utils import _pytree as pytree
from djinn.core.remote_tensor_contract import (
    MAX_GROUP_OPS, MAX_REGION_OPS, MAX_REGION_SYMBOLS,
    MAX_REGION_INVOCATIONS, OUTCOME_SCHEMA, PHASE_RETAIN_SCHEMA, SUPPORTED_DTYPES,
    decode_tree, resolve_remote_operator, response_max_bytes, validate_phase_options, validate_remote_upload,
    normalize_remote_group_nodes, REMOTE_CALL_POLICY,
)
from djinn.core.remote_tensor_region import REGION_SCHEMA, OBSERVE_SCHEMA, OBSERVE_INPUT_SCHEMA, input_signature
from .remote_tensor_transaction import (
    TensorPublication, PreparedTensorGroup, PreparedTensorOperation,
    prepare_publication, install_publication, TransactionWorkspace,
)
from .gpu_reservation import device_allocation_preflight, get_gpu_reservation_controller
from .remote_region_cache import region_key
from .remote_region_executor import build_region_executable, validate_region_read_only


@dataclass(frozen=True)
class TransientObservationInput:
    handle: str
    data: bytes
    shape: tuple
    dtype: torch.dtype

    def check_bindings(self, descriptors):
        info = descriptors.get(self.handle)
        stride = []
        running = 1
        for size in reversed(self.shape):
            stride.append(running)
            running *= size
        if (info is None or info["shape"] != self.shape or info["dtype"] != str(self.dtype)
                or info["stride"] != tuple(reversed(stride)) or info["storage_offset"] != 0
                or info["storage_bytes"] != len(self.data)):
            raise ValueError("observation input requires matching contiguous full backing")
        if any(h != self.handle and other["storage_id"] == info["storage_id"]
               for h, other in descriptors.items()):
            raise ValueError("observation input aliases another bound handle")


def parse_observation_input(runtime, request):
    if "input_override" not in request and "input_data" not in request:
        return None
    value = request.get("input_override")
    if (request.get("op") != "observe" or request.get("region_plan_key") is None
            or runtime.region_executor != "fx" or type(value) is not dict
            or set(value) != {"schema", "handle", "shape", "dtype"}
            or value["schema"] != OBSERVE_INPUT_SCHEMA or type(value["handle"]) is not str):
        raise ValueError("observation input requires a cached functional observation")
    data, shape, dtype, _ = validate_remote_upload(
        dict(data=request.get("input_data"), shape=value["shape"], dtype=value["dtype"]), runtime.max_bytes)
    return TransientObservationInput(value["handle"], data, tuple(shape), dtype)


def output_geometry(value):
    """Wire snapshot geometry, independent of its source backing/layout."""
    return (tuple(value.shape), str(value.dtype))


def _output_correlation_id(request):
    """Account for the dispatcher's post-runtime correlation-field echo."""
    value = request.get("_request_id", "f" * 12)
    if type(value) is not str:
        raise ValueError("remote tensor output correlation ID must be a string")
    return value


def phase_options(request):
    """Validate the opt-in phase envelope before placement or execution."""
    terminal, retire = request.get("terminal_placement"), request.get("retire_outputs", False)
    validate_phase_options(terminal, retire)
    # The dispatcher echoes this field after runtime.handle() returns. Limit
    # phases to its ordinary JSON string representation so an untrusted ID
    # cannot introduce an unplanned binary/tensor response entry.
    _output_correlation_id(request)
    if terminal == "retain":
        if request.get("phase_retain_schema") != PHASE_RETAIN_SCHEMA:
            raise ValueError("phase retain schema mismatch")
    return terminal, retire


def _validate_output_wire_bound(runtime, request, metadata_bytes, payload_bytes):
    """Bound both canonical metadata and the admitted serialized response body."""
    from djinn.core.secure_serializer import MAX_METADATA_SIZE

    # A body has the five-byte serializer prefix. Large data adds one binary
    # entry: count, key length, the four-byte key, length, then the payload.
    wire_bytes = 5 + metadata_bytes
    if payload_bytes > 1024:
        wire_bytes += 20 + payload_bytes
    if (metadata_bytes > MAX_METADATA_SIZE
            or wire_bytes > response_max_bytes(
                runtime.max_bytes, request["op"], request.get("materialize_bytes"))):
        label = "phase" if request["op"] == "phase" else "output"
        raise ValueError(f"remote tensor {label} response metadata exceeds wire limit")


def validate_output_metadata(runtime, request, plan):
    """Refuse a certified observation whose success metadata cannot fit.

    Payload length does not bound descriptor metadata: one split can return
    hundreds of tiny values. Build only the prospective JSON metadata, using
    the canonical serializer's data marker. Small base64 length is calculated
    without constructing a materialized payload. Phases retain their separate
    publication/placement envelope in ``plan_output``.
    """
    op = request["op"]
    if op == "phase":
        return
    payload_bytes = plan["payload_bytes"]
    data_metadata = ({"_is_bytes": True, "data": ""} if payload_bytes <= 1024
                     else {"_is_binary": True, "size": payload_bytes})
    response = dict(
        data=data_metadata, status="success", outcome_schema=OUTCOME_SCHEMA,
        outcome_identity=dict(session_id=request.get("session_id"), epoch=request.get("epoch"),
                              sequence=request.get("sequence"), worker_epoch=runtime.worker_epoch),
        commit_state="committed", completion_state="completed", placement_state="unchanged",
        request_consumed=True, worker_health="usable",
        _request_id=_output_correlation_id(request),
    )
    if op == "materialize":
        shape, dtype = plan["geometry"][0][0]
        response.update(shape=list(shape), dtype=dtype)
    else:
        rows, offset = [], 0
        for row in plan["geometry"]:
            descriptions = []
            for shape, dtype in row:
                nbytes = math.prod(shape) * SUPPORTED_DTYPES[dtype].itemsize
                descriptions.append(dict(shape=list(shape), dtype=dtype,
                                         byte_offset=offset, byte_count=nbytes))
                offset += nbytes
            rows.append(descriptions)
        response.update(region_schema=REGION_SCHEMA, observe_schema=OBSERVE_SCHEMA)
        if "input_override" in request:
            response["observe_input_schema"] = OBSERVE_INPUT_SCHEMA
        if op == "observe_many":
            response["invocation_observations"] = rows
        else:
            response["observations"] = dict(zip(request["region"]["exports"], rows[0]))
        # A successful interpreted certification can also publish a cache key.
        response["region_plan_key"] = "sha256:" + "f" * 64
    metadata_bytes = len(json.dumps(response).encode("utf-8"))
    if payload_bytes <= 1024:
        metadata_bytes += 4 * ((payload_bytes + 2) // 3)
    _validate_output_wire_bound(runtime, request, metadata_bytes, payload_bytes)
    # The response charge owns the same complete metadata admitted above,
    # including caller-supplied correlation strings and their JSON escaping.
    plan["metadata_bytes"] = max(plan["metadata_bytes"], metadata_bytes)


def metadata_record(record):
    """Copy geometry into private meta backing; retain no live tensor storage."""
    backing, handles = {}, {}
    for handle, (sid, value) in record.handles.items():
        if sid not in backing:
            backing[sid] = torch.empty(
                value.untyped_storage().nbytes() // value.element_size(),
                dtype=value.dtype, device="meta",
            )
        handles[handle] = (sid, backing[sid].as_strided(
            value.shape, value.stride(), value.storage_offset()))
    snapshot = replace(record, handles=handles, versions=dict(record.versions), shared=set(record.shared))
    snapshot.metadata_parked_backings = frozenset(
        backing[sid].untyped_storage()._cdata for sid, value in record.handles.values()
        if value.device.type == "meta")
    return snapshot


class _MetadataInterpreter(torch.fx.Interpreter):
    def call_function(self, target, args, kwargs):
        # Only the reviewed schema Device slots are execution-context constants.
        # Generated getitem calls and ordinary scalar strings stay unchanged.
        if any(value.device.type != "meta" for value in pytree.tree_leaves((args, kwargs))
               if torch.is_tensor(value)):
            raise ValueError("metadata operator requires meta inputs")
        schema = getattr(target, "_schema", None)
        if schema is not None:
            kwargs = dict(kwargs)
            for argument in schema.arguments:
                if str(argument.type) == "Optional[Device]":
                    if argument.name not in kwargs or not isinstance(kwargs[argument.name], torch.device):
                        raise ValueError("noncanonical cached Device argument")
                    kwargs[argument.name] = torch.device("meta")
        result = target(*args, **kwargs)
        if any(value.device.type != "meta" for value in pytree.tree_leaves(result)
               if torch.is_tensor(value)):
            raise ValueError("metadata operator produced non-meta backing")
        return result


def region_input_descriptors(record, handles):
    """Copy only the geometry needed for binding, with no live tensor owners."""
    descriptors = {}
    for handle in handles:
        storage, value = record.handles[handle]
        descriptors[handle] = dict(
            handle=handle, storage_id=storage, shape=tuple(value.shape),
            stride=tuple(value.stride()), storage_offset=value.storage_offset(),
            storage_bytes=value.untyped_storage().nbytes(), dtype=str(value.dtype),
        )
    return descriptors


def _region_input_signature(record, handles, descriptors=None):
    if descriptors is None:
        descriptors = region_input_descriptors(record, dict.fromkeys(handles))
    return input_signature(descriptors[handle] for handle in handles)


def _observation_executable(runtime, request):
    key = request.get("region_plan_key")
    if type(key) is not str or len(key) != 71 or not key.startswith("sha256:"):
        raise ValueError("invalid region executable reference")
    # Admission observes immutable code without recording another cache hit or
    # changing LRU order. The live binding later uses the normal cache lookup.
    cache = runtime.region_plan_cache
    with cache.lock:
        entry = cache.entries.get(key) if cache.enabled else None
        cached = entry[0] if entry is not None else None
    if (cached is None or cached.executable is None
            or getattr(cached, "call_policy", None) != REMOTE_CALL_POLICY
            or getattr(cached.executable, "call_policy", None) != REMOTE_CALL_POLICY):
        raise ValueError("region executable cache miss")
    return cached.executable


def _observation_bindings(record, request, executable):
    if request["op"] == "observe_many":
        bindings = request.get("invocations")
    else:
        region = request.get("region")
        bindings = [region.get("inputs")] if type(region) is dict else None
    if type(bindings) is not list or not 1 <= len(bindings) <= MAX_REGION_INVOCATIONS:
        raise ValueError("invalid bounded region invocation request")
    for handles in bindings:
        if (type(handles) is not list or len(handles) != executable.input_count
                or any(type(h) is not str or h not in record.handles for h in handles)):
            raise ValueError("invalid region invocation inputs")
    return bindings


def certified_observation_inputs(runtime, record, request):
    """Take a metadata-only binding snapshot under the caller's runtime lock."""
    if request["op"] not in ("observe", "observe_many") or request.get("region_plan_key") is None:
        return None
    executable = _observation_executable(runtime, request)
    if executable.observation_geometry is None:
        return None
    bindings = _observation_bindings(record, request, executable)
    descriptors = region_input_descriptors(record, dict.fromkeys(h for row in bindings for h in row))
    return executable, tuple(tuple(row) for row in bindings), descriptors


def plan_output(runtime, record, request, *, certified_inputs=None):
    """Certify output bytes/counts on meta tensors before any placement/launch.

    Cold or uncertified routes use a private meta record. Certified routes
    need only their immutable code and the invocation's geometry descriptors.
    The caller rechecks live authority and versions after capacity admission.
    """
    op = request["op"]
    rows = None
    geometry = None
    terminal_bytes = 0
    terminal, retire = phase_options(request) if op == "phase" else (None, False)
    if op == "materialize":
        handle = request.get("handle")
        if type(handle) is not str or handle not in record.handles:
            raise ValueError("stale or foreign tensor handle")
        rows = [[record.handles[handle][1]]]
    elif op in ("observe", "observe_many") and request.get("region_plan_key") is not None:
        if certified_inputs is None:
            executable = _observation_executable(runtime, request)
            bindings = _observation_bindings(record, request, executable)
        else:
            executable, bindings, input_descriptors = certified_inputs
        certified = executable.observation_geometry
        if certified is None:
            rows = [_MetadataInterpreter(executable.module).run(
                *[record.handles[h][1] for h in handles]) for handles in bindings]
        else:
            if certified_inputs is None:
                input_descriptors = region_input_descriptors(
                    record, dict.fromkeys(h for row in bindings for h in row))
            for handles in bindings:
                if not executable.matches_input_guards(handles, input_descriptors):
                    raise ValueError("region invocation guards changed" if op == "observe_many"
                                     else "region executable guards changed")
            if (op == "observe" and certified_inputs is not None
                    and json.dumps(request["region"].get("guards"), sort_keys=True, separators=(",", ":"))
                    != executable.guards_json):
                raise ValueError("region executable guards changed")
            geometry = (certified,) * len(bindings)
            payload_bytes = executable.observation_bytes * len(bindings)
    else:
        nodes = validate_group_request(runtime, record, request)
        originals = set(record.handles)
        original_storage_ids = {value.untyped_storage()._cdata: sid
                                for sid, value in record.handles.values()}
        used_backings = set()
        for node in nodes:
            function = resolve_remote_operator(node["operator"])
            def reference(handle):
                if type(handle) is not str or handle not in record.handles:
                    raise ValueError("stale or foreign tensor handle")
                value = record.handles[handle][1]
                used_backings.add(value.untyped_storage()._cdata)
                return value
            args = decode_tree(node["args"], reference, device="meta")
            kwargs = decode_tree(node["kwargs"], reference, device="meta")
            if type(args) is not tuple or type(kwargs) is not dict:
                raise ValueError("invalid operator arguments")
            # Exact admitted ATen overloads can change TensorImpl geometry
            # only on their arguments, including keyword-only out tensors.
            # Deduplicate objects, not backing: distinct views have independent
            # geometry even when they share storage.
            arguments = {id(value): value for value in pytree.tree_leaves((args, kwargs))
                         if torch.is_tensor(value)}
            before = {key: output_geometry(value) + (tuple(value.stride()), value.storage_offset())
                      for key, value in arguments.items()}
            if any(value.device.type != "meta" for value in arguments.values()):
                raise ValueError("metadata operator requires meta inputs")
            result = function(*args, **kwargs)
            if any(value.device.type != "meta" for value in pytree.tree_leaves(result)
                   if torch.is_tensor(value)):
                raise ValueError("metadata operator produced non-meta backing")
            if any(before[key] != output_geometry(value) + (tuple(value.stride()), value.storage_offset())
                   for key, value in arguments.items()):
                raise ValueError("metadata mutation/resize unsupported")
            outputs = [v for v in pytree.tree_leaves(result) if torch.is_tensor(v)]
            if len(outputs) != len(node["outputs"]):
                raise ValueError("group output count mismatch")
            for handle, value in zip(node["outputs"], outputs):
                record.handles[handle] = ("meta:" + handle, value)
        if op == "phase":
            handle = request.get("materialize_handle")
            if type(handle) is not str or handle not in originals:
                raise ValueError("phase materialization requires an existing live handle")
            rows = [[record.handles[handle][1]]]
            used_backings.add(rows[0][0].untyped_storage()._cdata)
            # Generic phases retain every node output. This prospective union
            # includes newly allocated outputs and whole backing for views.
            prospective = {v.untyped_storage()._cdata: v.untyped_storage().nbytes()
                           for _, v in record.handles.values()}
            if sum(prospective.values()) > runtime.max_bytes:
                raise MemoryError("remote tensor session quota")
            if terminal == "park":
                parked = getattr(record, "metadata_parked_backings", ())
                terminal_bytes = sum(size for token, size in prospective.items()
                                     if token not in parked or token in used_backings)
        else:
            exports = request.get("region", {}).get("exports")
            if (type(exports) is not list or not exports
                    or len(exports) > runtime.max_handles
                    or any(type(h) is not str or h not in record.handles for h in exports)):
                raise ValueError("invalid region exports")
            rows = [[record.handles[h][1] for h in exports]]
    if geometry is None:
        geometry = tuple(tuple(output_geometry(value) for value in row) for row in rows)
        payload_bytes = sum(value.numel() * value.element_size() for row in rows for value in row)
    if not 0 < payload_bytes <= runtime.max_bytes:
        raise ValueError("invalid remote tensor output bound")
    hint = request.get("materialize_bytes")
    if op != "materialize" and (hint is not None or op != "phase"):
        if type(hint) is not int or hint != payload_bytes:
            raise ValueError("invalid region invocation output bound" if op == "observe_many"
                             else "remote tensor output size mismatch")
    # Charge descriptor strings, shapes, versions and terminal placement per
    # certified output, including many tiny outputs with large shape metadata.
    descriptors = sum(512 + 64 * len(shape) for row in geometry for shape, _ in row)
    names = request.get("region", {}).get("exports", ())
    descriptor_names = sum(6 * len(name) for name in names if type(name) is str)
    phase_metadata = 0
    if op == "phase":
        # Every symbolic output gets a publication descriptor, even an alias or
        # an exact in-place return. Rank is not bounded by the upload rank: a
        # view of one element can have thousands of shape/stride entries.
        # Size those prospective bindings with the canonical JSON encoding,
        # including escaped caller-chosen symbolic names and full storage IDs.
        storage_ids = dict(original_storage_ids)
        versions = {sid: version + len(nodes) for sid, version in record.versions.items()}
        bindings = {}
        for handle, (_, value) in record.handles.items():
            if retire and handle not in originals:
                continue
            token = value.untyped_storage()._cdata
            sid = storage_ids.get(token)
            if sid is None:
                sid = "private:" + format(len(storage_ids), "032x")
                storage_ids[token] = sid
            versions.setdefault(sid, len(nodes))
            if handle not in originals:
                descriptor = runtime.descriptor("f" * 32, (sid, value), versions)
                descriptor["execution_device"] = str(runtime.device)
                bindings[handle] = descriptor
        publication_metadata = dict(
            bindings=bindings, versions=versions, group_committed=True,
        )
        publication_bytes = len(json.dumps(publication_metadata).encode("utf-8"))
        if terminal == "retain":
            # This is the new response's actual envelope, with conservative
            # UUID/version values but no descriptors or versions for results
            # that will never become public. Retired names still cost metadata.
            shape, dtype = geometry[0][0]
            publication_metadata.update(
                phase_retain_schema=PHASE_RETAIN_SCHEMA,
                terminal_placement="retain", retire_outputs=retire,
                retired_outputs=([h for node in nodes for h in node["outputs"]]
                                 if retire else []),
                shape=list(shape), dtype=dtype,
                data=({"_is_bytes": True, "data": ""} if payload_bytes <= 1024
                      else {"_is_binary": True, "size": payload_bytes}),
                placement=dict(phase="retained", moved_storages=[], failed_storages=[]),
                status="success", outcome_schema=OUTCOME_SCHEMA,
                outcome_identity=dict(
                    session_id=request.get("session_id"), epoch=request.get("epoch"),
                    sequence=request.get("sequence"), worker_epoch=runtime.worker_epoch),
                commit_state="committed", completion_state="completed",
                placement_state="unchanged", request_consumed=True, worker_health="usable",
                _request_id=_output_correlation_id(request),
            )
            metadata_bytes = len(json.dumps(publication_metadata).encode("utf-8"))
            if payload_bytes <= 1024:
                metadata_bytes += 4 * ((payload_bytes + 2) // 3)
            _validate_output_wire_bound(runtime, request, metadata_bytes, payload_bytes)
            return dict(geometry=geometry, payload_bytes=payload_bytes,
                        metadata_bytes=metadata_bytes, terminal_bytes=0)
        # Existing handles and each prospective storage also bound placement
        # identifiers/status rows; their tensor geometry is charged above.
        correlation_bytes = len(json.dumps(dict(
            _request_id=_output_correlation_id(request)
        )).encode("utf-8"))
        phase_metadata = (publication_bytes + 512 * (len(record.handles) + len(versions))
                          + correlation_bytes)
        identity_bytes = 12 * sum(len(str(request.get(key, ""))) for key in
                                 ("session_id", "epoch", "sequence", "worker_epoch"))
        small_data_bytes = 4 * ((payload_bytes + 2) // 3) if payload_bytes <= 1024 else 0
        phase_metadata += identity_bytes + small_data_bytes
        _validate_output_wire_bound(
            runtime, request, phase_metadata + 4096 + descriptors, payload_bytes,
        )
    metadata_bytes = 4096 + descriptors + descriptor_names + phase_metadata
    plan = dict(geometry=geometry, payload_bytes=payload_bytes,
                metadata_bytes=metadata_bytes, terminal_bytes=terminal_bytes)
    validate_output_metadata(runtime, request, plan)
    return plan


def prepare_observe_many(runtime, record, request, *, checked_executable=None):
    """Bind one certified functional executable to several current input sets.

    The operation remains one request, custody hold, GPU exclusion interval and
    completion boundary. Invocations execute sequentially; earlier results keep
    their full backing until the final snapshot. Admission includes that retained
    backing and the next invocation's peak. No result enters the handle table.
    """
    key = request.get("region_plan_key")
    invocations = request.get("invocations")
    versions = request.get("expected_versions")
    if (type(key) is not str or len(key) != 71 or not key.startswith("sha256:")
            or type(invocations) is not list
            or not 1 <= len(invocations) <= MAX_REGION_INVOCATIONS
            or type(versions) is not dict or versions != record.versions
            or any(type(value) is not int for value in versions.values())):
        raise ValueError("invalid bounded region invocation request")
    cached = runtime.region_plan_cache.get(key)
    if cached is None or cached.executable is None:
        raise ValueError("region executable cache miss")
    executable = cached.executable
    if getattr(cached, "call_policy", None) != REMOTE_CALL_POLICY:
        raise ValueError("region executable cache miss")
    invocations = _observation_bindings(record, request, executable)
    handles_to_check = dict.fromkeys(h for row in invocations for h in row)
    if any(value.device.type != runtime.device.type
           or (runtime.device.index is not None and value.device.index != runtime.device.index)
           for value in (record.handles[h][1] for h in handles_to_check)):
        raise ValueError("region execution input is on the wrong device")
    # The caller may reuse checks against identical live descriptors while
    # holding the guard. A cache replacement or a restore needs fresh checks.
    if executable is not checked_executable:
        input_descriptors = region_input_descriptors(record, handles_to_check)
        for handles in invocations:
            if not executable.matches_input_guards(handles, input_descriptors):
                raise ValueError("region invocation guards changed")
    bindings = tuple(tuple(handles) for handles in invocations)
    total_output_bytes = executable.observation_bytes * len(bindings)
    hint = request.get("materialize_bytes")
    if (type(hint) is not int or hint != total_output_bytes
            or not 0 < total_output_bytes <= runtime.max_bytes):
        raise ValueError("invalid region invocation output bound")
    return _prepare_fx_observation(runtime, record, executable, key, bindings)


def _prepare_fx_observation(runtime, record, executable, key, bindings, *, output_handles=0,
                            observe_input=None):
    # Views retain their whole backing, which can far exceed the logical bytes
    # sent to the client. Certification deduplicates exported aliases and excludes
    # input backing already owned by the session. The current invocation's peak
    # includes its own exports, so only earlier results add to this peak.
    allocation_bytes = executable.allocation_upper_bound_bytes
    if observe_input is not None:
        allocation_bytes += len(observe_input.data)
    runtime._budget(
        record,
        allocation_bytes + (len(bindings) - 1) * executable.retained_output_backing_bytes,
        output_handles,
        region_temporary=True,
    )

    # The operation's closure roots the staging backing until the same
    # terminal fence (or quarantine) that protects all result rows.
    staged_input = None

    def operation():
        nonlocal staged_input
        rows = []
        for handles in bindings:
            with device_allocation_preflight(
                    runtime.device, allocation_bytes,
                    phase="remote_tensor_region_many"):
                if observe_input is None:
                    inputs = [record.handles[handle][1] for handle in handles]
                else:
                    staged_input = torch.frombuffer(bytearray(observe_input.data), dtype=observe_input.dtype)
                    staged_input = staged_input.reshape(observe_input.shape)
                    if runtime.device.type != "cpu":
                        staged_input = staged_input.to(runtime.device)
                    inputs = [staged_input if handle == observe_input.handle else record.handles[handle][1]
                              for handle in handles]
                rows.append(executable(inputs))
            runtime.executions += executable.operation_count
        return rows

    return PreparedTensorGroup(
        operation, record.versions, region_plan_key=key, observation_rows=True,
    )


def validate_group_request(runtime, record, request, inspect_inputs=None):
    nodes = request.get("nodes")
    candidate = request.get("region")
    region_profile = (
        request.get("op") in ("group", "observe")
        and type(candidate) is dict
        and candidate.get("schema") == REGION_SCHEMA
    )
    node_limit = MAX_REGION_OPS if region_profile else MAX_GROUP_OPS
    if type(nodes) is not list or not 1 <= len(nodes) <= node_limit:
        raise ValueError("invalid operator group size")
    nodes = normalize_remote_group_nodes(nodes)
    versions = request.get("expected_versions")
    if (type(versions) is not dict or versions != record.versions
            or any(type(value) is not int for value in versions.values())):
        raise ValueError("stale operator group base versions")
    names = set(record.handles)
    symbolic_outputs = 0
    for node in nodes:
        if type(node) is not dict or set(node) != {"operator", "args", "kwargs", "outputs"}:
            raise ValueError("invalid group node")
        if inspect_inputs is not None:
            inspect_inputs(node, names - set(record.handles))
        outputs = node["outputs"]
        if type(outputs) is not list or not outputs or len(outputs) > runtime.max_handles:
            raise ValueError("invalid group outputs")
        for name in outputs:
            if type(name) is not str or not name.startswith("group:") or len(name) > 80 or name in names:
                raise ValueError("duplicate or invalid group reference")
            names.add(name)
        symbolic_outputs += len(outputs)
    # Bounded symbolic outputs are temporary aliases, not permanent handles.
    symbol_limit = MAX_REGION_SYMBOLS if region_profile else MAX_GROUP_OPS
    if symbolic_outputs > symbol_limit or len(names) > runtime.max_handles + symbol_limit:
        raise MemoryError("remote tensor group handle quota")
    return nodes


def prepare_group(runtime, record, request, *, observation_geometry=None,
                  checked_executable=None, observe_input=None):
    requested_key = request.get("region_plan_key")
    if requested_key is not None:
        if (type(requested_key) is not str or len(requested_key) != 71
                or not requested_key.startswith("sha256:")
                or "nodes" in request):
            raise ValueError("invalid region executable reference")
        versions = request.get("expected_versions")
        if (type(versions) is not dict or versions != record.versions
                or any(type(value) is not int for value in versions.values())):
            raise ValueError("stale operator group base versions")
        cached = runtime.region_plan_cache.get(requested_key)
        if (cached is None or cached.executable is None
                or getattr(cached, "call_policy", None) != REMOTE_CALL_POLICY
                or getattr(cached.executable, "call_policy", None) != REMOTE_CALL_POLICY):
            raise ValueError("region executable cache miss")
        nodes = None
    else:
        nodes = validate_group_request(runtime, record, request)
        cached = None
    region = request.get("region")
    last_use = {}
    exports = set()
    if region is not None:
        if (request.get("op") not in ("group", "observe") or type(region) is not dict
                or set(region) != {"schema", "inputs", "guards", "exports", "effect", "device"}
                or region["schema"] != REGION_SCHEMA or region["effect"] != "functional"
                or region["device"] != str(runtime.device)):
            raise ValueError("unsupported region contract")
        inputs = region["inputs"]
        if (type(inputs) is not list or not inputs or len(inputs) > runtime.max_handles
                or any(type(h) is not str or h not in record.handles for h in inputs)):
            raise ValueError("invalid region inputs")
        if any(value.device.type != runtime.device.type
               or (runtime.device.index is not None and value.device.index != runtime.device.index)
               for value in (record.handles[handle][1] for handle in inputs
                             if observe_input is None or handle != observe_input.handle)):
            raise ValueError("region execution input is on the wrong device")
        if checked_executable is None or cached is None or cached.executable is not checked_executable:
            signature = _region_input_signature(record, inputs)
            if region["guards"] != signature:
                raise ValueError("region input metadata or alias topology mismatch")
        raw_exports = region["exports"]
        if requested_key is not None:
            executable = cached.executable
            if executable.input_count != len(inputs):
                raise ValueError("region executable input count mismatch")
            if executable is not checked_executable and executable.guards_json != json.dumps(
                    region["guards"], sort_keys=True, separators=(",", ":")):
                raise ValueError("region executable guards changed")
            if (type(raw_exports) is not list
                    or len(raw_exports) != len(executable.exports)
                    or len(set(raw_exports)) != len(raw_exports)):
                raise ValueError("invalid region executable exports")
            for logical, actual in zip(executable.exports, raw_exports):
                if logical.startswith("input:"):
                    try:
                        expected = inputs[int(logical.split(":", 1)[1])]
                    except (ValueError, IndexError):
                        raise ValueError("invalid cached input export") from None
                    if actual != expected:
                        raise ValueError("cached input export changed")
                elif (not logical.startswith("node:") or type(actual) is not str
                      or not actual.startswith("group:") or len(actual) > 80
                      or actual in record.handles):
                    raise ValueError("invalid cached result export")
            if request["op"] == "observe":
                if observe_input is not None:
                    if executable.observation_geometry is None:
                        raise ValueError("observation input requires a certified executable")
                    if executable is not checked_executable:
                        observe_input.check_bindings(region_input_descriptors(record, dict.fromkeys(inputs)))
                return _prepare_fx_observation(
                    runtime, record, executable, requested_key, (tuple(inputs),),
                    output_handles=executable.handle_upper_bound, observe_input=observe_input,
                )
        else:
            available = set(inputs)
            for index, node in enumerate(nodes):
                def reference(h):
                    if type(h) is not str or h not in available:
                        raise ValueError("undeclared or forward region input")
                    last_use[h] = index
                decode_tree(node["args"], reference, device=runtime.device)
                decode_tree(node["kwargs"], reference, device=runtime.device)
                for h in node["outputs"]:
                    available.add(h)
                    last_use[h] = index
            if (type(raw_exports) is not list or len(raw_exports) > runtime.max_handles
                    or any(type(h) is not str or h not in available for h in raw_exports)
                    or len(set(raw_exports)) != len(raw_exports)):
                raise ValueError("invalid region exports")
        exports = set(raw_exports)
    elif request.get("op") == "observe":
        raise ValueError("observation requires a functional region")
    identity = (region_key(nodes, region)
                if region is not None and requested_key is None else None)
    key, ir_bytes = identity if identity is not None else (requested_key, 0)
    if requested_key is None and key is not None:
        cached = runtime.region_plan_cache.get(key)
    timings = {} if type(request.get("_profile_tag")) is str else None
    shadow = replace(record, handles=dict(record.handles), versions=dict(record.versions), shared=set(record.shared))
    if region is not None:
        shadow.group_region_schema = REGION_SCHEMA
        if record.region_temporary_bytes:
            if cached is not None and cached.executable is not None:
                shadow.group_region_temporary = True
            elif runtime.region_executor == "fx":
                # Certifying a region can itself need the larger allowance.
                # Resolve every operator's exact admitted schema before any
                # execution; a functional region with temporary writes keeps
                # the existing group budget even if its inputs are read-only.
                try:
                    validate_region_read_only(
                        resolve_remote_operator(node["operator"]) for node in nodes
                    )
                except ValueError:
                    pass
                else:
                    shadow.group_region_temporary = True
    # GPU execution exclusion prevents other remote allocations; concurrent
    # cleanup can only make this conservative worker snapshot smaller.
    shadow.group_original_handles = frozenset(record.handles)
    shadow.group_worker_bytes = runtime.resident_bytes()
    shadow.group_original = {
        t.untyped_storage()._cdata: t.untyped_storage().nbytes() for _, t in record.handles.values()
    }

    interpreted = cached is None or cached.executable is None
    if interpreted:
        shadow.transaction_workspace = TransactionWorkspace(shadow)
    retire_at = {}
    for handle, index in last_use.items():
        if handle not in record.handles and handle not in exports:
            retire_at.setdefault(index, []).append(handle)

    def execute_nodes():
        if cached is not None and cached.executable is not None:
            executable = cached.executable
            started = time.perf_counter_ns() if timings is not None else 0
            # Current record state and current physical tensors remain the only
            # invocation authority. The cached object contains no state.
            runtime._budget(
                shadow, executable.allocation_upper_bound_bytes,
                executable.handle_upper_bound,
                region_temporary=getattr(shadow, "group_region_temporary", False),
            )
            prepared_at = time.perf_counter_ns() if timings is not None else 0
            with device_allocation_preflight(
                    runtime.device, executable.allocation_upper_bound_bytes,
                    phase="remote_tensor_region"):
                preflight_at = time.perf_counter_ns() if timings is not None else 0
                values = executable([
                    shadow.handles[handle][1] for handle in region["inputs"]
                ])
                submitted_at = time.perf_counter_ns() if timings is not None else 0
            reservation_at = time.perf_counter_ns() if timings is not None else 0
            runtime.executions += executable.operation_count
            prepared = PreparedTensorOperation(
                operation=lambda: values, staged={}, versions=shadow.versions,
                allocation_bytes=executable.allocation_upper_bound_bytes,
                expected_versions=shadow.versions,
            )
            publication = prepare_publication(
                runtime, shadow, prepared, values,
                output_names=region["exports"],
            )
            install_publication(runtime, shadow, publication)
            shadow.group_region_plan_key = key
            if timings is not None:
                published_at = time.perf_counter_ns()
                for name, duration in (
                    ("prepare", prepared_at - started),
                    ("preflight", preflight_at - prepared_at),
                    ("launch", submitted_at - preflight_at),
                    ("reservation_exit", reservation_at - submitted_at),
                    ("publication", published_at - reservation_at),
                ):
                    timings["worker_region_" + name + "_ms"] = duration / 1e6
            return shadow
        workspace = shadow.transaction_workspace
        original_storages = set(workspace.logical)
        certifying = key is not None and cached is None
        metadata = []
        peak_live_allocation_bytes = 0
        for index, node in enumerate(nodes):
            started = time.perf_counter_ns() if timings is not None else 0
            if cached is None:
                prepared = runtime._prepare(shadow, dict(node, op="execute"))
            else:
                prepared = runtime._prepare(
                    shadow, dict(node, op="execute"),
                    static_metadata=cached.metadata[index],
                )
            if certifying:
                metadata.append(prepared.static_metadata)
            if region is not None and prepared.write_set & original_storages:
                raise ValueError("functional region cannot mutate input backing")
            if certifying:
                peak_live_allocation_bytes = max(
                    peak_live_allocation_bytes,
                    workspace.extra_bytes + prepared.allocation_bytes,
                )
            prepared_at = time.perf_counter_ns() if timings is not None else 0
            with device_allocation_preflight(runtime.device, prepared.allocation_bytes, phase="remote_tensor_group_node"):
                preflight_at = time.perf_counter_ns() if timings is not None else 0
                result = prepared.operation()
                submitted_at = time.perf_counter_ns() if timings is not None else 0
            launched_at = time.perf_counter_ns() if timings is not None else 0
            publication = prepare_publication(runtime, shadow, prepared, result,
                                              output_names=node["outputs"])
            install_publication(runtime, shadow, publication)
            if certifying:
                peak_live_allocation_bytes = max(peak_live_allocation_bytes, workspace.extra_bytes)
            published_at = time.perf_counter_ns() if timings is not None else 0
            if region is not None:
                # This route uses PyTorch-owned storage on the serialized
                # execution stream. No VMU allocation is freed here. Surviving
                # views keep their complete backing alive through normal refs.
                workspace.retire(retire_at.get(index, ()))
                # Prepared closures and publication tables also own tensors.
                del prepared, result, publication
            if timings is not None:
                retired_at = time.perf_counter_ns()
                for name, duration in (
                    ("prepare", prepared_at-started), ("preflight", preflight_at-prepared_at),
                    ("launch", submitted_at-preflight_at),
                    ("reservation_exit", launched_at-submitted_at),
                    ("publication", published_at-launched_at),
                    ("retirement", retired_at-published_at),
                ):
                    field = "worker_nodes_" + name + "_ms"
                    timings[field] = timings.get(field, 0.0) + duration / 1e6
        if key is not None and cached is None:
            executable = None
            if runtime.region_executor == "fx":
                try:
                    outputs = tuple(shadow.handles[handle][1] for handle in region["exports"])
                    geometry = tuple(output_geometry(value) for value in outputs)
                    # The cold observe already has a metadata-only admission
                    # plan. Keep a certificate only when execution agrees.
                    if observation_geometry is not None and geometry != observation_geometry:
                        geometry = None
                    output_backing = {
                        value.untyped_storage()._cdata: value.untyped_storage().nbytes()
                        for value in outputs
                    }
                    executable = build_region_executable(
                        nodes, region, metadata,
                        allocation_upper_bound_bytes=peak_live_allocation_bytes,
                        retained_output_backing_bytes=sum(
                            size for physical, size in output_backing.items()
                            if physical not in shadow.group_original
                        ),
                        observation_bytes=sum(value.numel() * value.element_size()
                                              for value in outputs),
                        observation_geometry=geometry if geometry else None,
                    )
                except (ValueError, RuntimeError, TypeError):
                    # Unsupported blocks retain the exact interpreted path.
                    executable = None
            installed = runtime.region_plan_cache.put(
                key, metadata, ir_bytes=ir_bytes, executable=executable
            )
            if installed and executable is not None:
                shadow.group_region_plan_key = key
        return shadow

    def operation():
        # Interpreted mutation groups run in the same joined, serialized worker
        # scope as functional regions. Coalesce observations only: every node
        # keeps its allocation admission and reservation/completion custody.
        scope = (get_gpu_reservation_controller().region_telemetry()
                 if runtime.region_telemetry_batch else nullcontext())
        with scope:
            return execute_nodes()

    return PreparedTensorGroup(operation, record.versions, operation_profile=timings,
                               private_record=shadow)


def validate_phase_request(runtime, record, request):
    """Validate the bounded group/output/terminal-placement phase envelope."""
    validate_group_request(runtime, record, request)
    phase_options(request)
    handle = request.get("materialize_handle")
    if type(handle) is not str or handle not in record.handles:
        raise ValueError("phase materialization requires an existing live handle")
    value = record.handles[handle][1]
    materialize_bytes = request.get("materialize_bytes")
    # The hint was added after the phase envelope.  An older client may omit
    # it; the supervisor then reserves the conservative session maximum.  If
    # supplied, never trust it over the live worker-owned tensor.
    if (materialize_bytes is not None
            and (type(materialize_bytes) is not int
                 or materialize_bytes != value.numel() * value.element_size()
                 or not 0 < materialize_bytes <= runtime.max_bytes)):
        raise ValueError("phase materialization size mismatch")
    return handle


def prepare_group_publication(runtime, record, shadow, *, retire_outputs=False):
    table = {handle: shadow.handles[handle] for handle in record.handles}
    by_object = {id(t): handle for handle, (_, t) in table.items()}
    bindings = {}
    for handle, entry in shadow.handles.items():
        if handle not in record.handles and not retire_outputs:
            # Keep every symbolic output binding, but exact in-place returns
            # point back to the input handle. Distinct view objects stay distinct.
            actual = by_object.get(id(entry[1]))
            if actual is None:
                actual = uuid.uuid4().hex
                by_object[id(entry[1])] = actual
                table[actual] = entry
            bindings[handle] = runtime.descriptor(actual, entry, shadow.versions)
    if len(table) > runtime.max_handles:
        raise MemoryError("remote tensor group handle quota")
    # An execution allowance never authorizes retaining its result backing.
    # This runs under the existing completed-publication custody, before any
    # authoritative handle swap, and counts full storage for exported views.
    runtime._retained_budget(table)
    # Build all descriptors before swapping the authoritative table.
    versions = shadow.versions
    if retire_outputs:
        surviving = {sid for sid, _ in table.values()}
        versions = {sid: version for sid, version in versions.items() if sid in surviving}
    response = dict(bindings=bindings, versions=versions, group_committed=True)
    if hasattr(shadow, "group_region_schema"):
        response["region_schema"] = shadow.group_region_schema
    if hasattr(shadow, "group_region_plan_key"):
        response["region_plan_key"] = shadow.group_region_plan_key
    return TensorPublication(table, versions, response)
