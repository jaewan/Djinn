"""Bounded remote tensor wire contract; no server or CUDA initialization."""

import math
import os
import json
import hashlib
import torch

SCHEMA = "djinn.remote-tensor/1"
OUTCOME_SCHEMA = "djinn.remote-outcome/1"
# Version 2 requires the dedicated REMOTE_TENSOR_RENEW frame (0x21).
# Older peers fail negotiation instead of silently sharing data admission.
RENEWAL_SCHEMA = "djinn.remote-renewal/2"
CLOSE_SCHEMA = "djinn.remote-close/1"
SHARED_CAPABILITY_SCHEMA = "djinn.remote-shared-capability/1"
PHASE_RETAIN_SCHEMA = "djinn.remote-phase-retain/1"


def validate_phase_options(terminal_placement, retire_outputs):
    """Validate the opt-in phase mode without granting execution authority."""
    if type(terminal_placement) is not str or terminal_placement not in ("park", "retain"):
        raise ValueError("phase terminal_placement must be park or retain")
    if type(retire_outputs) is not bool:
        raise ValueError("phase retire_outputs must be a bool")
    if retire_outputs and terminal_placement != "retain":
        raise ValueError("phase retire_outputs requires terminal_placement=retain")


def validate_close_outcome(response, request, worker_epoch):
    """Accept only an identity-bound confirmation of completed cleanup."""
    expected = dict(session_id=request["session_id"], epoch=request["epoch"],
                    worker_epoch=worker_epoch)
    identity = response.get("close_identity") if type(response) is dict else None
    if (type(response) is not dict or response.get("close_schema") != CLOSE_SCHEMA
            or type(identity) is not dict or identity != expected
            or any(type(identity[k]) is not type(v) for k, v in expected.items())):
        raise ValueError("remote close identity or schema mismatch")
    if (response.get("status") != "success" or "error" in response
            or response.get("close_disposition") != "cleaned"):
        raise ValueError("remote cleanup is not confirmed")


def validate_outcome(response, request, worker_epoch=None):
    """Validate a terminal acknowledgement, not a replay authorization.

    The server's incarnation comes from open negotiation or an already bound
    client. Publication and placement are distinct: an aborted value operation
    may have completed a restore. Sequence consumption is explicit so an early
    refusal cannot silently desynchronize the next request.
    """
    if type(response) is not dict or response.get("outcome_schema") != OUTCOME_SCHEMA:
        raise ValueError("missing remote outcome acknowledgement")
    identity = response.get("outcome_identity")
    expected_worker = worker_epoch if worker_epoch is not None else response.get("worker_epoch")
    if not isinstance(expected_worker, str) or not expected_worker:
        raise ValueError("missing worker incarnation in outcome")
    expected = dict(session_id=request["session_id"], epoch=request["epoch"],
                    sequence=request["sequence"], worker_epoch=expected_worker)
    if (type(identity) is not dict or identity != expected
            or any(type(identity[k]) is not type(v) for k, v in expected.items())):
        raise ValueError("remote outcome identity mismatch")
    if (response.get("commit_state") not in ("uncommitted", "committed", "unknown")
            or response.get("completion_state") not in ("not_launched", "completed", "unknown")
            or response.get("worker_health") not in ("usable", "restart_required")
            or response.get("placement_state") not in ("unchanged", "completed", "partial", "unknown")
            or type(response.get("request_consumed")) is not bool):
        raise ValueError("invalid remote outcome state")
    if response["completion_state"] == "unknown" and response["worker_health"] != "restart_required":
        raise ValueError("unknown completion requires worker restart")
    if response.get("status") not in ("success", "error"):
        raise ValueError("invalid remote outcome status")
    if response["status"] == "success":
        if (response["commit_state"] != "committed" or not response["request_consumed"]
                or response["worker_health"] != "usable"
                or response["completion_state"] == "unknown"
                or response["placement_state"] == "unknown" or "error" in response):
            raise ValueError("inconsistent successful remote outcome")
        if (request["op"] in ("upload", "execute", "group", "observe", "observe_many", "phase", "materialize", "park", "restore")
                and response["completion_state"] != "completed"):
            raise ValueError("successful execution requires completed work")
        if request["op"] == "phase":
            terminal = request.get("terminal_placement", "park")
            retire = request.get("retire_outputs", False)
            validate_phase_options(terminal, retire)
            if terminal == "retain":
                if (request.get("phase_retain_schema") != PHASE_RETAIN_SCHEMA
                        or response.get("phase_retain_schema") != PHASE_RETAIN_SCHEMA
                        or response.get("terminal_placement") != "retain"
                        or type(response.get("retire_outputs")) is not bool
                        or response["retire_outputs"] is not retire
                        or response.get("placement") != dict(
                            phase="retained", moved_storages=[], failed_storages=[])
                        or response["placement_state"] not in ("unchanged", "completed")):
                    raise ValueError("invalid retained phase acknowledgement")
            elif response["placement_state"] != "completed":
                raise ValueError("successful phase requires completed terminal placement")
        if response["placement_state"] == "partial":
            raise ValueError("partial placement cannot report success")

MAX_BYTES = 16 * 1024**2
# Larger retained-state experiments must opt in on the worker.  Keep a hard
# implementation ceiling below the generic 1 GiB framed-request default so a
# profile can never silently depend on a looser ingress configuration.
MAX_CONFIGURED_BYTES = 512 * 1024**2
# Region execution is an additional-backing entitlement, never a wire limit.
MAX_REGION_TEMPORARY_BYTES = 1024**3
MAX_HANDLES = 256
MAX_GROUP_OPS = 32
# Functional plans retire internal symbols and install no intermediate public
# handles. Give that separately negotiated representation a larger, still hard
# bound; ordinary eager groups retain MAX_GROUP_OPS.
MAX_REGION_OPS = 1024
MAX_REGION_SYMBOLS = 2048
MAX_REGION_IR_BYTES = 2 * 1024**2
# Generated modules and metadata are process-local, tensor-free cache state.
# Deployments may raise the small default only within this hard logical charge.
MAX_REGION_CACHE_BYTES = 64 * 1024**2
MAX_REGION_INVOCATIONS = 8
# Descriptors, versions, placement diagnostics, and typed errors are bounded
# protocol metadata. They never contain tensor payloads. Four MiB comfortably
# covers the 256-handle profile while keeping a burst of small control replies
# from reserving tensor-sized response slots per session.
METADATA_RESPONSE_MAX_BYTES = 4 * 1024**2
ALLOWED = frozenset(
    """aten.add.Tensor aten.add.Scalar aten.add.out
aten.sub.Tensor aten.mul.Tensor aten.mul.Scalar aten.div.Tensor
aten.mm.default aten.addmm.default aten.sum.default aten.sum.dim_IntList aten.relu.default
aten.tanh.default aten.pow.Tensor_Scalar
aten.embedding.default aten.native_layer_norm.default aten.bmm.default aten._softmax.default
aten.index_select.default
aten.expand.default aten.permute.default aten.split.Tensor aten.unsqueeze.default aten.where.self
aten.ones_like.default aten.arange.start aten.full.default aten._to_copy.default aten.rsub.Scalar
aten.clone.default aten.detach.default aten.view.default aten._unsafe_view.default
aten.slice.Tensor aten.select.int aten.transpose.int aten.t.default
aten.add_.Tensor aten.add_.Scalar aten.mul_.Tensor aten.mul_.Scalar
aten.copy_.default""".split()
)

SUPPORTED_DTYPES = {
    "torch.float32": torch.float32,
    "torch.int64": torch.int64,
    "torch.bool": torch.bool,
}


def dtype_from_name(name):
    try:
        return SUPPORTED_DTYPES[name]
    except (KeyError, TypeError) as exc:
        raise ValueError("unsupported remote tensor dtype") from exc


def dtype_size(name):
    return torch.empty((), dtype=dtype_from_name(name)).element_size()


def configured_max_bytes(environ=None):
    """Return the worker-owned per-session profile; defaults remain unchanged."""
    env = os.environ if environ is None else environ
    raw = env.get("DJINN_REMOTE_TENSOR_MAX_BYTES")
    if raw is None:
        return MAX_BYTES
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("DJINN_REMOTE_TENSOR_MAX_BYTES must be an integer") from exc
    if not MAX_BYTES <= value <= MAX_CONFIGURED_BYTES:
        raise ValueError(
            "DJINN_REMOTE_TENSOR_MAX_BYTES must be between 16 MiB and 512 MiB"
        )
    return value


def validate_region_temporary_bytes(value):
    if type(value) is not int or not 0 <= value <= MAX_REGION_TEMPORARY_BYTES:
        raise ValueError("region_temporary_bytes must be an integer between 0 and 1 GiB")
    return value


def configured_region_temporary_bytes(environ=None):
    """Worker ceiling for explicitly negotiated read-only region temporaries."""
    env = os.environ if environ is None else environ
    raw = env.get("DJINN_REMOTE_REGION_TEMPORARY_BYTES", "0")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("DJINN_REMOTE_REGION_TEMPORARY_BYTES must be an integer") from exc
    return validate_region_temporary_bytes(value)


def response_max_bytes(max_bytes, op=None, output_bytes=None):
    """Bound one response from its operation class and bounded phase-size hint."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("remote tensor response profile must be positive")
    metadata_bound = METADATA_RESPONSE_MAX_BYTES
    if output_bytes is not None and (
            type(output_bytes) is not int or not 0 < output_bytes <= max_bytes):
        raise ValueError("remote tensor output bound is invalid")
    if op in ("materialize", "phase", "observe", "observe_many"):
        # One owned tensor plus the serializer's bounded metadata. The session
        # quota is a conservative storage bound, so this also covers views.
        return ((max_bytes if output_bytes is None else output_bytes)
                + metadata_bound)
    if op in {"open", "upload", "attach_shared", "execute", "group", "park", "restore",
              "release", "stats", "close"}:
        return metadata_bound
    # A malformed/uninspectable request may still receive a worker error, but
    # never let an observation failure reduce its framing safety.
    return max_bytes + metadata_bound


def peek_remote_tensor_metadata(payload):
    """Read only bounded JSON metadata without touching binary payloads."""
    from .secure_serializer import SecureSerializer
    return SecureSerializer.peek_metadata(payload)


def peek_remote_tensor_operation(payload):
    """Read only the operation from secure serializer metadata."""
    metadata = peek_remote_tensor_metadata(payload)
    op = metadata.get("op") if metadata is not None else None
    return op if type(op) is str else None


def resolve_remote_operator(payload):
    """One bounded route policy for dependency inspection and execution."""
    from .operator_identity import OperatorIdentity, identity_from_callable, resolve

    identity = OperatorIdentity.from_dict(payload)
    name = f"{identity.namespace}.{identity.name}.{identity.overload}"
    if name not in ALLOWED:
        raise ValueError("unsupported remote tensor operator")
    function = resolve(identity)
    if identity_from_callable(function) != identity:
        raise ValueError("operator schema mismatch")
    return function


def encode_tree(value, tensor):
    if isinstance(value, torch.Tensor):
        return {"tensor": tensor(value)}
    if type(value) is tuple or isinstance(value, torch.Size):
        return {"tuple": [encode_tree(x, tensor) for x in value]}
    if type(value) is list:
        return {"list": [encode_tree(x, tensor) for x in value]}
    if type(value) is dict and all(type(k) is str for k in value):
        return {"dict": {k: encode_tree(v, tensor) for k, v in value.items()}}
    if value in SUPPORTED_DTYPES.values():
        return {"dtype": str(value).removeprefix("torch.")}
    if isinstance(value, torch.device):
        return {"device": "execution"}
    if isinstance(value, torch.memory_format):
        if value is not torch.contiguous_format:
            raise ValueError("unsupported remote tensor memory format")
        return {"memory_format": "contiguous_format"}
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("unsupported remote tensor argument")


REMOTE_CALL_POLICY = "djinn.remote-call/2"
OPTIONAL_DEVICE_OPERATORS = frozenset((
    "aten.ones_like.default", "aten.arange.start", "aten.full.default",
    "aten._to_copy.default",
))


def normalize_remote_operator_call(identity, encoded_args, encoded_kwargs):
    """Resolve and bind tensor-free syntax before any metadata invocation.

    The execution tag is context-dependent: metadata decoders use meta and
    execution decoders use the worker device. This object grants no authority.
    """
    from .operator_semantics import bind_schema_call, schema_argument_values
    function = resolve_remote_operator(identity)
    if (type(encoded_args) is not dict or set(encoded_args) != {"tuple"}
            or type(encoded_kwargs) is not dict or set(encoded_kwargs) != {"dict"}):
        raise ValueError("invalid operator argument containers")
    # Validate every encoded leaf without materializing or resolving a tensor.
    decode_tree(encoded_args, lambda handle: None, device="meta")
    decode_tree(encoded_kwargs, lambda handle: None, device="meta")
    args, kwargs = encoded_args["tuple"], encoded_kwargs["dict"]
    bound = bind_schema_call(function._schema, args, kwargs)
    supplied = {argument.name for argument, _ in
                schema_argument_values(function._schema, args, kwargs)}
    positional, keywords = [], {}
    name = str(function)
    for argument in function._schema.arguments:
        value = bound[argument.name]
        if argument.name not in supplied:
            value = encode_tree(value, lambda tensor: None)
        if str(argument.type) == "Optional[Device]":
            if name not in OPTIONAL_DEVICE_OPERATORS:
                raise ValueError("unreviewed operator device schema")
            if value is not None and value != {"device": "execution"}:
                raise ValueError("remote Device argument requires execution tag")
            value = {"device": "execution"}
        if argument.kwarg_only:
            keywords[argument.name] = value
        else:
            positional.append(value)
    return function, {"tuple": positional}, {"dict": keywords}


def normalize_remote_group_nodes(nodes):
    """Canonicalize the complete syntax before executing any program node."""
    result = []
    for node in nodes:
        if type(node) is not dict or set(node) != {"operator", "args", "kwargs", "outputs"}:
            raise ValueError("invalid group node")
        _, args, kwargs = normalize_remote_operator_call(
            node["operator"], node["args"], node["kwargs"])
        result.append(dict(node, args=args, kwargs=kwargs))
    return result


def decode_tree(value, tensor, depth=0, *, device=None):
    if depth > 24:
        raise ValueError("remote tensor argument nesting exceeded")
    if type(value) is dict:
        if len(value) != 1:
            raise ValueError("invalid argument node")
        key, payload = next(iter(value.items()))
        if key == "tensor":
            return tensor(payload)
        if key in ("list", "tuple") and type(payload) is list:
            vals = [decode_tree(x, tensor, depth + 1, device=device) for x in payload]
            return tuple(vals) if key == "tuple" else vals
        if key == "dict" and type(payload) is dict and all(type(k) is str for k in payload):
            return {
                k: decode_tree(v, tensor, depth + 1, device=device)
                for k, v in payload.items()
            }
        if key == "dtype" and type(payload) is str:
            return dtype_from_name("torch." + payload)
        if key == "device" and payload == "execution" and device is not None:
            return torch.device(device)
        if key == "memory_format" and payload == "contiguous_format":
            return torch.contiguous_format
        raise ValueError("invalid argument node")
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("invalid argument value")


RENEWAL_MAX_BYTES = 64 * 1024


def is_bounded_renewal(payload):
    """Recognize bounded flat control metadata without tensor deserialization."""
    import json
    import struct
    from djinn.core.secure_serializer import PROTOCOL_VERSION
    if not 5 <= len(payload) <= RENEWAL_MAX_BYTES or payload[0] != PROTOCOL_VERSION:
        return False
    size = struct.unpack_from(">I", payload, 1)[0]
    if size != len(payload) - 5:
        return False
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate renewal field")
            result[key] = value
        return result
    try:
        value = json.loads(payload[5:], object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return False
    fields = {"op", "schema", "renewal_schema", "session_id", "epoch", "token", "worker_epoch"}
    return (type(value) is dict and set(value) == fields
            and value["op"] == "renew" and value["schema"] == SCHEMA
            and value["renewal_schema"] == RENEWAL_SCHEMA
            and type(value["epoch"]) is int
            and all(type(value[key]) is str and value[key] for key in fields - {"epoch"}))


def validate_remote_upload(request, max_bytes):
    """Validate the shared upload geometry policy before movement or execution."""
    raw, shape = request.get("data"), request.get("shape")
    dtype_name = request.get("dtype", "torch.float32")
    dtype = dtype_from_name(dtype_name)
    immutable = request.get("immutable", False)
    if (type(immutable) is not bool or type(raw) is not bytes or not raw
            or len(raw) > max_bytes or len(raw) % dtype.itemsize
            or type(shape) is not list or len(shape) > 8
            or any(type(x) is not int or x < 0 for x in shape)
            or math.prod(shape) * dtype.itemsize != len(raw)):
        raise ValueError("invalid upload shape/bytes")
    shared_key = None
    if immutable:
        # Preserve the exact identity byte stream without copying the payload
        # into a temporary prefix+payload buffer. raw is validated immutable
        # bytes, so incremental hashing cannot observe a concurrent mutation.
        digest = hashlib.sha256(dtype_name.encode() + str(shape).encode())
        digest.update(raw)
        shared_key = "shared:" + digest.hexdigest()
    return raw, shape, dtype, shared_key


def validate_shared_capability(value, worker_epoch):
    """Validate an opaque, generation-bound attach authority.

    The token deliberately carries no content digest or storage identity.  A
    client can attach only after an existing owner explicitly transfers the
    capability returned by a completed immutable upload.
    """
    if (type(value) is not dict
            or set(value) != {"schema", "worker_epoch", "token"}
            or value.get("schema") != SHARED_CAPABILITY_SCHEMA
            or type(worker_epoch) is not str or not worker_epoch
            or value.get("worker_epoch") != worker_epoch
            or type(value.get("token")) is not str
            or not 32 <= len(value["token"]) <= 128):
        raise ValueError("invalid or foreign shared tensor capability")
    return value["token"]
