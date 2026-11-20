"""Worker route policy shared by bootstrap, ingress and negotiation.

This describes deployment support, not storage ownership or replay authority.
The compatibility default preserves historical dispatch and its handler-level
refusals. Named profiles fail closed before decoding an unsupported request.
Importing this module neither imports a worker nor initializes CUDA.
"""
from dataclasses import dataclass
import os

from djinn.wire.transport.protocol import MessageType

PROFILE_SCHEMA = "djinn.deployment-profile/1"
PROFILE_NAMES = ("compatibility", "managed-tensor-v1", "model-v1")
_REMOTE = frozenset({MessageType.REMOTE_TENSOR, MessageType.REMOTE_TENSOR_RENEW})
_COMMON = frozenset({MessageType.GET_CAPABILITIES, MessageType.RESOURCE_REPORT})
_MODEL = frozenset({
    MessageType.REGISTER_MODEL, MessageType.REGISTER_MODEL_CHUNKED,
    MessageType.REGISTER_MODEL_CHUNK, MessageType.REGISTER_MODEL_FINALIZE,
    MessageType.EXECUTE_MODEL, MessageType.QUERY_RESULT,
    MessageType.SIGNAL_PHASE, MessageType.FENCE,
    MessageType.CLOSE_SESSION,
})
_V1_REFUSED = frozenset({
    MessageType.EXECUTE_SUBGRAPH, MessageType.EXECUTE_BATCH,
    MessageType.EXECUTE_STAGE, MessageType.EXECUTE_WITH_BREAKPOINT,
    MessageType.RESUME_FROM_CHECKPOINT, MessageType.PERSIST_STATE,
    MessageType.READ_STATE, MessageType.WRITE_STATE, MessageType.RELEASE_STATE,
    MessageType.COMPARE_AND_SWAP_STATE, MessageType.EXECUTE_STATE_PROGRAM,
    MessageType.EXPORT_STATE, MessageType.IMPORT_STATE,
    MessageType.TENSOR_PROCESS_ADOPT, MessageType.TENSOR_PROCESS_EXECUTE,
})
_NOT_DISPATCHED = frozenset({MessageType.SINGLE_TENSOR, MessageType.MULTI_TENSOR,
                            MessageType.ERROR})
_INGRESS_REFUSED = frozenset({MessageType.REGISTER_MODEL_CHUNKED,
                             MessageType.REGISTER_MODEL_CHUNK,
                             MessageType.REGISTER_MODEL_FINALIZE})
_PROFILE_ENV = (
    "DJINN_DEPLOYMENT_PROFILE", "DJINN_REQUEST_LIFETIME_V1",
    "DJINN_REMOTE_TENSOR", "DJINN_SERIALIZE_GPU_EXECUTION",
    "DJINN_REMOTE_REGION_EXECUTOR", "DJINN_REMOTE_REGION_PLAN_CACHE",
    "DJINN_REMOTE_TENSOR_MAX_BYTES", "DJINN_REMOTE_REGION_TEMPORARY_BYTES",
    "DJINN_CPU_DECODE_COHORT", "DJINN_CUDA_DECODE_COHORT",
)


class ProfileConfigurationChanged(ValueError):
    code = "PROFILE_CONFIGURATION_CHANGED"


@dataclass(frozen=True)
class DeploymentProfile:
    name: str
    lifetime_v1: bool
    remote_enabled: bool
    serialized_gpu: bool
    region_executor: str
    max_bytes: int
    temporary_bytes: int
    region_cache_enabled: bool
    configuration: tuple

    def check_configuration(self, environ=None):
        env = os.environ if environ is None else environ
        if self.name != "compatibility" and self.configuration != tuple(env.get(k) for k in _PROFILE_ENV):
            raise ProfileConfigurationChanged("deployment profile configuration changed after startup")

    def allows(self, opcode):
        if self.name == "compatibility":
            return True  # Existing handlers retain their compatibility policy.
        return opcode in (_COMMON | (_REMOTE if self.name == "managed-tensor-v1" else _MODEL))

    def manifest(self):
        routes = {}
        for opcode in MessageType:
            if not self.allows(opcode):
                disposition = "profile_refused"
            elif opcode in _NOT_DISPATCHED:
                disposition = "not_dispatched"
            elif opcode in _INGRESS_REFUSED:
                disposition = "ingress_refused"
            elif self.lifetime_v1 and opcode in _V1_REFUSED:
                disposition = "lifetime_refused"
            elif opcode in _REMOTE and not self.remote_enabled:
                disposition = "disabled"
            elif opcode in (MessageType.TENSOR_PROCESS_ADOPT, MessageType.TENSOR_PROCESS_EXECUTE):
                disposition = "experimental_preload"
            else:
                disposition = "enabled"
            routes[opcode.name] = dict(opcode=int(opcode), disposition=disposition)
        result = dict(schema=PROFILE_SCHEMA, name=self.name, routes=routes,
                      request_lifetime_v1=self.lifetime_v1,
                      serialized_gpu=self.serialized_gpu,
                      remote_model_qos=False,
                      model_execution="synchronous_only")
        if self.remote_enabled and self.allows(MessageType.REMOTE_TENSOR):
            from .remote_tensor_contract import (
                SCHEMA, OUTCOME_SCHEMA, RENEWAL_SCHEMA, ALLOWED, MAX_HANDLES,
                PHASE_RETAIN_SCHEMA,
            )
            from .remote_tensor_region import REGION_SCHEMA, OBSERVE_SCHEMA, REGION_BUDGET_SCHEMA
            result["remote_tensor"] = dict(
                schema=SCHEMA, outcome_schema=OUTCOME_SCHEMA, renewal_schema=RENEWAL_SCHEMA,
                region_schema=REGION_SCHEMA, observe_schema=OBSERVE_SCHEMA,
                region_budget_schema=REGION_BUDGET_SCHEMA,
                max_bytes=self.max_bytes, max_handles=MAX_HANDLES,
                region_temporary_bytes=self.temporary_bytes,
                region_temporary_supported=self.region_executor == "fx",
                region_executor=self.region_executor,
                operators=sorted(ALLOWED), private_group_writes=True,
                phase_retain_schema=PHASE_RETAIN_SCHEMA,
                phase_terminal_placements=["park", "retain"],
                phase_retire_outputs="all_new",
                observe_many=self.region_executor == "fx" and self.region_cache_enabled,
                region_cache=self.region_cache_enabled,
                fx_read_only=self.region_executor == "fx",
                placement="explicit_park_dependency_restore", replay="never",
                autograd=False,
            )
        return result


def configured_profile(environ=None):
    env = os.environ if environ is None else environ
    name = env.get("DJINN_DEPLOYMENT_PROFILE", "compatibility")
    if name not in PROFILE_NAMES:
        raise ValueError(f"unknown Djinn deployment profile: {name}")
    v1 = env.get("DJINN_REQUEST_LIFETIME_V1", "0") == "1"
    serial = env.get("DJINN_SERIALIZE_GPU_EXECUTION", "1") not in ("0", "false", "False")
    remote = env.get("DJINN_REMOTE_TENSOR", "0") == "1" and v1 and serial
    executor = env.get("DJINN_REMOTE_REGION_EXECUTOR", "off")
    if name != "compatibility":
        if not v1 or not serial:
            raise ValueError("named profiles require V1 ownership and serialized GPU execution")
        if executor not in ("off", "fx"):
            raise ValueError("DJINN_REMOTE_REGION_EXECUTOR must be off or fx")
        if name == "managed-tensor-v1" and not remote:
            raise ValueError("managed-tensor-v1 requires DJINN_REMOTE_TENSOR=1")
        if name == "model-v1" and env.get("DJINN_REMOTE_TENSOR", "0") != "0":
            raise ValueError("model-v1 does not expose remote tensor sessions")
        if any(env.get(flag, "0") == "1" for flag in
               ("DJINN_CPU_DECODE_COHORT", "DJINN_CUDA_DECODE_COHORT")):
            raise ValueError("named profiles do not qualify cohort batching")
    from .remote_tensor_contract import configured_max_bytes, configured_region_temporary_bytes
    max_bytes = configured_max_bytes(env) if remote else 0
    temporary = configured_region_temporary_bytes(env) if remote else 0
    return DeploymentProfile(name, v1, remote, serial, executor, max_bytes, temporary,
                             env.get("DJINN_REMOTE_REGION_PLAN_CACHE", "1") == "1",
                             tuple(env.get(k) for k in _PROFILE_ENV))


def configure_launch_profile(name, environ=None):
    """Set named-profile defaults; contradictory explicit flags are errors."""
    env = os.environ if environ is None else environ
    candidate = dict(env)
    candidate["DJINN_DEPLOYMENT_PROFILE"] = name
    if name != "compatibility":
        for key, value in (("DJINN_REQUEST_LIFETIME_V1", "1"),
                           ("DJINN_SERIALIZE_GPU_EXECUTION", "1"),
                           ("DJINN_REMOTE_TENSOR", "1" if name == "managed-tensor-v1" else "0")):
            candidate.setdefault(key, value)
    profile = configured_profile(candidate)
    for key in ("DJINN_DEPLOYMENT_PROFILE", "DJINN_REQUEST_LIFETIME_V1",
                "DJINN_SERIALIZE_GPU_EXECUTION", "DJINN_REMOTE_TENSOR"):
        if key in candidate:
            env[key] = candidate[key]
    return profile


def refusal_frame(profile, opcode, *, code="PROFILE_UNSUPPORTED", message=None):
    """Preserve the distinct legacy subgraph reply framing on refusal."""
    message = message or f"{opcode:#x} is outside {profile.name}"
    if opcode == MessageType.EXECUTE_SUBGRAPH:
        from djinn.wire.transport.protocol import SubgraphReplyType
        body = f"{code}: {message}".encode()
        return bytes([SubgraphReplyType.ERROR]) + len(body).to_bytes(4, "big") + body
    from .secure_serializer import SecureSerializer
    body = SecureSerializer.serialize_response(dict(
        status="error", code=code, message=message))
    return bytes([MessageType.ERROR]) + len(body).to_bytes(8, "big") + body
