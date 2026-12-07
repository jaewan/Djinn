"""Worker route policy shared by bootstrap, ingress and negotiation.

This describes deployment support, not storage ownership or replay authority.
The compatibility default preserves historical dispatch and its handler-level
refusals. Named profiles fail closed before decoding an unsupported request.
Importing this module neither imports a worker nor initializes CUDA.
"""
from dataclasses import dataclass
import os

from djinn.wire.transport.protocol import MessageType
from .choice_read import READ_SCHEMA

PROFILE_SCHEMA = "djinn.deployment-profile/1"
PROFILE_NAMES = ("compatibility", "managed-tensor-v1", "model-v1")
PLACEMENT_PROFILE = "model-v1-placement"
LAUNCH_PROFILES = (*PROFILE_NAMES, PLACEMENT_PROFILE)
# A serving preset of the model-v1 wire contract. Budgets remain operator supplied.
_PLACEMENT_SETTINGS = {
    "DJINN_V1_ACTIVATION_DIRECTIVES": "1",
    "DJINN_PARKED_PROBE": "1",
    "DJINN_PROBE_LAYER_KV": "1",
    "DJINN_TRANSIENT_PATCH_READ": "1",
    "DJINN_COMPUTE_PERSISTENT": "deferred",
    "DJINN_MEMORY_WAIT_MS": "400",
    "DJINN_TEXT_FIT_POLICY": "allocator",
    "DJINN_PARKED_READ_PREFETCH": "1",
}
# Startup-only guard for evaluation runs: refuse the compatibility profile.
REQUIRE_NAMED_ENV = "DJINN_REQUIRE_NAMED_PROFILE"
V1_ACTIVATION_ENV = "DJINN_V1_ACTIVATION_DIRECTIVES"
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
    MessageType.READ_STATE, MessageType.WRITE_STATE, MessageType.RELEASE_STATE, MessageType.RELEASE_ACTIVATION,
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
    "DJINN_COMPACT_LAST_LOGITS",
    "DJINN_MODEL_STEP_REQUIRED",
    "DJINN_DONOR_PREFIX_ENABLED",
    "DJINN_V1_ACTIVATION_DIRECTIVES",
    "DJINN_PATCH_GRID",
    "DJINN_PATCH_GRID_GROUPED_DISPLAY",
    "DJINN_PATCH_GRID_RESPONSIVE",
    "DJINN_KV_PHYSICAL_PLACEMENT",
    "DJINN_SERVING_PROFILE",
)


_PROFILE_ENV_KEYS = tuple(os.environ.encodekey(k) for k in _PROFILE_ENV)
_SERVING_PROFILE_INDEX = _PROFILE_ENV.index("DJINN_SERVING_PROFILE")
DEFAULT_PREPARATION_SLOTS = 4
DEFAULT_PREPARATION_BYTES = 4 << 30
_PREPARATION_FLAGS = ("DJINN_PREPARATION_SLOTS", "DJINN_PREPARATION_WINDOW_BYTES")
_PLACEMENT_FLAGS = tuple(k for k in _PLACEMENT_SETTINGS if k not in _PROFILE_ENV) + _PREPARATION_FLAGS
_PLACEMENT_KEYS = _PROFILE_ENV_KEYS + tuple(os.environ.encodekey(k) for k in _PLACEMENT_FLAGS)
_ENCODED = {}


def _encoded(configuration):
    """os.environ's stored form of a configuration tuple (None stays None)."""
    value = _ENCODED.get(configuration)
    if value is None:
        value = tuple(None if v is None else os.environ.encodevalue(v) for v in configuration)
        if len(_ENCODED) < 64:
            _ENCODED[configuration] = value
    return value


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
    preparation_slots: int = DEFAULT_PREPARATION_SLOTS
    preparation_bytes: int = DEFAULT_PREPARATION_BYTES

    @property
    def placement_reads(self):
        return self.configuration[_SERVING_PROFILE_INDEX] == PLACEMENT_PROFILE

    @property
    def v1_activation_directives(self) -> bool:
        """V1 requests may carry activation capture/patch directives (step 4b).

        Opt-in, recorded in the configuration (a change after startup is
        refused like any other profile setting)."""
        if not self.lifetime_v1 or self.name == "compatibility":
            return False
        return self.configuration[_PROFILE_ENV.index(V1_ACTIVATION_ENV)] == "1"

    def check_configuration(self, environ=None):
        if self.name == "compatibility":
            return
        if environ is None:
            # Runs on every request. Read os.environ's backing store directly:
            # the same values os.environ.get returns, without a key encode and
            # value decode per setting.
            data = getattr(os.environ, "_data", None)
            if type(data) is dict:
                keys = _PLACEMENT_KEYS if self.placement_reads else _PROFILE_ENV_KEYS
                if tuple(data.get(k) for k in keys) != _encoded(self.configuration):
                    raise ProfileConfigurationChanged("deployment profile configuration changed after startup")
                return
            environ = os.environ
        keys = _PROFILE_ENV + _PLACEMENT_FLAGS if self.placement_reads else _PROFILE_ENV
        if self.configuration != tuple(environ.get(k) for k in keys):
            raise ProfileConfigurationChanged("deployment profile configuration changed after startup")

    def activation_handle_control(self, opcode):
        return (opcode in (MessageType.RELEASE_STATE, MessageType.RELEASE_ACTIVATION)
                and self.name == "model-v1" and self.v1_activation_directives)

    def allows(self, opcode):
        if self.activation_handle_control(opcode):
            return True
        if self.name == "compatibility":
            return True  # Existing handlers retain their compatibility policy.
        return opcode in (_COMMON | (_REMOTE if self.name == "managed-tensor-v1" else _MODEL))

    @property
    def patch_grid(self):
        return (self.name == 'model-v1' and self.v1_activation_directives and self.serialized_gpu
                and self.configuration[_PROFILE_ENV.index('DJINN_PATCH_GRID')] == '1')

    @property
    def grouped_grid_display(self):
        return self.patch_grid and self.configuration[_PROFILE_ENV.index('DJINN_PATCH_GRID_GROUPED_DISPLAY')] == '1'

    @property
    def responsive_grid_display(self):
        return self.patch_grid and self.configuration[_PROFILE_ENV.index("DJINN_PATCH_GRID_RESPONSIVE")] == "1"

    def manifest(self):
        routes = {}
        for opcode in MessageType:
            if not self.allows(opcode):
                disposition = "profile_refused"
            elif opcode in _NOT_DISPATCHED:
                disposition = "not_dispatched"
            elif opcode in _INGRESS_REFUSED:
                disposition = "ingress_refused"
            elif self.activation_handle_control(opcode):
                disposition = "epoch_bound_activation_handles"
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
                      v1_activation_directives=self.v1_activation_directives,
                      serialized_gpu=self.serialized_gpu,
                      remote_model_qos=False,
                      model_execution="synchronous_only")
        if self.placement_reads:
            result["serving_profile"] = PLACEMENT_PROFILE
            result["placement_settings"] = dict(_PLACEMENT_SETTINGS)
            result["capture_preparation"] = "djinn.capture-preparation/1"
            result["preparation_limits"] = dict(slots=self.preparation_slots, window_bytes=self.preparation_bytes)
            result["idle_kv_placement"] = ["sync", "background", "auto"]
        if self.lifetime_v1 and self.allows(MessageType.EXECUTE_MODEL):
            result["semantic_kv"] = dict(
                schema="djinn.semantic-kv-context/1",
                prompt_delta="literal_append",
                prompt_full="verified_history_prefix",
                context="single_unpadded_tokens_default_positions",
                unverified_full_history="refuse",
                unverified_cache_history="refuse",
                missing_or_mismatched_output_cache="refuse",
                cache_layout="legacy_pairs_or_transformers_4_44_2_dynamic_cache",
                explicit_prompt_requires_semantic_phase=True,
            )
            if self.name == 'model-v1':
                if self.patch_grid:
                    from .patch_grid_contract import SCHEMA, MAX_BRANCHES
                    result['patch_grid'] = dict(schema=SCHEMA, max_branches=MAX_BRANCHES,
                        adapter='resident_gpt2_4.44.2_fp32_sdpa', position='last',
                        outputs=['display', 'rows', 'full'], donor_versions='required', joint_prepare=True,
                        grouped_display=self.grouped_grid_display, responsive_display=self.responsive_grid_display)
                configured = self.configuration[_PROFILE_ENV.index('DJINN_MODEL_STEP_REQUIRED')]
                result["model_step"] = dict(
                    schema="djinn.model-step/1", scope="single_live_worker",
                    required_for_semantic_kv=configured != '0',
                    ordering="one_outstanding_attempt_per_session",
                    retry="identical_serialized_request", response="bounded_retained_reply",
                    worker_restart="unknown", session_epoch_advance="close_and_reopen",
                    committed_open_receipt="djinn.model-step-version-only/1",
                )
                result['exact_version_read'] = dict(schema=READ_SCHEMA,
                    outputs=['last_token', 'choice'], retry='recheck_exact_version')
                prefix = self.configuration[_PROFILE_ENV.index('DJINN_DONOR_PREFIX_ENABLED')]
                result['continuation'] = dict(
                    schema='recipient-continuation/1',
                    donor_handle_only='qualified_resident_gpt2_4.44.2_eager_default_positions',
                    donor_prefix_recipes={'gpt2': 'transformers-4.44.2-eager',
                                          'opt': 'transformers-4.44.2-eager',
                                          'llama': 'transformers-4.44.2-eager-unscaled-rope'},
                    donor_execution='full_forward' if prefix == '0' else 'prefix',
                    unsupported_context='refuse',
                    capture_attempt=dict(schema='djinn.capture-attempt/1',
                        scope='single_live_worker_and_session',
                        ordering='one_outstanding_attempt_per_session',
                        retry='identical_serialized_request',
                        response='bounded_retained_reply',
                        closed_session='refuse', worker_restart='unknown'),
                )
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
    preset = env.get("DJINN_SERVING_PROFILE")
    slots, window_bytes = DEFAULT_PREPARATION_SLOTS, DEFAULT_PREPARATION_BYTES
    if preset is not None:
        if preset != PLACEMENT_PROFILE or name != "model-v1":
            raise ValueError(f"invalid serving profile {preset!r} for {name}")
        for key, required in _PLACEMENT_SETTINGS.items():
            if env.get(key) != required:
                raise ValueError(f"{preset} requires {key}={required}")
        slots, window_bytes = (int(env.get(k, default))
                               for k, default in zip(_PREPARATION_FLAGS, (slots, window_bytes)))
        if min(slots, window_bytes) < 1:
            raise ValueError("preparation slots and window bytes must be positive")
    if env.get(REQUIRE_NAMED_ENV, "0") == "1" and name == "compatibility":
        # Evaluation runs must not fall back to the legacy request routes
        # (ARCHITECTURE_20261130 step 1): refuse to start instead.
        raise ValueError(f"{REQUIRE_NAMED_ENV}=1 refuses the compatibility profile "
                         "(legacy request routes); set DJINN_DEPLOYMENT_PROFILE")
    v1 = env.get("DJINN_REQUEST_LIFETIME_V1", "0") == "1"
    if env.get("DJINN_LAUNCH_THREAD", "0") == "1" and not v1:
        # The launch thread enables the server's off-loop coordination, which
        # requires an explicit session per execution (V1 always has one).
        raise ValueError("DJINN_LAUNCH_THREAD=1 requires DJINN_REQUEST_LIFETIME_V1=1")
    serial = env.get("DJINN_SERIALIZE_GPU_EXECUTION", "1") not in ("0", "false", "False")
    remote = env.get("DJINN_REMOTE_TENSOR", "0") == "1" and v1 and serial
    executor = env.get("DJINN_REMOTE_REGION_EXECUTOR", "off")
    if name != "compatibility":
        if env.get('DJINN_MODEL_STEP_REQUIRED', '1') not in ('0', '1'):
            raise ValueError('DJINN_MODEL_STEP_REQUIRED must be 0 or 1')
        if env.get('DJINN_DONOR_PREFIX_ENABLED', '1') not in ('0', '1'):
            raise ValueError('DJINN_DONOR_PREFIX_ENABLED must be 0 or 1')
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
                             tuple(env.get(k) for k in (_PROFILE_ENV + _PLACEMENT_FLAGS if preset else _PROFILE_ENV)),
                             slots, window_bytes)


def configure_launch_profile(name, environ=None):
    """Set named-profile defaults; contradictory explicit flags are errors."""
    env = os.environ if environ is None else environ
    candidate = dict(env)
    if name == PLACEMENT_PROFILE:
        candidate["DJINN_SERVING_PROFILE"] = PLACEMENT_PROFILE
        name = "model-v1"
    if candidate.get("DJINN_SERVING_PROFILE") == PLACEMENT_PROFILE:
        for key, required in _PLACEMENT_SETTINGS.items():
            candidate.setdefault(key, required)
    candidate["DJINN_DEPLOYMENT_PROFILE"] = name
    if name != "compatibility":
        for key, value in (("DJINN_REQUEST_LIFETIME_V1", "1"),
                           ("DJINN_SERIALIZE_GPU_EXECUTION", "1"),
                           ("DJINN_REMOTE_TENSOR", "1" if name == "managed-tensor-v1" else "0")):
            candidate.setdefault(key, value)
    profile = configured_profile(candidate)
    if profile.placement_reads:
        env.update(_PLACEMENT_SETTINGS)
        env["DJINN_SERVING_PROFILE"] = PLACEMENT_PROFILE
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
