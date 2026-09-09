"""Closed vocabularies used by state-census telemetry."""

from enum import Enum


class EvidenceLevel(str, Enum):
    """How a reported fact was established.

    AUTHORITY means the underlying runtime supplied the fact. OBSERVED means the
    collector measured it. DECLARED means an application or adapter asserted it.
    UNKNOWN is explicit missing evidence, never an inferred default.
    """

    AUTHORITATIVE = "authoritative"
    OBSERVED = "observed"
    DECLARED = "declared"
    UNKNOWN = "unknown"


class TerminalStatus(str, Enum):
    """Mutually exclusive disposition of one completed census run."""

    SUCCESS = "success"
    REPRODUCTION_FAILURE = "reproduction_failure"
    UNSUPPORTED = "unsupported"
    MEASUREMENT_FAILURE = "measurement_failure"
    PRIVACY_FAILURE = "privacy_failure"


class BoundaryPhase(str, Enum):
    """Coarse application phase at an explicit observation boundary."""

    SETUP = "setup"
    FORWARD = "forward"
    BACKWARD = "backward"
    OPTIMIZER = "optimizer"
    CHECKPOINT = "checkpoint"
    TEARDOWN = "teardown"
    APPLICATION = "application"
    UNKNOWN = "unknown"


class RootProvenance(str, Enum):
    """Mechanism that made a tensor root visible to the collector."""

    EXPLICIT = "explicit"
    MODULE_PARAMETER = "module_parameter"
    MODULE_BUFFER = "module_buffer"
    SUPPORTED_TRAVERSAL = "supported_traversal"
    ADAPTER = "adapter"
    UNKNOWN = "unknown"


class ReasonCode(str, Enum):
    """Stable machine-readable explanations for incomplete or failed records."""

    UNSUPPORTED_ROOT_TYPE = "unsupported_root_type"
    CYCLE_REFERENCE = "cycle_reference"
    UNSUPPORTED_MAPPING_KEY_TYPE = "unsupported_mapping_key_type"
    UNSUPPORTED_TENSOR_LAYOUT = "unsupported_tensor_layout"
    NATIVE_ALLOCATION_UNOBSERVABLE = "native_allocation_unobservable"
    BETWEEN_BOUNDARY_MUTATION_UNOBSERVABLE = "between_boundary_mutation_unobservable"
    BETWEEN_BOUNDARY_IDENTITY_REUSE_UNOBSERVABLE = "between_boundary_identity_reuse_unobservable"
    CALLER_QUIESCENCE_REQUIRED = "caller_quiescence_required"
    ALLOCATOR_DELTA_UNMATCHED = "allocator_delta_unmatched"
    STORAGE_IDENTITY_UNAVAILABLE = "storage_identity_unavailable"
    STORAGE_METADATA_CONFLICT = "storage_metadata_conflict"
    STORAGE_IDENTITY_UNCERTAIN = "storage_identity_uncertain"
    STORAGE_TOKEN_REUSED = "storage_token_reused"
    CONTENT_HASH_DISABLED = "content_hash_disabled"
    CONTENT_HASH_FAILED = "content_hash_failed"
    ROOT_TRAVERSAL_FAILED = "root_traversal_failed"
    REPRODUCTION_MISMATCH = "reproduction_mismatch"
    INSTRUMENTATION_DIVERGENCE = "instrumentation_divergence"
    PRIVACY_REDACTION = "privacy_redaction"
    INTERNAL_MEASUREMENT_ERROR = "internal_measurement_error"
    UNKNOWN = "unknown"
