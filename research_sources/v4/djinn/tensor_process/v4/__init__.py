"""V4 certified data-plane primitives.

This package is intentionally side-by-side with V2 execution under the common
``ProcessAuthority``. A process bound to V4 cannot mutate through V2, and V4
does not reuse V2 continuation or receipt state.
"""

from .contract import (
    BatchCompatibility, CertifiedExecutable, ExecutableKind, ExecutionSlot,
    LifecycleTier, ProgramPlan, PublicationCandidate, RepresentationKind,
    ResourceBounds, TerminalCompletion, V2OracleExecutableAdapter,
)
from .slots import ExecutionSlotPool, SlotLeaseError
from .executor import V4ExecutionError, V4TransitionExecutor
from .certification import (
    BoundInputView, BoxedInputFrame, CertificationError, CertifiedLineage,
    CertifiedTorchExecutable, OutputOwnershipSpec, SealedArtifactManifest,
    StaticExecutableBinding, TensorPortSpec, V4Compiler,
    observed_toolchain_identity, seal_static_executable_binding,
)
from .qualification import (
    ArtifactQualificationPermit, ArtifactResourceQualification,
    FullPathQualificationCollector, QualificationError,
)
from .ingress import IngressError, ReceiverOwnedIngress, canonical_cpu_request_digest
from .state_identity import (
    StateIdentityError, paged_allocation_witness_digest,
    ring_allocation_witness_digest,
)
from .scheduler import ReadyQueueExecutor, ReadyRequest, SchedulerError
from .lifecycle import LifecycleError, LifecycleTierManager, TierImage
from .profiling import (
    ATTRIBUTION_V2_STAGE_NAMES, CAUSAL_HOST_SPAN_NAMES,
    TAX_ABLATION_HOST_SPAN_NAMES, CausalHostRecorder, HostSpan,
)
from .publication import (
    OutputArtifact as AuthorityOutputArtifact, OutputHandle, OutputView,
    PreparedPublication, PublicationError, V4Receipt, output_artifact_id,
)
from .effects import InferenceEffectExecutable
from .representations import AppendExtentRepresentation, Extent, RingRepresentation
from .transaction import (
    AttemptPermit, EffectOnceJournal, IntentKind, MovePermit, PersistentMap,
    PhysicalRootHandle, ProcessSnapshot, PUBLICATION_LOCK_ORDER, RequestRecord,
    RequestState, V4_EFFECT_ONCE_SAFETY_FUSE, causal_successor_root,
)
from .topology import DataTopology, StorageDescriptor, TensorViewDescriptor, describe_tensor_topology
from .backend import (
    LeaseDisposition, LeasePolicy, PhysicalCommitError,
    PreparedCandidateCustody, PreparedPhysicalCommit, V4AttemptAdmission,
    V4BackendBinding, V4BindingDescriptor, V4RepresentationBackend,
    require_v4_backend,
)
from .append_extent import (
    AppendExtentCandidate, AppendExtentResidencyArena, AppendExtentV4Error,
    CertifiedAppendExtent, CertifiedAppendExtentProducer,
)
from .ring import (
    CertifiedRingDelta, CertifiedRingDeltaProducer,
    ContiguousKVAttentionTransition, RingCandidate, RingResidencyArena,
    RingV4Error,
)
from .paged_kv import (
    PagedKVAttention, PagedKVAttentionTransition, PagedKVBlockPool,
    PagedKVCandidate, PagedKVError, PagedKVResidencyArena,
)
from .physical_a1 import (
    MATCHED_DRIVER_DIGEST, PhysicalA1Error, PhysicalTransitionWitness,
    PhysicalTransitionWitnessSink, execute_matched_ring_a1,
    stream_identity_class,
)
from .async_runtime import (
    AsyncRuntimeError, AsyncTransitionExecutor, AttemptResourceCustody,
    AuthorityAttemptContext,
    AuthorityCompletionPublisher,
    CompletedTransition, CompletionEnvelope, CompletionReactor,
    ExecutionLane, LaneQuarantined, ProgramArena, ResidencyArena,
    PublicationCleanupError, PublisherCommit, ResidencyFrontierError,
    ResidencyBindingDescriptor, ResidencyClassKey, ResidencyLease,
    IssuanceStrategy, IssuedTransition, SpecializedIssuanceStrategy,
    SubmissionFrame, TransitionCancelled, TransitionFuture,
)
from .transfer import (
    IngressBatch, ReceiverIngressHandle, StagedReceiverIngressHandle,
    TransferPoolAdmission,
    TransferEngine, TransferEngineError, TransferSchema,
)
from .text_arena import (
    SharedTextArena, SharedTextIdentity, SharedTextLease, TextArenaError,
)

__all__ = [
    "BatchCompatibility", "CertifiedExecutable", "ExecutableKind",
    "ExecutionSlot", "ExecutionSlotPool", "LifecycleTier", "ProgramPlan",
    "PublicationCandidate", "RepresentationKind", "ResourceBounds",
    "SlotLeaseError", "TerminalCompletion", "V2OracleExecutableAdapter",
    "V4ExecutionError", "V4TransitionExecutor",
    "BoundInputView", "BoxedInputFrame", "CertificationError",
    "CertifiedLineage", "CertifiedTorchExecutable",
    "OutputOwnershipSpec", "SealedArtifactManifest", "StaticExecutableBinding",
    "TensorPortSpec",
    "V4Compiler", "observed_toolchain_identity", "seal_static_executable_binding",
    "ArtifactQualificationPermit", "ArtifactResourceQualification",
    "QualificationError",
    "FullPathQualificationCollector",
    "IngressError", "ReceiverOwnedIngress", "canonical_cpu_request_digest",
    "StateIdentityError", "paged_allocation_witness_digest",
    "ring_allocation_witness_digest",
    "ReadyQueueExecutor", "ReadyRequest", "SchedulerError",
    "LifecycleError", "LifecycleTierManager", "TierImage",
    "ATTRIBUTION_V2_STAGE_NAMES",
    "CAUSAL_HOST_SPAN_NAMES", "TAX_ABLATION_HOST_SPAN_NAMES",
    "CausalHostRecorder", "HostSpan",
    "AuthorityOutputArtifact", "OutputHandle", "OutputView",
    "PreparedPublication", "PublicationError", "V4Receipt",
    "output_artifact_id",
    "InferenceEffectExecutable",
    "AppendExtentRepresentation", "Extent", "RingRepresentation",
    "AttemptPermit", "EffectOnceJournal", "IntentKind", "MovePermit",
    "PersistentMap", "PhysicalRootHandle",
    "ProcessSnapshot", "PUBLICATION_LOCK_ORDER", "RequestRecord", "RequestState",
    "V4_EFFECT_ONCE_SAFETY_FUSE", "causal_successor_root",
    "DataTopology", "StorageDescriptor", "TensorViewDescriptor",
    "describe_tensor_topology",
    "V4AttemptAdmission", "V4BackendBinding", "V4BindingDescriptor", "V4RepresentationBackend",
    "require_v4_backend", "LeaseDisposition", "LeasePolicy",
    "PhysicalCommitError", "PreparedCandidateCustody",
    "PreparedPhysicalCommit",
    "AppendExtentCandidate", "AppendExtentResidencyArena", "AppendExtentV4Error",
    "CertifiedAppendExtent", "CertifiedAppendExtentProducer",
    "CertifiedRingDelta", "CertifiedRingDeltaProducer",
    "ContiguousKVAttentionTransition", "RingCandidate", "RingResidencyArena",
    "RingV4Error",
    "PagedKVAttention", "PagedKVAttentionTransition", "PagedKVBlockPool",
    "PagedKVCandidate", "PagedKVError", "PagedKVResidencyArena",
    "AsyncRuntimeError", "AsyncTransitionExecutor", "AttemptResourceCustody",
    "AuthorityAttemptContext",
    "AuthorityCompletionPublisher",
    "CompletedTransition", "CompletionEnvelope", "CompletionReactor",
    "ExecutionLane", "LaneQuarantined", "ProgramArena", "ResidencyArena",
    "PublisherCommit",
    "PublicationCleanupError", "ResidencyFrontierError",
    "ResidencyBindingDescriptor", "ResidencyClassKey", "ResidencyLease",
    "IssuanceStrategy", "IssuedTransition", "SpecializedIssuanceStrategy",
    "SubmissionFrame", "TransitionCancelled", "TransitionFuture",
    "execute_matched_ring_a1", "MATCHED_DRIVER_DIGEST", "PhysicalA1Error",
    "PhysicalTransitionWitness", "PhysicalTransitionWitnessSink",
    "stream_identity_class",
    "IngressBatch", "ReceiverIngressHandle",
    "StagedReceiverIngressHandle", "TransferPoolAdmission",
    "TransferEngine", "TransferEngineError", "TransferSchema",
    "SharedTextArena", "SharedTextIdentity", "SharedTextLease", "TextArenaError",
]
