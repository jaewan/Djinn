"""The coherent Tensor Process kernel.

Only the canonical authority contract is imported eagerly. Substrate
experiments remain available through explicit lazy exports so importing the
client-side contract does not initialize training, artifact, or ring stacks.
"""

# This module is an intentional compatibility re-export surface. Lazy exports
# keep optional substrates cold; eager canonical names remain public imports.
# ruff: noqa: F401

from importlib import import_module

from .authority import (
    AdoptionReceipt,
    ProcessAuthority,
    ProcessAuthorityError,
    ProcessCapability,
    ProcessDetached,
    ProcessNotFound,
    ProcessPlacementError,
    StaleProcessCapability,
    VerifiedAdvanceEnvelope,
    generate_process_token,
)
from .captured_selective import CapturedSelectiveProgram
from .process_state import (
    AdmittedRequest,
    CommittedStateToken,
    PreparedTransition,
    ProcessStateDescription,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
    validate_state_description,
    validate_state_token,
)
from .routed_backend import RoutedProcessStateBackend, RoutedStateHandle


_CANONICAL_EXPORTS = (
    "AdmittedRequest",
    "AdoptionReceipt",
    "CommittedStateToken",
    "CapturedSelectiveProgram",
    "PreparedTransition",
    "ProcessAuthority",
    "ProcessAuthorityError",
    "ProcessCapability",
    "ProcessDetached",
    "ProcessNotFound",
    "ProcessPlacementError",
    "ProcessStateDescription",
    "ReleaseReceipt",
    "RoutedProcessStateBackend",
    "RoutedStateHandle",
    "SeedResult",
    "StateVersionToken",
    "StaleProcessCapability",
    "VerifiedAdvanceEnvelope",
    "generate_process_token",
    "validate_state_description",
    "validate_state_token",
)

# Compatibility exports for reviewed but not yet canonical substrate modules.
# Keeping the table explicit makes API growth auditable and avoids module-level
# imports that previously added roughly 700 MiB RSS to a contract-only import.
_LAZY_EXPORTS = {
    "ResidentKVError": ("resident_kv", "ResidentKVError"),
    "ResidentKVProcessAdapter": ("resident_kv", "ResidentKVProcessAdapter"),
    "ArtifactError": ("artifact", "ArtifactError"),
    "ArtifactLease": ("artifact", "ArtifactLease"),
    "ArtifactManifest": ("artifact", "ArtifactManifest"),
    "ArtifactReference": ("artifact", "ArtifactReference"),
    "ArtifactStore": ("artifact", "ArtifactStore"),
    "ExplicitWeightProgram": ("artifact", "ExplicitWeightProgram"),
    "RingArtifactExecutionLease": ("ring_artifact", "RingArtifactExecutionLease"),
    "RingArtifactPlacement": ("ring_artifact", "RingArtifactPlacement"),
    "TextBorrowToken": ("ring_artifact", "TextBorrowToken"),
    "PipelineTextBorrowToken": ("ring_artifact", "PipelineTextBorrowToken"),
    "ArtifactPlacementPlan": ("placement_plan", "ArtifactPlacementPlan"),
    "PlacementRegion": ("placement_plan", "PlacementRegion"),
    "PlacementStorage": ("placement_plan", "PlacementStorage"),
    "ArtifactPipelineExecutable": ("artifact_executable", "ArtifactPipelineExecutable"),
    "ArtifactPipelineStage": ("artifact_executable", "ArtifactPipelineStage"),
    "ArtifactTransactionExecutable": ("artifact_executable", "ArtifactTransactionExecutable"),
    "ExecutableTensorSpec": ("artifact_executable", "ExecutableTensorSpec"),
    "ExportedArtifactExecutable": ("artifact_executable", "ExportedArtifactExecutable"),
    "RegionContract": ("artifact_executable", "RegionContract"),
    "RegionTensorSpec": ("artifact_executable", "RegionTensorSpec"),
    "ARTIFACT_ACTIVATION_SCHEMA": ("artifact_process", "ARTIFACT_ACTIVATION_SCHEMA"),
    "ArtifactActivationAttempt": ("artifact_process", "ArtifactActivationAttempt"),
    "ArtifactActivationProcessEngine": ("artifact_process", "ArtifactActivationProcessEngine"),
    "ArtifactProcessError": ("artifact_process", "ArtifactProcessError"),
    "build_artifact_activation_seed": ("artifact_process", "build_artifact_activation_seed"),
    "DeviceResourceLedger": ("resources", "DeviceResourceLedger"),
    "ResourceAdmissionError": ("resources", "ResourceAdmissionError"),
    "ResourceBundle": ("resources", "ResourceBundle"),
    "ResourceLease": ("resources", "ResourceLease"),
    "ResourceRequest": ("resources", "ResourceRequest"),
    "PortRole": ("transaction_contract", "PortRole"),
    "TensorPort": ("transaction_contract", "TensorPort"),
    "TransactionContract": ("transaction_contract", "TransactionContract"),
    "TransactionContractError": ("transaction_contract", "TransactionContractError"),
    "TransactionResources": ("transaction_contract", "TransactionResources"),
    "TransitionLease": ("transition_lease", "TransitionLease"),
    "TransitionLeaseError": ("transition_lease", "TransitionLeaseError"),
    "WorkingSetEvidence": ("transition_lease", "WorkingSetEvidence"),
    "ProcessImage": ("process_image", "ProcessImage"),
    "ProcessImageError": ("process_image", "ProcessImageError"),
    "TensorProcessProgram": ("process_image", "TensorProcessProgram"),
    "TENSOR_HEAP_SCHEMA": ("tensor_heap", "TENSOR_HEAP_SCHEMA"),
    "TensorHeap": ("tensor_heap", "TensorHeap"),
    "TensorHeapAttempt": ("tensor_heap", "TensorHeapAttempt"),
    "TensorHeapError": ("tensor_heap", "TensorHeapError"),
    "TensorHeapRoot": ("tensor_heap", "TensorHeapRoot"),
    "TensorHeapPhysicalCoverage": ("tensor_heap", "TensorHeapPhysicalCoverage"),
    "TensorHeapTrainingCandidate": ("tensor_heap", "TensorHeapTrainingCandidate"),
    "PreparedTensorHeapSuccessor": ("tensor_heap", "PreparedTensorHeapSuccessor"),
    "TensorHeapProcessEngine": ("tensor_heap_engine", "TensorHeapProcessEngine"),
    "TensorHeapProcessError": ("tensor_heap_engine", "TensorHeapProcessError"),
    "TextArenaBorrowToken": ("text_arena", "TextArenaBorrowToken"),
    "TextArenaExecutionLease": ("text_arena", "TextArenaExecutionLease"),
    "TextArenaPlacement": ("text_arena", "TextArenaPlacement"),
    "ResidentTextArenaPlacement": ("text_arena", "ResidentTextArenaPlacement"),
    "TextPlacement": ("text_placement", "TextPlacement"),
    "TextPlacementCapability": ("text_placement", "TextPlacementCapability"),
    "TextPlacementIdentity": ("text_placement", "TextPlacementIdentity"),
    "PreparedTrainingStep": ("training_heap_adapter", "PreparedTrainingStep"),
    "prepare_training_step": ("training_heap_adapter", "prepare_training_step"),
    "admit": ("admission", "admit"),
    "compile": ("admission", "compile"),
    "DirectControllerError": ("direct_controller", "DirectControllerError"),
    "DirectTransactionController": ("direct_controller", "DirectTransactionController"),
    "TrainingCompilation": ("training_executable", "TrainingCompilation"),
    "TrainingCompilerBoundaryError": ("training_executable", "TrainingCompilerBoundaryError"),
    "TrainingStepContract": ("training_executable", "TrainingStepContract"),
    "TrainingStepExecutable": ("training_executable", "TrainingStepExecutable"),
    "TrainingStepResult": ("training_executable", "TrainingStepResult"),
    "TrainingTensorSpec": ("training_executable", "TrainingTensorSpec"),
    "compile_training_step": ("training_executable", "compile_training_step"),
    "OFFLINE_PROCESS_IMAGE_SCHEMA": ("offline_process_image", "OFFLINE_PROCESS_IMAGE_SCHEMA"),
    "OFFLINE_TERMINAL_STATE": ("offline_process_image", "OFFLINE_TERMINAL_STATE"),
    "OfflineAdmissionAttestation": ("offline_process_image", "OfflineAdmissionAttestation"),
    "OfflineProcessImageCatalog": ("offline_process_image", "OfflineProcessImageCatalog"),
    "OfflineProcessImageError": ("offline_process_image", "OfflineProcessImageError"),
    "OfflineProcessImagePackage": ("offline_process_image", "OfflineProcessImagePackage"),
    "OfflineProgramKind": ("offline_process_image", "OfflineProgramKind"),
    "OfflineResourceEnvelope": ("offline_process_image", "OfflineResourceEnvelope"),
    "build_offline_training_process_image": ("offline_process_image", "build_offline_training_process_image"),
    "canonical_graph": ("offline_process_image", "canonical_graph"),
    "load_offline_process_image_package": ("offline_process_image", "load_offline_process_image_package"),
    "reconstruct_graph": ("offline_process_image", "reconstruct_graph"),
    "reconstruct_training_graphs": ("offline_process_image", "reconstruct_training_graphs"),
    "CompletionFence": ("state_engine", "CompletionFence"),
    "CudaCompletionFence": ("state_engine", "CudaCompletionFence"),
    "FunctionalReplaceStateEngine": ("state_engine", "FunctionalReplaceStateEngine"),
    "ImmediateCompletionFence": ("state_engine", "ImmediateCompletionFence"),
    "ResidentAttempt": ("state_engine", "ResidentAttempt"),
    "ResidentStateEngine": ("state_engine", "ResidentStateEngine"),
    "ResidentStateEngineError": ("state_engine", "ResidentStateEngineError"),
    "await_resident_attempt": ("state_engine", "await_resident_attempt"),
    "completion_fence_for": ("state_engine", "completion_fence_for"),
    "validate_resident_attempt": ("state_engine", "validate_resident_attempt"),
    "AppendExtentProcessStateBackend": (
        "resident_backend", "AppendExtentProcessStateBackend",
    ),
    "AppendExtentStateHandle": ("resident_backend", "AppendExtentStateHandle"),
    "ResidentBackendCollision": ("resident_backend", "ResidentBackendCollision"),
    "ResidentBackendError": ("resident_backend", "ResidentBackendError"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = list(_CANONICAL_EXPORTS) + list(_LAZY_EXPORTS)
