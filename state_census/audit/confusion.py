"""Storage-level confusion accounting for the bounded Djinn mini-audit."""

from typing import Callable, Dict, Iterable, List, Tuple

from .decisions import TargetMatchStatus, normalize_storage_decisions
from .evidence import derive_joint_drop_trial
from .inventory import automatic_lifecycle_classifier_is_wired
from .protocol import (
    AuditManifest,
    BoundaryInventory,
    ClassifierDecisionRecord,
    ReplayTrialRecord,
)

from .records import (
    AuditDecision,
    ClassifierEvidence,
    ConfusionSummary,
    ErrorMetric,
    JointDropTrial,
    LivenessLabel,
    PredictedSegment,
    ReplayVerdict,
    ShareabilityLabel,
    StorageAuditCase,
)


def _metric(
    cases: List[StorageAuditCase],
    eligible: Callable[[StorageAuditCase], bool],
    error: Callable[[StorageAuditCase], bool],
) -> ErrorMetric:
    eligible_cases = [case for case in cases if eligible(case)]
    error_cases = [case for case in eligible_cases if error(case)]
    return ErrorMetric(
        error_objects=len(error_cases),
        eligible_objects=len(eligible_cases),
        error_bytes=sum(case.nbytes for case in error_cases),
        eligible_bytes=sum(case.nbytes for case in eligible_cases),
    )


BoundaryKey = Tuple[str, str, str, str]


def _joint_metric(
    cases_by_boundary: Dict[BoundaryKey, Dict[str, StorageAuditCase]],
    trials: List[JointDropTrial],
) -> ErrorMetric:
    eligible_objects = 0
    eligible_bytes = 0
    error_objects = 0
    error_bytes = 0
    seen = set()
    for trial in trials:
        boundary_key = (
            trial.application_id,
            trial.lineage_id,
            trial.run_id,
            trial.boundary_id,
        )
        if boundary_key in seen:
            raise ValueError("duplicate joint-drop trial for one application boundary")
        seen.add(boundary_key)
        boundary_cases = cases_by_boundary.get(boundary_key)
        if boundary_cases is None:
            raise ValueError("joint-drop trial references an unknown boundary")
        predicted_drop_ids = {
            storage_id
            for storage_id, case in boundary_cases.items()
            if case.prediction is PredictedSegment.STACK
            and case.classifier_evidence
            is ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
        }
        if set(trial.storage_ids) != predicted_drop_ids:
            raise ValueError("joint-drop trial must cover the complete predicted-drop set")
        if (
            not trial.supported_transition
            or not trial.complete_matrix
            or trial.verdict is ReplayVerdict.INCONCLUSIVE
        ):
            continue
        group_bytes = sum(boundary_cases[storage_id].nbytes for storage_id in trial.storage_ids)
        eligible_objects += 1
        eligible_bytes += group_bytes
        if trial.verdict in (ReplayVerdict.DIFFERENT, ReplayVerdict.EXECUTION_ERROR):
            error_objects += 1
            error_bytes += group_bytes
    return ErrorMetric(error_objects, eligible_objects, error_bytes, eligible_bytes)


def summarize_confusion(
    cases: Iterable[StorageAuditCase],
    joint_drop_records: Iterable[ReplayTrialRecord] = (),
    manifests: Iterable[AuditManifest] = (),
    decision_records: Iterable[ClassifierDecisionRecord] = (),
    boundary_inventories: Iterable[BoundaryInventory] = (),
) -> ConfusionSummary:
    """Compute soundness errors over unique storage epochs.

    Repeated storage IDs at different boundaries remain observations, but they
    must be reduced within application before any cross-application claim.
    """

    materialized = list(cases)
    raw_joint_records = list(joint_drop_records)
    raw_decisions = list(decision_records)
    inventories = list(boundary_inventories)
    keys = [
        (
            case.application_id,
            case.lineage_id,
            case.run_id,
            case.boundary_id,
            case.storage_id,
        )
        for case in materialized
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate storage case at one application boundary")
    decision_keys = [
        (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
            record.decision.decision_id,
        )
        for record in raw_decisions
    ]
    if len(set(decision_keys)) != len(decision_keys):
        raise ValueError("duplicate raw classifier decision in one boundary")

    auto = lambda case: (
        case.classifier_evidence is ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
    )
    share_capable = lambda case: case.classifier_evidence in (
        ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION,
        ClassifierEvidence.WIRED_SHARE_ACTION,
    )
    supported = lambda case: case.supported_transition and case.classifier_target_matched
    required = lambda case: (
        supported(case) and auto(case) and case.liveness is LivenessLabel.REQUIRED
    )
    nonshareable = lambda case: (
        supported(case)
        and share_capable(case)
        and case.shareability is ShareabilityLabel.NONSHAREABLE_OR_SCOPE_INVALID
    )
    removable = lambda case: (
        supported(case) and auto(case) and case.liveness is LivenessLabel.REMOVABLE
    )

    fdrop = _metric(materialized, required, lambda case: case.prediction is PredictedSegment.STACK)
    ftext = _metric(materialized, nonshareable, lambda case: case.prediction is PredictedSegment.TEXT)
    fkeep = _metric(materialized, removable, lambda case: case.prediction is not PredictedSegment.STACK)
    unsafe_unknown = lambda case: (
        (
            case.prediction is PredictedSegment.STACK
            and auto(case)
            and (
                not case.supported_transition
                or not case.classifier_target_matched
                or case.liveness is LivenessLabel.UNKNOWN
            )
        )
        or (
            case.prediction is PredictedSegment.TEXT
            and share_capable(case)
            and (
                not case.supported_transition
                or not case.classifier_target_matched
                or case.shareability is ShareabilityLabel.UNKNOWN
            )
        )
    )
    fail_closed = _metric(
        materialized,
        unsafe_unknown,
        lambda case: True,
    )

    cases_by_boundary: Dict[BoundaryKey, Dict[str, StorageAuditCase]] = {}
    for case in materialized:
        boundary_key = (
            case.application_id,
            case.lineage_id,
            case.run_id,
            case.boundary_id,
        )
        cases_by_boundary.setdefault(boundary_key, {})[case.storage_id] = case

    decisions_by_boundary: Dict[BoundaryKey, List[ClassifierDecisionRecord]] = {}
    for record in raw_decisions:
        key = (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
        )
        decisions_by_boundary.setdefault(key, []).append(record)
    inventory_by_boundary = {}
    for inventory in inventories:
        key = (
            inventory.application_id,
            inventory.lineage_id,
            inventory.run_id,
            inventory.boundary_id,
        )
        if key in inventory_by_boundary:
            raise ValueError("duplicate frozen boundary inventory")
        inventory_by_boundary[key] = inventory

    manifest_by_lineage = {}
    expected_boundary_keys = set()
    for manifest in manifests:
        manifest_key = (manifest.application_id, manifest.lineage_id)
        if manifest_key in manifest_by_lineage:
            raise ValueError("duplicate manifest for one application lineage")
        manifest_by_lineage[manifest_key] = manifest
        expected_boundary_keys.update(
            (manifest.application_id, manifest.lineage_id, run_id, boundary_id)
            for run_id in manifest.run_ids
            for boundary_id in manifest.boundary_ids
        )

    observed_boundary_keys = set(cases_by_boundary) | set(decisions_by_boundary)
    missing_inventory_keys = expected_boundary_keys - set(inventory_by_boundary)
    unexpected_observed_keys = observed_boundary_keys - expected_boundary_keys
    universe_complete = (
        not unexpected_observed_keys
        and set(inventory_by_boundary) == expected_boundary_keys
    )
    for boundary_key in expected_boundary_keys & set(inventory_by_boundary):
        inventory = inventory_by_boundary[boundary_key]
        application_id, lineage_id, run_id, boundary_id = boundary_key
        manifest = manifest_by_lineage[(application_id, lineage_id)]
        manifest_digest = manifest.canonical_sha256
        case_ids = set(cases_by_boundary.get(boundary_key, {}))
        decision_ids = {
            record.decision.decision_id
            for record in decisions_by_boundary.get(boundary_key, ())
        }
        if case_ids != set(inventory.rooted_storage_ids):
            universe_complete = False
        if decision_ids != set(inventory.raw_decision_ids):
            universe_complete = False
        if inventory.audit_manifest_digest != manifest_digest:
            universe_complete = False
        if any(
            case.audit_manifest_digest != manifest_digest
            for case in cases_by_boundary.get(boundary_key, {}).values()
        ):
            universe_complete = False
        if any(
            record.audit_manifest_digest != manifest_digest
            for record in decisions_by_boundary.get(boundary_key, ())
        ):
            universe_complete = False
        decision_by_id = {
            record.decision.decision_id: record
            for record in decisions_by_boundary.get(boundary_key, ())
        }
        claimed_decision_ids = set()
        for case in cases_by_boundary.get(boundary_key, {}).values():
            source_ids = set(case.source_decision_ids)
            if (
                not source_ids
                or source_ids & claimed_decision_ids
                or not source_ids.issubset(decision_by_id)
            ):
                universe_complete = False
                continue
            claimed_decision_ids.update(source_ids)
            normalized = normalize_storage_decisions(
                decision_by_id[decision_id].decision
                for decision_id in case.source_decision_ids
            )
            if (
                normalized.storage_id not in (None, case.storage_id)
                or normalized.prediction is not case.prediction
                or normalized.classifier_evidence is not case.classifier_evidence
                or (
                    normalized.target_status is TargetMatchStatus.MATCHED_STORAGE
                )
                is not case.classifier_target_matched
            ):
                universe_complete = False
        matched_decision_ids = {
            decision_id
            for decision_id, record in decision_by_id.items()
            if record.decision.target_status is TargetMatchStatus.MATCHED_STORAGE
        }
        if not matched_decision_ids.issubset(claimed_decision_ids):
            universe_complete = False
        text_cases = [
            case
            for case in cases_by_boundary.get(boundary_key, {}).values()
            if case.prediction is PredictedSegment.TEXT
            and case.classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
        ]
        case_share_groups = {}
        case_members_by_group = {}
        for case in text_cases:
            if case.share_group_id is None:
                universe_complete = False
                continue
            existing = case_share_groups.setdefault(
                case.share_group_id, case.share_group_storage_ids
            )
            if existing != case.share_group_storage_ids:
                universe_complete = False
            case_members_by_group.setdefault(case.share_group_id, set()).add(
                case.storage_id
            )
        inventory_share_groups = {
            group.group_id: group.storage_ids
            for group in inventory.share_action_groups
        }
        contract_share_groups = {
            contract.group_id: contract.storage_ids
            for contract in manifest.share_group_contracts
            if contract.owner_run_id == run_id
            and contract.boundary_id == boundary_id
        }
        if (
            case_share_groups != inventory_share_groups
            or inventory_share_groups != contract_share_groups
        ):
            universe_complete = False
        for group_id, storage_ids in contract_share_groups.items():
            if case_members_by_group.get(group_id, set()) != set(storage_ids):
                universe_complete = False

    records_by_boundary: Dict[BoundaryKey, List[ReplayTrialRecord]] = {}
    for record in raw_joint_records:
        boundary_key = (
            record.application_id,
            record.lineage_id,
            record.run_id,
            record.boundary_id,
        )
        if boundary_key not in cases_by_boundary:
            raise ValueError("joint-drop record references an unknown boundary")
        records_by_boundary.setdefault(boundary_key, []).append(record)

    predicted_ids_by_boundary = {
        boundary_key: tuple(
            sorted(
                storage_id
                for storage_id, case in boundary_cases.items()
                if case.prediction is PredictedSegment.STACK
                and case.classifier_evidence
                is ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
            )
        )
        for boundary_key, boundary_cases in cases_by_boundary.items()
    }
    predicted_ids_by_boundary = {
        key: value for key, value in predicted_ids_by_boundary.items() if value
    }
    unexpected_record_boundaries = set(records_by_boundary) - set(predicted_ids_by_boundary)
    if unexpected_record_boundaries:
        raise ValueError("joint-drop record has no wired predicted-drop set")

    trials = []
    for boundary_key, storage_ids in predicted_ids_by_boundary.items():
        application_id, lineage_id, run_id, boundary_id = boundary_key
        manifest = manifest_by_lineage.get((application_id, lineage_id))
        if manifest is None:
            continue
        boundary_cases = cases_by_boundary[boundary_key]
        trials.append(
            derive_joint_drop_trial(
                manifest=manifest,
                run_id=run_id,
                boundary_id=boundary_id,
                storage_ids=storage_ids,
                trials=records_by_boundary.get(boundary_key, ()),
                supported_transition=all(
                    boundary_cases[storage_id].supported_transition
                    for storage_id in storage_ids
                ),
            )
        )
    joint_drop = _joint_metric(cases_by_boundary, trials)

    trial_boundaries = {
        (trial.application_id, trial.lineage_id, trial.run_id, trial.boundary_id)
        for trial in trials
        if trial.supported_transition
        and trial.complete_matrix
        and trial.verdict is not ReplayVerdict.INCONCLUSIVE
    }
    predicted_drop_boundaries = {
        (case.application_id, case.lineage_id, case.run_id, case.boundary_id)
        for case in materialized
        if case.prediction is PredictedSegment.STACK
        and case.classifier_evidence
        is ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
    }
    missing_joint = len(predicted_drop_boundaries - trial_boundaries)
    not_wired = sum(
        case.classifier_evidence is ClassifierEvidence.NOT_WIRED
        for case in materialized
    )
    dormant = sum(
        case.classifier_evidence is ClassifierEvidence.DIRECT_DORMANT_HEURISTIC
        for case in materialized
    )
    wired_drop_actions = sum(
        case.prediction is PredictedSegment.STACK and auto(case)
        for case in materialized
    )
    wired_share_actions = sum(
        case.prediction is PredictedSegment.TEXT and share_capable(case)
        for case in materialized
    )
    unresolved_statuses = {
        TargetMatchStatus.UNMATCHED,
        TargetMatchStatus.UNSUPPORTED,
        TargetMatchStatus.ALIAS_CONFLICT,
    }
    unsafe_unresolved_auto = sum(
        record.decision.prediction is PredictedSegment.STACK
        and record.decision.classifier_evidence
        is ClassifierEvidence.WIRED_AUTOMATIC_LIFECYCLE_ACTION
        and record.decision.target_status in unresolved_statuses
        for record in raw_decisions
    )
    unsafe_unresolved_text = sum(
        record.decision.prediction is PredictedSegment.TEXT
        and record.decision.classifier_evidence is ClassifierEvidence.WIRED_SHARE_ACTION
        and record.decision.target_status in unresolved_statuses
        for record in raw_decisions
    )

    automatic_reasons = []
    text_reasons = []
    if fdrop.error_objects:
        automatic_reasons.append("required storage was assigned the drop action")
    if joint_drop.error_objects:
        automatic_reasons.append("joint replay of the complete predicted-drop set diverged")
    if ftext.error_objects:
        text_reasons.append(
            "nonshareable or incorrectly scoped storage was assigned the share action"
        )
    automatic_fail_closed = any(
        unsafe_unknown(case)
        and case.prediction is PredictedSegment.STACK
        and auto(case)
        for case in materialized
    )
    text_fail_closed = any(
        unsafe_unknown(case)
        and case.prediction is PredictedSegment.TEXT
        and share_capable(case)
        for case in materialized
    )
    if automatic_fail_closed:
        automatic_reasons.append("unknown or unsupported storage received a drop action")
    if unsafe_unresolved_auto:
        automatic_reasons.append("a wired drop action has an unresolved classifier target")
    if text_fail_closed:
        text_reasons.append("unknown or unsupported storage received a share action")
    if unsafe_unresolved_text:
        text_reasons.append("a wired share action has an unresolved classifier target")

    if automatic_reasons:
        automatic_decision = AuditDecision.STOP_AND_FIX
    elif not automatic_lifecycle_classifier_is_wired() or not_wired or dormant:
        automatic_decision = AuditDecision.REMOVE_OR_NARROW_NOT_WIRED
        automatic_reasons.append(
            "the frozen runtime did not produce a general automatic lifecycle action"
        )
    elif missing_joint:
        automatic_decision = AuditDecision.INCONCLUSIVE
        automatic_reasons.append(
            "one or more predicted-drop sets lack joint differential replay"
        )
    elif wired_drop_actions == 0:
        automatic_decision = AuditDecision.INCONCLUSIVE
        automatic_reasons.append("no wired automatic drop action was exposed")
    else:
        automatic_decision = AuditDecision.NO_OBSERVED_SOUNDNESS_ERROR
        automatic_reasons.append("no automatic drop soundness error was observed")

    if text_reasons:
        text_decision = AuditDecision.STOP_AND_FIX
    elif wired_share_actions == 0:
        text_decision = AuditDecision.INCONCLUSIVE
        text_reasons.append("no wired Text share action was exposed")
    elif not universe_complete:
        text_decision = AuditDecision.INCONCLUSIVE
        text_reasons.append(
            "collector storages and raw runtime actions lack a closed boundary inventory"
        )
    else:
        text_decision = AuditDecision.NO_OBSERVED_SOUNDNESS_ERROR
        text_reasons.append("no wired Text sharing soundness error was observed")

    precedence = {
        AuditDecision.STOP_AND_FIX: 3,
        AuditDecision.REMOVE_OR_NARROW_NOT_WIRED: 2,
        AuditDecision.INCONCLUSIVE: 1,
        AuditDecision.NO_OBSERVED_SOUNDNESS_ERROR: 0,
    }
    decision = max((automatic_decision, text_decision), key=precedence.get)
    reasons = automatic_reasons + text_reasons

    return ConfusionSummary(
        fdrop=fdrop,
        ftext=ftext,
        fkeep=fkeep,
        fail_closed_violations=fail_closed,
        joint_drop_failures=joint_drop,
        total_cases=len(materialized),
        supported_cases=sum(case.supported_transition for case in materialized),
        unknown_liveness_cases=sum(case.liveness is LivenessLabel.UNKNOWN for case in materialized),
        unknown_shareability_cases=sum(
            case.shareability is ShareabilityLabel.UNKNOWN for case in materialized
        ),
        classifier_not_wired_cases=not_wired,
        dormant_classifier_cases=dormant,
        wired_drop_actions=wired_drop_actions,
        wired_share_actions=wired_share_actions,
        missing_joint_drop_boundaries=missing_joint,
        boundary_universe_complete=universe_complete,
        missing_boundary_inventories=len(
            missing_inventory_keys | unexpected_observed_keys
        ),
        unsafe_unresolved_actions=unsafe_unresolved_auto + unsafe_unresolved_text,
        automatic_lifecycle_decision=automatic_decision,
        text_sharing_decision=text_decision,
        decision=decision,
        decision_reasons=tuple(reasons),
        audit_manifest_digests=tuple(
            sorted(
                manifest.canonical_sha256
                for manifest in manifest_by_lineage.values()
            )
        ),
    )
