"""Strict loader for the frozen mini-audit workload selection."""

from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from .inventory import FROZEN_CLASSIFIER_COMMIT


class WorkloadManifestError(ValueError):
    """Raised when the selection JSON is not the frozen, strict schema."""


_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _object_without_duplicate_keys(pairs: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise WorkloadManifestError("duplicate JSON field {!r}".format(key))
        result[key] = value
    return result


def _require_exact_fields(
    payload: Mapping[str, Any],
    *,
    required: Tuple[str, ...],
    optional: Tuple[str, ...] = (),
    path: str,
) -> None:
    supplied = set(payload)
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - supplied)
    extra = sorted(supplied - allowed)
    if missing or extra:
        raise WorkloadManifestError(
            "{} fields do not match schema; missing={}, extra={}".format(
                path, missing, extra
            )
        )


def _nonempty_string(value: Any, path: str) -> str:
    if type(value) is not str or not value:
        raise WorkloadManifestError("{} must be a non-empty string".format(path))
    return value


def _string_tuple(value: Any, path: str, *, allow_empty: bool = False) -> Tuple[str, ...]:
    if type(value) is not list or (not value and not allow_empty):
        raise WorkloadManifestError("{} must be a JSON array of strings".format(path))
    result = tuple(_nonempty_string(item, "{}[]".format(path)) for item in value)
    if len(set(result)) != len(result):
        raise WorkloadManifestError("{} must not contain duplicates".format(path))
    return result


@dataclass(frozen=True)
class WorkloadAsset:
    name: str
    revision_or_sha256: Optional[str]

    @classmethod
    def from_dict(cls, payload: Any, path: str) -> "WorkloadAsset":
        if type(payload) is not dict:
            raise WorkloadManifestError("{} must be an object".format(path))
        _require_exact_fields(
            payload,
            required=("name", "revision_or_sha256"),
            path=path,
        )
        revision = payload["revision_or_sha256"]
        if revision is not None and (
            type(revision) is not str
            or not (_COMMIT_RE.fullmatch(revision) or _DIGEST_RE.fullmatch(revision))
        ):
            raise WorkloadManifestError(
                "{}.revision_or_sha256 must be null, a 40-hex revision, or SHA-256".format(
                    path
                )
            )
        return cls(
            name=_nonempty_string(payload["name"], "{}.name".format(path)),
            revision_or_sha256=revision,
        )


@dataclass(frozen=True)
class WorkloadCandidate:
    workload_id: str
    lineage_id: str
    source_url: str
    source_commit: str
    mechanism: str
    natural_boundary: str
    depth: str
    dependencies: Tuple[str, ...]
    assets: Tuple[WorkloadAsset, ...]
    environment_lock_sha256: Optional[str]
    reproduction_status: str
    risk: str
    local_probe_status: Optional[str] = None
    required_fallback: Optional[str] = None
    eligibility_note: Optional[str] = None

    @classmethod
    def from_dict(cls, payload: Any, index: int) -> "WorkloadCandidate":
        path = "workloads[{}]".format(index)
        if type(payload) is not dict:
            raise WorkloadManifestError("{} must be an object".format(path))
        _require_exact_fields(
            payload,
            required=(
                "id",
                "lineage_id",
                "source_url",
                "source_commit",
                "mechanism",
                "natural_boundary",
                "depth",
                "dependencies",
                "assets",
                "environment_lock_sha256",
                "reproduction_status",
                "risk",
            ),
            optional=("local_probe_status", "required_fallback", "eligibility_note"),
            path=path,
        )
        commit = _nonempty_string(payload["source_commit"], path + ".source_commit")
        if not _COMMIT_RE.fullmatch(commit):
            raise WorkloadManifestError("{}.source_commit must be full 40-hex".format(path))
        source_url = _nonempty_string(payload["source_url"], path + ".source_url")
        parsed = urlparse(source_url)
        source_parts = tuple(part for part in parsed.path.split("/") if part)
        if (
            parsed.scheme != "https"
            or parsed.netloc != "github.com"
            or parsed.query
            or parsed.fragment
            or len(source_parts) < 4
            or source_parts[2] not in {"tree", "blob"}
            or source_parts[3] != commit
        ):
            raise WorkloadManifestError(
                "{}.source_url must be a pinned GitHub URL containing source_commit".format(
                    path
                )
            )
        depth = _nonempty_string(payload["depth"], path + ".depth")
        if depth not in {"deep", "shallow", "reserve"}:
            raise WorkloadManifestError("{}.depth has an unknown value".format(path))
        status = _nonempty_string(
            payload["reproduction_status"], path + ".reproduction_status"
        )
        valid_statuses = {
            "unattempted",
            "acquired",
            "native_reproduced",
            "audit_ready",
            "completed",
            "terminal_failure",
        }
        if status not in valid_statuses:
            raise WorkloadManifestError("{}.reproduction_status is invalid".format(path))
        environment_digest = payload["environment_lock_sha256"]
        if environment_digest is not None and (
            type(environment_digest) is not str
            or not _DIGEST_RE.fullmatch(environment_digest)
        ):
            raise WorkloadManifestError(
                "{}.environment_lock_sha256 must be null or SHA-256".format(path)
            )
        assets_value = payload["assets"]
        if type(assets_value) is not list:
            raise WorkloadManifestError("{}.assets must be an array".format(path))
        assets = tuple(
            WorkloadAsset.from_dict(item, "{}.assets[{}]".format(path, asset_index))
            for asset_index, item in enumerate(assets_value)
        )
        if len({asset.name for asset in assets}) != len(assets):
            raise WorkloadManifestError("{}.assets must have unique names".format(path))
        if status != "unattempted" and (
            environment_digest is None
            or any(asset.revision_or_sha256 is None for asset in assets)
        ):
            raise WorkloadManifestError(
                "{} cannot advance beyond unattempted without frozen environment and assets".format(
                    path
                )
            )

        optional_strings = {}
        for name in ("local_probe_status", "required_fallback", "eligibility_note"):
            value = payload.get(name)
            optional_strings[name] = (
                None if value is None else _nonempty_string(value, "{}.{}".format(path, name))
            )
        return cls(
            workload_id=_nonempty_string(payload["id"], path + ".id"),
            lineage_id=_nonempty_string(payload["lineage_id"], path + ".lineage_id"),
            source_url=source_url,
            source_commit=commit,
            mechanism=_nonempty_string(payload["mechanism"], path + ".mechanism"),
            natural_boundary=_nonempty_string(
                payload["natural_boundary"], path + ".natural_boundary"
            ),
            depth=depth,
            dependencies=_string_tuple(payload["dependencies"], path + ".dependencies"),
            assets=assets,
            environment_lock_sha256=environment_digest,
            reproduction_status=status,
            risk=_nonempty_string(payload["risk"], path + ".risk"),
            **optional_strings,
        )


@dataclass(frozen=True)
class WorkloadSelectionManifest:
    manifest_version: str
    frozen_classifier_commit: str
    frame: str
    status: str
    selection_date: str
    workload_count: int
    declared_lineage_id_count: int
    deep_count: int
    minimum_boundaries: int
    revision_policy: str
    asset_policy: str
    environment_policy: str
    substitution_policy: str
    ownership: "WorkloadOwnership"
    deep_workload_ids: Tuple[str, ...]
    deep_substitution_order: Tuple[str, ...]
    workloads: Tuple[WorkloadCandidate, ...]
    canonical_sha256: str


@dataclass(frozen=True)
class WorkloadOwnership:
    allowed: Tuple[str, ...]
    forbidden: Tuple[str, ...]
    upstream_patch_outcome: str


_TOP_LEVEL_FIELDS = (
    "manifest_version",
    "frozen_classifier_commit",
    "frame",
    "status",
    "selection_date",
    "workload_count",
    "declared_lineage_id_count",
    "deep_count",
    "minimum_boundaries",
    "revision_policy",
    "asset_policy",
    "environment_policy",
    "substitution_policy",
    "ownership",
    "deep_workload_ids",
    "deep_substitution_order",
    "workloads",
)


def load_workload_selection(path: Path) -> WorkloadSelectionManifest:
    """Load and cross-check the frozen selection without accessing the network."""

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
        )
    except WorkloadManifestError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise WorkloadManifestError("cannot load workload selection: {}".format(exc)) from exc
    if type(payload) is not dict:
        raise WorkloadManifestError("workload selection must be a JSON object")
    _require_exact_fields(payload, required=_TOP_LEVEL_FIELDS, path="manifest")
    if payload["frozen_classifier_commit"] != FROZEN_CLASSIFIER_COMMIT:
        raise WorkloadManifestError("selection is not bound to the frozen classifier commit")
    for name in ("workload_count", "declared_lineage_id_count", "deep_count", "minimum_boundaries"):
        if type(payload[name]) is not int or payload[name] < 0:
            raise WorkloadManifestError("{} must be a non-negative integer".format(name))
    if payload["minimum_boundaries"] == 0:
        raise WorkloadManifestError("minimum_boundaries must be positive")
    try:
        date.fromisoformat(_nonempty_string(payload["selection_date"], "selection_date"))
    except ValueError as exc:
        raise WorkloadManifestError("selection_date must be ISO-8601") from exc

    raw_workloads = payload["workloads"]
    if type(raw_workloads) is not list:
        raise WorkloadManifestError("workloads must be an array")
    workloads = tuple(
        WorkloadCandidate.from_dict(item, index)
        for index, item in enumerate(raw_workloads)
    )
    workload_ids = tuple(workload.workload_id for workload in workloads)
    if len(set(workload_ids)) != len(workload_ids):
        raise WorkloadManifestError("workload IDs must be unique")
    if payload["workload_count"] != len(workloads):
        raise WorkloadManifestError("workload_count does not match workloads")
    lineage_count = len({workload.lineage_id for workload in workloads})
    if payload["declared_lineage_id_count"] != lineage_count:
        raise WorkloadManifestError(
            "declared_lineage_id_count does not match declared lineage IDs"
        )
    deep_ids = _string_tuple(payload["deep_workload_ids"], "deep_workload_ids")
    actual_deep_ids = {workload.workload_id for workload in workloads if workload.depth == "deep"}
    if set(deep_ids) != actual_deep_ids or payload["deep_count"] != len(actual_deep_ids):
        raise WorkloadManifestError("deep workload declarations are inconsistent")
    substitution_order = _string_tuple(
        payload["deep_substitution_order"], "deep_substitution_order"
    )
    by_id = {workload.workload_id: workload for workload in workloads}
    if any(
        workload_id not in by_id or by_id[workload_id].depth != "reserve"
        for workload_id in substitution_order
    ):
        raise WorkloadManifestError("deep substitutions must reference reserve workloads")
    expected_literals = {
        "manifest_version": "mini-audit-v0-draft",
        "frame": "mechanism_diversity_screen_not_prevalence",
        "status": "draft_selection_not_acquired",
        "revision_policy": "full_40_hex_commit_only_no_branch_or_tag_resolution_during_runs",
        "asset_policy": "immutable_revision_or_url_plus_sha256_before_first_instrumented_run",
        "environment_policy": "per_workload_lockfile_and_sha256_before_status_can_change_from_unattempted",
        "substitution_policy": "replace_deep_workload_only_for_recorded_reproduction_failure_never_for_unfavorable_state_result",
    }
    for name, expected in expected_literals.items():
        if payload[name] != expected:
            raise WorkloadManifestError(
                "{} must equal the frozen value {!r}".format(name, expected)
            )
    if any(
        workload.reproduction_status != "unattempted" for workload in workloads
    ):
        raise WorkloadManifestError("a draft selection cannot contain attempted workloads")
    ownership = payload["ownership"]
    if type(ownership) is not dict:
        raise WorkloadManifestError("ownership must be an object")
    _require_exact_fields(
        ownership,
        required=("allowed", "forbidden", "upstream_patch_outcome"),
        path="ownership",
    )
    frozen_ownership = WorkloadOwnership(
        allowed=_string_tuple(ownership["allowed"], "ownership.allowed"),
        forbidden=_string_tuple(ownership["forbidden"], "ownership.forbidden"),
        upstream_patch_outcome=_nonempty_string(
            ownership["upstream_patch_outcome"], "ownership.upstream_patch_outcome"
        ),
    )
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return WorkloadSelectionManifest(
        **{name: payload[name] for name in _TOP_LEVEL_FIELDS[:13]},
        ownership=frozen_ownership,
        deep_workload_ids=deep_ids,
        deep_substitution_order=substitution_order,
        workloads=workloads,
        canonical_sha256=hashlib.sha256(canonical).hexdigest(),
    )
