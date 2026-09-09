from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import re

import pytest

from state_census.audit import WorkloadManifestError, load_workload_selection


MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "state_census"
    / "audit"
    / "manifests"
    / "mini_audit_v0.json"
)


def _load():
    return load_workload_selection(MANIFEST)


def test_manifest_is_mechanism_screen_not_prevalence_sample() -> None:
    manifest = _load()
    assert manifest.frame == "mechanism_diversity_screen_not_prevalence"
    assert manifest.status == "draft_selection_not_acquired"
    assert manifest.workload_count == 15
    assert manifest.declared_lineage_id_count == 13
    assert re.fullmatch(r"[0-9a-f]{64}", manifest.canonical_sha256)


def test_selection_has_unique_apps_exact_revisions_and_frozen_deep_subset() -> None:
    manifest = _load()
    workloads = manifest.workloads
    ids = [workload.workload_id for workload in workloads]
    assert len(workloads) == manifest.workload_count == len(set(ids))
    assert all(re.fullmatch(r"[0-9a-f]{40}", item.source_commit) for item in workloads)
    deep = {item.workload_id for item in workloads if item.depth == "deep"}
    assert deep == set(manifest.deep_workload_ids)
    assert len(deep) == manifest.deep_count == 7


def test_no_candidate_is_misrepresented_as_reproduced_or_audited() -> None:
    manifest = _load()
    for workload in manifest.workloads:
        assert workload.reproduction_status == "unattempted"
        assert workload.environment_lock_sha256 is None
    assert any(
        asset.revision_or_sha256 is None
        for workload in manifest.workloads
        for asset in workload.assets
    )


def test_tutorial_clones_share_one_lineage() -> None:
    manifest = _load()
    tutorial_ids = {"neural_style_lbfgs", "cifar10_training", "dqn_cartpole"}
    lineages = {
        item.lineage_id
        for item in manifest.workloads
        if item.workload_id in tutorial_ids
    }
    assert lineages == {"pytorch_tutorials"}


@pytest.mark.parametrize(
    "mutation", ("extra_field", "bad_count", "floating_source", "wrong_frame")
)
def test_strict_loader_rejects_manifest_drift(tmp_path, mutation) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if mutation == "extra_field":
        payload["unregistered_policy"] = "post-hoc"
    elif mutation == "bad_count":
        payload["workload_count"] += 1
    elif mutation == "floating_source":
        commit = payload["workloads"][0]["source_commit"]
        payload["workloads"][0]["source_url"] = (
            "https://github.com/pytorch/examples/tree/main/{}/word_language_model".format(
                commit
            )
        )
    else:
        payload["frame"] = "prevalence_estimate"
    candidate = tmp_path / "manifest.json"
    candidate.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(WorkloadManifestError):
        load_workload_selection(candidate)


def test_status_cannot_advance_without_environment_and_asset_freeze(tmp_path) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload["workloads"][1]["reproduction_status"] = "acquired"
    candidate = tmp_path / "manifest.json"
    candidate.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(WorkloadManifestError, match="frozen environment and assets"):
        load_workload_selection(candidate)


def test_loaded_ownership_is_transitively_immutable() -> None:
    manifest = _load()
    assert type(manifest.ownership.allowed) is tuple
    with pytest.raises(FrozenInstanceError):
        manifest.ownership.allowed += ("post-hoc",)
