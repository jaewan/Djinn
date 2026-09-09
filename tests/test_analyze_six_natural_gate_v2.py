"""The v2 gate reducer must fail closed on every rejection class (protocol §11)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_six_natural_gate_v2 import (  # noqa: E402
    ACCEPTANCE_SEED,
    EXPECTED,
    SCHEMA,
    reduce_artifact,
)

ADAPTER = "a" * 64


def _inventory(boundary: int, required_bytes: int) -> dict:
    return {
        "boundary": boundary,
        "required_device_unique_storage_bytes": required_bytes,
        "required_mutable_device_unique_storage_bytes": required_bytes,
        "present_not_required_device_bytes": 0,
    }


def _record(workload: str, **overrides) -> dict:
    commit = EXPECTED[workload]
    record = {
        "workload": workload,
        "schema": SCHEMA,
        "seed": ACCEPTANCE_SEED,
        "adapter_sha256": ADAPTER,
        "runtime_identity": [
            {"name": "torch", "file": "/x/torch/__init__.py",
             "file_sha256": "c" * 64, "distribution": "torch==2.8.0"}
        ],
        "terminal_status": "unsupported_contract",
        "boundaries": 10,
        "per_boundary_inventory": [_inventory(i, 2 << 20) for i in range(1, 11)],
        "structural_opportunity": True,
        "oracle": {"passed": True, "alias_native": {"shared_storage_groups": []}},
        "outputs": {"losses": [1.0, 2.0]},
        "transition_ms": [1.0],
        "serialization": {"bytes": 10},
    }
    if commit is not None:
        record["source"] = {"commit": commit, "dirty": False}
    record.update(overrides)
    return record


def _artifact(tmp_path: Path, records: list[dict]) -> Path:
    directory = tmp_path / "artifact"
    directory.mkdir()
    for record in records:
        (directory / f"{record['workload']}.json").write_text(json.dumps(record))
    (directory / "adapter.sha256").write_text(f"{ADAPTER}  adapter.py\n")
    freeze = directory / "environment_freeze.txt"
    freeze.write_text("torch==2.8.0\nnumpy==2.4.6\n")
    (directory / "environment_freeze.sha256").write_text(
        f"{hashlib.sha256(freeze.read_bytes()).hexdigest()}  environment_freeze.txt\n"
    )
    _seal(directory)
    return directory


def _seal(directory: Path) -> None:
    """Write the canonical manifest the reducer now requires."""
    lines = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name in {"MANIFEST.sha256", "summary.json"}:
            continue
        rel = path.relative_to(directory)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}")
    (directory / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def _complete(tmp_path: Path, **per_workload) -> Path:
    return _artifact(
        tmp_path, [_record(w, **per_workload.get(w, {})) for w in EXPECTED]
    )


def test_a_complete_conforming_artifact_is_accepted(tmp_path):
    summary = reduce_artifact(_complete(tmp_path))
    assert summary["accepted"], summary["rejections"]
    assert summary["workload_count"] == 6
    assert summary["current_contract_admitted_count"] == 0
    assert summary["comparative_campaign_authorized"] is False


def test_missing_workload_is_rejected(tmp_path):
    records = [_record(w) for w in EXPECTED if w != "pyg_tgn"]
    summary = reduce_artifact(_artifact(tmp_path, records))
    assert not summary["accepted"]
    assert any(r.startswith("missing") for r in summary["rejections"])


def test_unexpected_workload_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    (directory / "intruder.json").write_text(json.dumps({"workload": "not_in_frame"}))
    summary = reduce_artifact(directory)
    assert any(r.startswith("unexpected") for r in summary["rejections"])


def test_duplicate_workload_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    (directory / "rnn_word_lm_copy.json").write_text(json.dumps(_record("rnn_word_lm")))
    summary = reduce_artifact(directory)
    assert any(r.startswith("duplicate") for r in summary["rejections"])


def test_wrong_seed_is_rejected(tmp_path):
    summary = reduce_artifact(_complete(tmp_path, rnn_word_lm={"seed": 2026081501}))
    assert any(r.startswith("wrong-seed") for r in summary["rejections"])


def test_stale_source_commit_is_rejected(tmp_path):
    summary = reduce_artifact(
        _complete(tmp_path, rnn_word_lm={"source": {"commit": "dead" * 10, "dirty": False}})
    )
    assert any(r.startswith("stale-source") for r in summary["rejections"])


def test_dirty_source_checkout_is_rejected(tmp_path):
    summary = reduce_artifact(
        _complete(
            tmp_path,
            dqn_cartpole={"source": {"commit": EXPECTED["dqn_cartpole"], "dirty": True}},
        )
    )
    assert any(r.startswith("stale-source") for r in summary["rejections"])


def test_stale_adapter_is_rejected(tmp_path):
    summary = reduce_artifact(_complete(tmp_path, sd15_ddim={"adapter_sha256": "b" * 64}))
    assert any(r.startswith("stale-adapter") for r in summary["rejections"])


def test_stale_environment_digest_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    (directory / "environment_freeze.sha256").write_text("0" * 64 + "  environment_freeze.txt\n")
    summary = reduce_artifact(directory)
    assert any(r.startswith("stale-environment") for r in summary["rejections"])


def test_unresolved_runtime_module_is_rejected(tmp_path):
    summary = reduce_artifact(
        _complete(tmp_path, botorch_closed_loop={"runtime_identity": [{"name": "botorch"}]})
    )
    assert any(r.startswith("stale-runtime") for r in summary["rejections"])


def test_non_finite_output_is_rejected(tmp_path):
    summary = reduce_artifact(
        _complete(tmp_path, rnn_word_lm={"outputs": {"losses": [1.0, float("nan")]}})
    )
    assert any(r.startswith("non-finite") for r in summary["rejections"])


def test_boundary_count_other_than_ten_is_rejected(tmp_path):
    summary = reduce_artifact(_complete(tmp_path, emformer_online_asr={"boundaries": 9}))
    assert any(r.startswith("internally-inconsistent") for r in summary["rejections"])


def test_admitted_without_passing_oracle_is_rejected(tmp_path):
    summary = reduce_artifact(
        _complete(
            tmp_path,
            rnn_word_lm={"terminal_status": "admitted", "oracle": {"passed": False}},
        )
    )
    assert any(r.startswith("internally-inconsistent") for r in summary["rejections"])


def test_structural_opportunity_claim_must_match_boundary_evidence(tmp_path):
    """A single large snapshot must not be reported as structural opportunity."""
    inventories = [_inventory(i, 2 << 20) for i in range(1, 3)] + [
        _inventory(i, 1024) for i in range(3, 11)
    ]
    summary = reduce_artifact(
        _complete(
            tmp_path,
            rnn_word_lm={
                "per_boundary_inventory": inventories,
                "structural_opportunity": True,
            },
        )
    )
    assert any(r.startswith("internally-inconsistent") for r in summary["rejections"])


def test_reproduction_failure_stays_in_the_denominator(tmp_path):
    summary = reduce_artifact(
        _complete(
            tmp_path,
            pyg_tgn={
                "terminal_status": "reproduction_failed",
                "boundaries": 0,
                "per_boundary_inventory": [],
                "structural_opportunity": None,
                "oracle": None,
                "outputs": None,
                "source": {"commit": EXPECTED["pyg_tgn"], "dirty": False},
            },
        )
    )
    assert summary["accepted"], summary["rejections"]
    assert summary["workload_count"] == 6
    assert summary["native_reproduction_count"] == 5
    failed = [p for p in summary["per_workload"] if p["workload"] == "pyg_tgn"][0]
    assert failed["native_reproduction"] is False


def test_admission_authorizes_the_comparative_campaign(tmp_path):
    summary = reduce_artifact(
        _complete(tmp_path, rnn_word_lm={"terminal_status": "admitted"})
    )
    assert summary["accepted"], summary["rejections"]
    assert summary["current_contract_admitted_count"] == 1
    assert summary["comparative_campaign_authorized"] is True


# ------------------- finding 3: the reducer must actually enforce its classes

from analyze_six_natural_gate_v2 import REJECTION_CLASSES  # noqa: E402


def test_every_declared_rejection_class_is_evaluated(tmp_path):
    """'Zero rejections across ten classes' must be checkable, not asserted."""
    summary = reduce_artifact(_complete(tmp_path))
    assert summary["accepted"], summary["rejections"]
    assert summary["rejection_classes_declared"] == list(REJECTION_CLASSES)
    assert sorted(REJECTION_CLASSES) == summary["rejection_classes_evaluated"]
    assert len(REJECTION_CLASSES) == 10


def test_absent_manifest_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    (directory / "MANIFEST.sha256").unlink()
    summary = reduce_artifact(directory)
    assert not summary["accepted"]
    assert any("not sealed" in r for r in summary["rejections"])
    assert summary["manifest_status"] == "absent"


def test_manifest_digest_mismatch_is_rejected(tmp_path):
    """Tampering after sealing must be caught by the manifest, not the records."""
    directory = _complete(tmp_path)
    freeze = directory / "environment_freeze.txt"
    freeze.write_text(freeze.read_text() + "tampered==0\n")  # manifest left stale
    summary = reduce_artifact(directory)
    assert any("digest mismatch" in r for r in summary["rejections"])


def test_file_not_covered_by_the_manifest_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    (directory / "smuggled.txt").write_text("not in the manifest\n")
    summary = reduce_artifact(directory)
    assert any("not covered by the manifest" in r for r in summary["rejections"])


def test_manifest_listing_an_absent_file_is_rejected(tmp_path):
    directory = _complete(tmp_path)
    manifest = directory / "MANIFEST.sha256"
    manifest.write_text(manifest.read_text() + f"{'d' * 64}  ./vanished.json\n")
    summary = reduce_artifact(directory)
    assert any("absent file" in r for r in summary["rejections"])


def test_runtime_version_disagreeing_with_the_freeze_is_rejected(tmp_path):
    directory = _complete(
        tmp_path,
        rnn_word_lm={
            "runtime_identity": [
                {"name": "torch", "file": "/x/t.py", "file_sha256": "c" * 64,
                 "distribution": "torch==1.0.0"}
            ]
        },
    )
    summary = reduce_artifact(directory)
    assert any("environment freeze" in r for r in summary["rejections"])


def test_runtime_distribution_absent_from_the_freeze_is_rejected(tmp_path):
    directory = _complete(
        tmp_path,
        sd15_ddim={
            "runtime_identity": [
                {"name": "ghost", "file": "/x/g.py", "file_sha256": "c" * 64,
                 "distribution": "ghostlib==9.9"}
            ]
        },
    )
    summary = reduce_artifact(directory)
    assert any("not present in the recorded environment freeze" in r
               for r in summary["rejections"])


def test_runtime_entry_without_a_file_hash_is_rejected(tmp_path):
    directory = _complete(
        tmp_path,
        dqn_cartpole={
            "runtime_identity": [{"name": "torch", "file": "/x/t.py",
                                  "distribution": "torch==2.8.0"}]
        },
    )
    summary = reduce_artifact(directory)
    assert any("no file hash" in r for r in summary["rejections"])


def test_protocol_incompatible_may_have_no_boundaries(tmp_path):
    """A workload that reproduces but cannot run deterministically has no
    boundaries and is not internally inconsistent."""
    summary = reduce_artifact(
        _complete(
            tmp_path,
            pyg_tgn={
                "terminal_status": "protocol_incompatible",
                "boundaries": 0,
                "per_boundary_inventory": [],
                "structural_opportunity": None,
                "oracle": None,
                "outputs": None,
                "source": {"commit": EXPECTED["pyg_tgn"], "dirty": False},
            },
        )
    )
    assert summary["accepted"], summary["rejections"]
    # it reproduced, so it still counts in the reproduction numerator
    assert summary["native_reproduction_count"] == 6
    entry = [p for p in summary["per_workload"] if p["workload"] == "pyg_tgn"][0]
    assert entry["complete_native_oracle"] is False
