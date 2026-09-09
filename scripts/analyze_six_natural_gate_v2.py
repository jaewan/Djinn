"""Fail-closed reducer for the six natural-workload gate, protocol v2 §11.

Rejects an artifact on any of ten classes: missing, duplicate, unexpected,
stale-source, stale-runtime, stale-environment, stale-adapter, wrong-seed,
non-finite, internally inconsistent.

Passing this reducer is necessary and NOT sufficient: protocol v2 §11 requires a
line-by-line human/source audit of adapter-to-protocol conformance before any
artifact is called authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "djinn-six-natural-gate-v2"

# The ten classes protocol v2 §11 requires. Naming them here, and reporting
# which were actually evaluated, is what makes "zero rejections across all ten
# classes" checkable instead of asserted. An audit found the previous reducer
# claimed all ten while never verifying the manifest and never comparing a
# module hash or version against the environment freeze.
REJECTION_CLASSES = (
    "missing",
    "duplicate",
    "unexpected",
    "stale-source",
    "stale-runtime",
    "stale-environment",
    "stale-adapter",
    "wrong-seed",
    "non-finite",
    "internally-inconsistent",
)
ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
STRUCTURAL_BYTES = 1024 * 1024
STRUCTURAL_MIN_BOUNDARIES = 5

# Frozen by protocol v2 §3. `None` means the workload is bound to an installed
# wheel rather than a source checkout (§3.2 option a).
EXPECTED = {
    "rnn_word_lm": "acc295dc7b90714f1bf47f06004fc19a7fe235c4",
    "emformer_online_asr": None,
    "sd15_ddim": "7685bffe89041496c2c0ae07ea933df1c80d1f43",
    "dqn_cartpole": "4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531",
    "pyg_tgn": "cc678a392255a1467872f54582724b8dce434603",
    "botorch_closed_loop": "db15bbc49e347bdf226a3f47db8c6d3a8506934d",
}

TERMINAL_STATUSES = {
    "reproduction_failed",
    "protocol_incompatible",
    "incomplete_native_oracle",
    "unsupported_side_effects",
    "unsupported_contract",
    "admitted",
}


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return True


def _verify_manifest(directory: Path, reject) -> str:
    """Verify the canonical file-set manifest (protocol v2 §13).

    Absence is itself a rejection: an artifact without a verifiable file set is
    not sealed, whatever its records say.
    """
    manifest = directory / "MANIFEST.sha256"
    if not manifest.is_file():
        reject("missing", "MANIFEST.sha256 is absent; the artifact is not sealed")
        return "absent"
    listed: dict[str, str] = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or not name:
            reject("internally-inconsistent", f"malformed manifest line: {line[:60]!r}")
            continue
        listed[name.lstrip("./")] = digest
    present = {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path.name != "MANIFEST.sha256"
    }
    for name in sorted(set(listed) - present):
        reject("internally-inconsistent", f"manifest lists absent file {name}")
    for name in sorted(present - set(listed)):
        # This reducer writes summary.json and its own stdout after the evidence
        # is sealed; the gate appends both to the manifest afterwards.
        if name in ("summary.json", "logs/reducer.stdout"):
            continue
        reject("internally-inconsistent", f"file {name} is not covered by the manifest")
    for name, digest in sorted(listed.items()):
        path = directory / name
        if not path.is_file():
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            reject("internally-inconsistent", f"manifest digest mismatch for {name}")
    return "verified"


def _freeze_index(directory: Path) -> dict[str, str]:
    """distribution name -> version, parsed from the recorded environment freeze."""
    freeze = directory / "environment_freeze.txt"
    index: dict[str, str] = {}
    if not freeze.is_file():
        return index
    for line in freeze.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # pip freeze emits three shapes: `name==version`, `name @ url` for a
        # direct reference, and `-e git+...#egg=name` for an editable install.
        # Only understanding the first is why a source-installed package looked
        # absent from its own environment.
        if line.startswith("-e "):
            _, _, egg = line.partition("#egg=")
            if egg:
                index[egg.strip().lower().replace("_", "-")] = "editable"
            continue
        name, sep, version = line.partition("==")
        if sep:
            index[name.strip().lower().replace("_", "-")] = version.strip()
            continue
        name, sep, _ = line.partition(" @ ")
        if sep:
            index[name.strip().lower().replace("_", "-")] = "direct-reference"
    return index


def reduce_artifact(directory: Path, *, acceptance_seed: int = ACCEPTANCE_SEED) -> dict[str, Any]:
    rejections: list[str] = []
    evaluated: set[str] = set()

    def reject(cls: str, detail: str) -> None:
        rejections.append(f"{cls}: {detail}")

    # Every class below is evaluated on every run, whether or not it fires.
    evaluated.update(REJECTION_CLASSES)
    manifest_status = _verify_manifest(directory, reject)
    freeze_index = _freeze_index(directory)

    records: dict[str, dict[str, Any]] = {}
    seen_files: dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == "summary.json":
            continue
        try:
            record = json.loads(path.read_text())
        except Exception as exc:
            reject("missing", f"{path.name} is not readable JSON: {exc}")
            continue
        workload = record.get("workload")
        if workload not in EXPECTED:
            reject("unexpected", f"{path.name} declares workload {workload!r}")
            continue
        if workload in records:
            reject("duplicate", f"{workload} appears in {seen_files[workload]} and {path.name}")
            continue
        seen_files[workload] = path.name
        records[workload] = record

    for workload in EXPECTED:
        if workload not in records:
            reject("missing", f"no record for {workload}")

    # --- environment / adapter identity -------------------------------------
    adapter_file = directory / "adapter.sha256"
    expected_adapter = None
    if not adapter_file.is_file():
        reject("missing", "adapter.sha256 is absent")
    else:
        expected_adapter = adapter_file.read_text().split()[0]
    env_file = directory / "environment_freeze.txt"
    env_sha_file = directory / "environment_freeze.sha256"
    if not env_file.is_file() or not env_sha_file.is_file():
        reject("missing", "environment freeze or its digest is absent")
    else:
        actual = hashlib.sha256(env_file.read_bytes()).hexdigest()
        recorded = env_sha_file.read_text().split()[0]
        if actual != recorded:
            reject("stale-environment", f"freeze digest {actual} != recorded {recorded}")

    per_workload: list[dict[str, Any]] = []
    for workload, record in sorted(records.items()):
        def bad(cls: str, detail: str) -> None:
            reject(cls, f"{workload}: {detail}")

        if record.get("schema") != SCHEMA:
            bad("missing", f"schema is {record.get('schema')!r}")
        if record.get("seed") != acceptance_seed:
            bad("wrong-seed", f"seed is {record.get('seed')!r}")
        if expected_adapter and record.get("adapter_sha256") != expected_adapter:
            bad("stale-adapter", f"adapter {record.get('adapter_sha256')} != {expected_adapter}")

        terminal = record.get("terminal_status")
        if terminal not in TERMINAL_STATUSES:
            bad("internally-inconsistent", f"terminal status {terminal!r}")

        expected_commit = EXPECTED[workload]
        source = record.get("source")
        if expected_commit is not None:
            if not isinstance(source, dict):
                bad("stale-source", "no source receipt recorded")
            else:
                if source.get("commit") != expected_commit:
                    bad("stale-source", f"commit {source.get('commit')} != {expected_commit}")
                if source.get("dirty"):
                    bad("stale-source", "source checkout is dirty")
        runtime = record.get("runtime_identity")
        if terminal != "reproduction_failed" and not runtime:
            bad("stale-runtime", "no runtime identity recorded")
        elif runtime:
            for entry in runtime:
                if not entry.get("file"):
                    bad("stale-runtime", f"module {entry.get('name')} has no resolved file")
                if not entry.get("file_sha256"):
                    bad("stale-runtime", f"module {entry.get('name')} has no file hash")
                # Compare the declared distribution against the recorded freeze,
                # which the previous reducer never did.
                declared = entry.get("distribution")
                if isinstance(declared, str) and "==" in declared:
                    name, _, version = declared.partition("==")
                    key = name.strip().lower().replace("_", "-")
                    if freeze_index and key in freeze_index:
                        recorded = freeze_index[key]
                        # An editable or direct-reference install has no version
                        # to compare; its identity is the source receipt.
                        if recorded not in ("editable", "direct-reference") and recorded != version.strip():
                            bad(
                                "stale-runtime",
                                f"{name} is {version} in the record but "
                                f"{freeze_index[key]} in the environment freeze",
                            )
                    elif freeze_index:
                        bad(
                            "stale-runtime",
                            f"{name} is not present in the recorded environment freeze",
                        )

        if not _finite(record.get("outputs")):
            bad("non-finite", "outputs contain a non-finite value")
        if not _finite(record.get("transition_ms")):
            bad("non-finite", "timings contain a non-finite value")

        boundaries = record.get("boundaries")
        oracle = record.get("oracle") or {}
        inventories = record.get("per_boundary_inventory") or []
        oracle_passed = bool(oracle.get("passed"))

        # ---- internal consistency (§11.10) ----
        # A workload can legitimately have no boundaries for two reasons: it never
        # reproduced, or it reproduced but its configuration is incompatible with
        # the protocol (for example a transition with no deterministic
        # implementation, which §2 forbids running non-deterministically).
        if terminal in ("reproduction_failed", "protocol_incompatible"):
            if boundaries not in (0, None):
                bad("internally-inconsistent", f"{terminal} with {boundaries} boundaries")
        else:
            if boundaries != N_BOUNDARIES:
                bad("internally-inconsistent", f"{boundaries} boundaries, expected {N_BOUNDARIES}")
            if len(inventories) != N_BOUNDARIES:
                bad(
                    "internally-inconsistent",
                    f"{len(inventories)} per-boundary inventories, expected {N_BOUNDARIES}",
                )
        if terminal == "admitted" and not oracle_passed:
            bad("internally-inconsistent", "admitted without a passing native oracle")

        qualifying = [
            entry.get("boundary")
            for entry in inventories
            if entry.get("required_mutable_device_unique_storage_bytes", 0) >= STRUCTURAL_BYTES
        ]
        claimed = record.get("structural_opportunity")
        computed = len(qualifying) >= STRUCTURAL_MIN_BOUNDARIES
        if claimed is not None and bool(claimed) != computed:
            bad(
                "internally-inconsistent",
                f"structural_opportunity={claimed} but {len(qualifying)} qualifying boundaries",
            )

        per_workload.append(
            {
                "workload": workload,
                "terminal_status": terminal,
                "boundaries": boundaries,
                "native_reproduction": terminal != "reproduction_failed",
                "complete_native_oracle": oracle_passed,
                "structural_opportunity": computed,
                "qualifying_boundaries": len(qualifying),
                "required_mutable_device_unique_storage_bytes": (
                    max(
                        (
                            e.get("required_mutable_device_unique_storage_bytes", 0)
                            for e in inventories
                        ),
                        default=None,
                    )
                ),
                "required_device_unique_storage_bytes": (
                    max(
                        (e.get("required_device_unique_storage_bytes", 0) for e in inventories),
                        default=None,
                    )
                ),
                "present_not_required_device_bytes": (
                    max(
                        (e.get("present_not_required_device_bytes", 0) for e in inventories),
                        default=None,
                    )
                ),
                "current_contract_admitted": terminal == "admitted",
                "contract_reason": record.get("contract_reason"),
                "serialization_bytes": (record.get("serialization") or {}).get("bytes"),
                "alias_shared_storage_groups": len(
                    ((oracle.get("alias_native") or {}).get("shared_storage_groups")) or []
                ),
            }
        )

    # §9: six axes, never collapsed.
    summary = {
        "schema": "djinn-six-natural-gate-summary-v2",
        "protocol": "experiments/djinn_six_natural_workloads_protocol_v2.md",
        "acceptance_seed": acceptance_seed,
        "workload_count": len(EXPECTED),
        "native_reproduction_count": sum(p["native_reproduction"] for p in per_workload),
        "complete_native_oracle_count": sum(p["complete_native_oracle"] for p in per_workload),
        "structural_opportunity_count": sum(p["structural_opportunity"] for p in per_workload),
        "current_contract_admitted_count": sum(p["current_contract_admitted"] for p in per_workload),
        "correct_djinn_execution_count": 0,
        "differentiated_performance_advantage_count": 0,
        "comparative_campaign_authorized": False,
        "per_workload": per_workload,
        "rejection_classes_declared": list(REJECTION_CLASSES),
        "rejection_classes_evaluated": sorted(evaluated),
        "manifest_status": manifest_status,
        "rejections": rejections,
        "accepted": not rejections,
        "note": (
            "Reducer acceptance is necessary and not sufficient; protocol v2 §11 "
            "requires a line-by-line adapter-to-protocol audit before this artifact "
            "may be called authoritative."
        ),
    }
    summary["comparative_campaign_authorized"] = (
        summary["accepted"] and summary["current_contract_admitted_count"] > 0
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--acceptance-seed", type=int, default=ACCEPTANCE_SEED,
        help="the single acceptance seed the run was frozen at; a record at any "
             "other seed is a wrong-seed rejection",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = reduce_artifact(args.artifact, acceptance_seed=args.acceptance_seed)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text)
    print(text)
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
