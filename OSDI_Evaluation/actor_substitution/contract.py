"""Neutral errors and immutable input readers; no backend runtime imports."""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path


class BackendFailure(RuntimeError):
    """A backend's original disposition, never a facade-synthesized success."""

    def __init__(self, category: str, code: str, detail: str = ""):
        self.category = category
        self.code = code
        self.detail = detail
        super().__init__(f"{category}: {code}: {detail}")


class EvidenceFailure(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceFailure(message)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_frozen_contract(path):
    path = Path(path)
    value = json.loads(path.read_text())
    require(value.get("schema") == "djinn.actor_substitution.contract/v1", "contract schema")
    require(value.get("status") == "FROZEN_FOR_STAGE_B", "contract not frozen")
    base = path.parent
    freeze = json.loads((base / "STAGE_A_FREEZE.json").read_text())
    for name, expected in freeze.items():
        require(file_sha256(base / name) == expected, f"frozen input drift: {name}")
    return value


STUDY_SOURCE = "OSDI_Evaluation/actor_substitution/"
REQUIRED_COMMON = tuple(STUDY_SOURCE + n for n in
                        ("contract.py", "oracle.py", "runner_cpu.py", "validate.py"))
REQUIRED_BOTH = REQUIRED_COMMON + tuple(STUDY_SOURCE + n for n in
    ("actor_core.py", "actor_endpoint.py", "adapters/actor.py", "adapters/djinn.py",
     "managed_hooks.py", "managed_worker.py"))


def verify_source_manifest(manifest, root, *, both_arms=False):
    require(type(manifest) is dict and bool(manifest), "empty/invalid source manifest")
    required = REQUIRED_BOTH if both_arms else REQUIRED_COMMON
    require(all(name in manifest for name in required), "incomplete required source membership")
    root = Path(root).resolve()
    for name, expected in manifest.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"missing/foreign source {name}")
        require(type(expected) is str and file_sha256(path) == expected, f"source drift: {name}")


def capture_source_manifest(root):
    root = Path(root)
    qualified = json.loads((root / "artifacts/integrated_redteam_round2_20260926/SOURCE_MANIFEST.json").read_text())
    # New engineering campaigns must explicitly pin their changed production
    # source; the historical qualification remains the default and immutable.
    qualification = os.environ.get("DJINN_ACTOR_SOURCE_QUALIFICATION")
    if qualification:
        declared = json.loads(Path(qualification).read_text())
        require(declared.get("schema") == "djinn.actor_source_qualification/v1", "qualification schema")
        require(declared.get("parent") == qualified, "qualification parent drift")
        overrides = declared.get("overrides")
        require(type(overrides) is dict and set(overrides) <= set(qualified), "qualification membership")
        qualified = dict(qualified, **overrides)
    for name, expected in qualified.items():
        require(file_sha256(root / name) == expected, f"frozen production source changed: {name}")
    names = set(qualified)
    names.update(str(p.relative_to(root)) for p in (root / STUDY_SOURCE).rglob("*.py")
                 if "tests" not in p.parts)
    return {name: file_sha256(root / name) for name in sorted(names)}


def read_frozen_oracle(contract_path):
    base = Path(contract_path).parent
    commitment = json.loads((base / "ORACLE_COMMITMENT.json").read_text())
    require(file_sha256(base / "EXPECTED_FROZEN.json") == commitment["expected_sha256"], "frozen oracle values drift")
    root = Path(__file__).resolve().parents[2]
    for name, expected in commitment["source"].items():
        require(file_sha256(root / name) == expected, f"oracle source drift: {name}")
    for name, expected in commitment["inputs"].items():
        require(file_sha256(base / name) == expected, f"oracle history drift: {name}")
    return json.loads((base / "EXPECTED_FROZEN.json").read_text()), commitment


def archive_source(root, manifest, destination):
    root = Path(root)
    with tarfile.open(destination, "w:gz", dereference=True) as archive:
        for name, expected in manifest.items():
            require(file_sha256(root / name) == expected, f"source changed while archiving: {name}")
            archive.add(root / name, arcname=name, recursive=False)


def verify_source_archive(path, manifest, *, both_arms=False):
    require(type(manifest) is dict and bool(manifest), "empty source archive manifest")
    required = REQUIRED_BOTH if both_arms else REQUIRED_COMMON
    require(all(name in manifest for name in required), "archive missing required source membership")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        require(len(members) == len(manifest) and {m.name for m in members} == set(manifest),
                "archive membership mismatch")
        for member in members:
            require(member.isfile() and not Path(member.name).is_absolute() and
                    ".." not in Path(member.name).parts, "invalid source archive member")
            data = archive.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == manifest[member.name], f"archived source drift: {member.name}")
