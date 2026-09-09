"""The active environment must satisfy the dependency contract the repo declares.

## Resolved, 2026-08-17

One GPU test used to fail —
`tests/test_asplos_m0_activation_patching_gpu.py::test_activation_patching_matches_a_resident_reference`
— and the cause was a dependency-contract violation, not Djinn. `pyproject.toml`
declares, with the reason attached:

    # transformers 4.46+ / 5.x require a newer torch.distributed.tensor (DTensor)
    # than torch 2.4.x provides; cap it so the reference environment is
    # reproducible.
    "transformers>=4.40.0,<4.45",

The legacy study environment (`.venv-six-natural-v2-40e42b9`) carries **transformers
5.15.0**, ten minor versions and one major outside that range. GPT-2's module output
shape changed across the boundary, so the test's **reference** arm — plain PyTorch
plus `transformers`, the arm Djinn is compared *against* — raised
`IndexError: too many indices for tensor of dimension 2` inside its own patch hook,
while Djinn's client reported `0.0` maximum absolute error on every axis.

A compliant environment was built (`.venv-compliant-transformers-20260817`:
transformers 4.44.2, tokenizers 0.19.1, huggingface_hub 0.36.2, inheriting torch
2.8.0+cu128 by path overlay; the sealed G4 environment was **not** mutated). In it:

* the M0 activation-patching test **passes**;
* the GPU suite is **28 passed, 1 skipped, 0 failed**;
* `base`, `server` and `dev` dependency groups are all **compliant**.

Receipt and outputs: `artifacts/asplos/compliant_env_20260817_87ef5de`.

**Conclusion: the failure was caused by the invalid environment, not by Djinn.**

## What this file now enforces

The contract is asserted unconditionally. The legacy study environment is the *only*
excused violation, named by interpreter path, and its excusal is `strict=True` — so
running the suite in the compliant environment turns the xfail into a failure unless
this record is corrected, which is what forced the correction above. Any *other*
environment that violates the contract simply fails, which is the desired behaviour:
an unknown non-compliant interpreter should not inherit an excuse written for a
specific one.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]

LEGACY_STUDY_ENV = ".venv-six-natural-v2-40e42b9"
COMPLIANT_ENV = ".venv-compliant-transformers-20260817"
RECEIPT = Path("artifacts/asplos/compliant_env_20260817_87ef5de")
KNOWN_VIOLATION = "transformers"
KNOWN_VIOLATION_BREAKS = (
    "tests/test_asplos_m0_activation_patching_gpu.py::"
    "test_activation_patching_matches_a_resident_reference"
)

_IN_LEGACY_ENV = LEGACY_STUDY_ENV in sys.executable


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _requirements(group: str | None = None) -> list[Requirement]:
    project = _pyproject()["project"]
    raw = (project["dependencies"] if group is None
           else project["optional-dependencies"][group])
    return [Requirement(item) for item in raw]


def _unsatisfied(requirements: list[Requirement]) -> dict[str, str]:
    """{name: reason} for every requirement the active interpreter does not meet."""
    problems: dict[str, str] = {}
    for requirement in requirements:
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            problems[requirement.name] = "not installed"
            continue
        if not requirement.specifier.contains(Version(installed), prereleases=True):
            problems[requirement.name] = (
                f"installed {installed}, declared {requirement.specifier}")
    return problems


def test_the_base_dependency_contract_is_satisfied():
    """The client closure the project claims to ship must actually be installable."""
    problems = _unsatisfied(_requirements())
    assert not problems, (
        f"base dependencies violated in {sys.executable}: {problems}")


def test_the_dev_dependency_contract_is_satisfied():
    problems = _unsatisfied(_requirements("dev"))
    assert not problems, (
        f"dev dependencies violated in {sys.executable}: {problems}")


def test_the_declared_violation_is_still_the_only_one():
    """Scope the excused failure: nothing else may hide behind it."""
    problems = _unsatisfied(_requirements("server"))
    unexpected = {name: why for name, why in problems.items()
                  if name != KNOWN_VIOLATION}
    assert not unexpected, (
        f"server dependencies violated beyond the one recorded in this file's "
        f"docstring: {unexpected}. Add each to the record or fix the environment; "
        "do not widen KNOWN_VIOLATION silently.")


@pytest.mark.xfail(
    condition=_IN_LEGACY_ENV,
    strict=True,
    reason=(f"the legacy study environment {LEGACY_STUDY_ENV} carries transformers "
            f"5.15.0 against a declared <4.45, which is why "
            f"{KNOWN_VIOLATION_BREAKS} fails there in its REFERENCE arm. The "
            f"compliant environment {COMPLIANT_ENV} satisfies the contract and the "
            "test passes; see this file's docstring and the sealed receipt."),
)
def test_the_server_dependency_contract_is_satisfied():
    problems = _unsatisfied(_requirements("server"))
    assert not problems, (
        f"server dependencies violated in {sys.executable}: {problems}. If this is "
        "a new environment, fix the environment rather than widening the excusal, "
        f"which is scoped to {LEGACY_STUDY_ENV} on purpose.")


def test_the_compliant_environment_receipt_is_sealed_and_records_the_resolution():
    """The claim 'the failure was the environment' must rest on a sealed receipt."""
    directory = ROOT / RECEIPT
    assert directory.is_dir(), f"{RECEIPT} is absent"
    manifest = directory / "MANIFEST.sha256"
    assert manifest.exists(), f"{RECEIPT} is not sealed"

    contract = json.loads((directory / "contract_check.json").read_text())
    assert COMPLIANT_ENV in contract["interpreter"]
    for group in ("base", "server", "dev"):
        assert contract["groups"][group]["compliant"], (
            f"the receipt records {group} as non-compliant, so it cannot support "
            "the claim that a compliant environment exists")
    server = contract["groups"]["server"]["requirements"][KNOWN_VIOLATION]
    assert server["satisfied"] and server["installed"].startswith("4.44"), server

    gpu = (directory / "pytest_gpu.txt").read_text()
    assert "1 failed" not in gpu and "failed" not in gpu.split("=====")[-1], (
        "the sealed GPU output still records a failure, so the resolution claim in "
        f"this docstring is unsupported:\n{gpu[-400:]}")


def test_the_violation_is_recorded_where_a_reader_will_find_it():
    """A dependency defect that only exists in a test file is not recorded."""
    text = (ROOT / "tests" / "test_declared_dependency_contract.py").read_text()
    assert KNOWN_VIOLATION_BREAKS.split("::")[0] in text
    assert re.search(r"transformers>=4\.40\.0,<4\.45", text), (
        "the declared constraint must be quoted here verbatim, so a reader does not "
        "have to trust a paraphrase of it")


def test_the_pin_and_its_stated_reason_are_still_in_pyproject():
    """If the pin is removed, this record becomes wrong and must be revisited."""
    text = (ROOT / "pyproject.toml").read_text()
    assert '"transformers>=4.40.0,<4.45"' in text, (
        "the transformers pin this record explains is gone from pyproject.toml; "
        "either the environment is now the contract or the record is stale")
    assert "DTensor" in text, (
        "the pin's stated reason has been removed, so the violation can no longer "
        "be interpreted from the declaration alone")
