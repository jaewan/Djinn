"""Importing the core contract must not reach into the frontend or patch torch.

The integration decision names the dependency direction as a design requirement:
`djinn.core` is the substrate-neutral contract and must not depend on the layers
above it. `test_continuation_api_frozen.py` already enforces that for
`djinn.server`, Ray, vLLM and SGLang — the frontend was simply never on the list,
and nothing checked for *side effects* at all.

It turns out to matter for more than tidiness. `djinn/core/__init__.py` imports
`..frontend.semantic.semantic_metadata` and calls `initialize_global_builder()`,
which monkeypatches `torch.empty` and the other factory functions process-wide.
Measured cost: `torch.empty` 3.0 us -> 12.1 us, 4.23x, on roughly 442 calls per
continuation boundary — about 4 ms per boundary that the transport endpoint was
charging to the continuation contract and that the contract does not own.
See `experiments/djinn_per_storage_overhead_v1.md`.

The two tests below are recorded as strict xfails rather than omitted, per the
identity-coverage discipline: closing the gap then *fails* the suite and forces
this file and the record to be updated in the same commit. Fixing it means making
the package `__init__` lazy, which is a structural change with real breakage risk
and does not belong inside a performance experiment.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

CORE_MODULES = (
    "djinn.core.continuation_bundle",
    "djinn.core.transition_registry",
    "djinn.core.history",
)


def _import_probe(expression: str) -> str:
    code = (
        "import torch, sys\n"
        "_raw = torch.empty\n"
        + "".join(f"import {m}\n" for m in CORE_MODULES)
        + f"print({expression})\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def test_core_import_does_not_pull_in_the_server_or_a_substrate():
    """Already true, and pinned here alongside the two gaps so the whole
    dependency rule lives in one place."""
    bad = _import_probe(
        "[m for m in sys.modules if m.startswith(('djinn.server','ray','vllm','sglang'))]"
    )
    assert bad == "[]", f"core pulled in {bad}"


@pytest.mark.xfail(
    strict=True,
    reason="djinn/core/__init__.py imports ..frontend.semantic and ..frontend.core; "
           "fixing it requires a lazy package __init__",
)
def test_core_import_does_not_pull_in_the_frontend():
    bad = _import_probe("[m for m in sys.modules if m.startswith('djinn.frontend')]")
    assert bad == "[]", f"core pulled in {bad}"


@pytest.mark.xfail(
    strict=True,
    reason="initialize_global_builder() installs the factory interceptor as an "
           "import side effect; ~4 ms per continuation boundary",
)
def test_core_import_does_not_monkeypatch_torch():
    """The stronger property: no *side effects* on the substrate, not merely no
    imports of it. A dependency rule that only counts module names misses a
    global monkeypatch entirely."""
    patched = _import_probe("torch.empty is not _raw")
    assert patched == "False", "importing djinn.core replaced torch.empty"


# G3 S2 gap: CLOSED by DDR-2. The recording xfail that lived here is replaced
# by the real falsifiers in tests/test_producer_provenance.py -- which is what
# the strict-xfail mechanism is for: closing a gap makes the suite fail until
# the record is updated in the same commit.
