"""Does the registered-transition path satisfy the fencing property, and when?

G4 reported row 17 twice and got it wrong twice: first as "Djinn has no
cross-incarnation fencing" (false — `SessionManager` implements one), then as a
requirement that generation identity encode OS process facts (an unjustified
demand — no threat model in the frozen G4 protocol asks for it). This file replaces
both with a decided semantic question.

**The property, stated once and used unchanged below:**

> Once generation `g+1` becomes authoritative, no publication carrying `g` may
> commit.

That is a statement about *authoritative allocation and transactional validation*.
It is satisfied by a centrally allocated monotonic token — the ordinary fencing-token
construction — and does **not** require the token to encode a PID or boot id. PID
derivation only becomes necessary against a Byzantine worker that forges a token it
was never issued, and the G4 guarantee matrix never claimed Byzantine resistance: its
row 17 reads *"a stale worker/actor incarnation cannot publish"*, which is accidental
staleness.

What these tests establish, in the order they run:

1. the property **holds** on the registered-transition path when the real
   `SessionManager.publication_guard` is supplied;
2. the same stale publication **commits** when `publication_guard` is omitted — the
   lower-level API is fail-open, which is simultaneously the non-vacuity proof for
   test 1 and the finding itself;
3. **no non-test call site in the repository supplies a guard to
   `execute_registered_transition`** — so G4's Arm D was representative of every
   existing caller of that path rather than a misconfiguration peculiar to G4;
4. the wire and state-program paths in `server.py` **do** supply one, so the gap is
   specific to the registered-transition ABI and is not a claim about production;
5. epoch authority lives in a process-local `SessionManager` with no durable record,
   so it has **no memory across manager loss**. Characterised, not judged: whether
   that is exploitable depends on who issues tokens after a restart, which is
   untested.

None of this reruns G4 or changes its overall verdict, which stays `indeterminate`
for the reasons in `DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` §0.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.core.transition_registry import TransitionRegistry
from djinn.errors import StaleEpochError
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)
from djinn.server.session_manager import SessionManager

ROOT = Path(__file__).resolve().parents[1]
SESSION = "fencing-tenant"


def bump(*, tensors, metadata, inputs):
    """A minimal transition: increment the carried counter."""
    return {
        "tensors": {"x": tensors["x"] + 1.0},
        "metadata": {"step": int(metadata["step"]) + 1},
        "outputs": {},
    }


@pytest.fixture
def manager():
    made = SessionManager(vmu=None, heartbeat_timeout_secs=60,
                          monitor_interval_secs=60)
    try:
        yield made
    finally:
        made.close()


def _fenced_world(manager):
    store = PersistentStateStore(device=torch.device("cpu"),
                                host_capacity_bytes=8 * 1024 * 1024,
                                session_manager=manager)
    registry = TransitionRegistry()
    spec = registry.register(name="bump", implementation=bump,
                             input_schema={}, output_schema={})
    bundle = build_continuation(session_id=SESSION, continuation_id="c",
                                tensors={"x": torch.tensor([1.0])},
                                metadata={"step": 0})
    state_ids, versions = seed_continuation(store, session_id=SESSION,
                                            bundle=bundle)
    return store, registry, spec, state_ids, {k: int(v) for k, v in versions.items()}


def _request(spec, state_ids, versions, transition_id):
    return {
        "session_id": SESSION, "continuation_id": "c",
        "transition_id": transition_id,
        "transition_digest": spec.digest,
        "schema_version": spec.schema_version,
        "continuation_states": state_ids,
        "expected_versions": versions,
        "inputs": {},
    }


def _counter(store, state_ids) -> int:
    """The published counter, read through the decode path a caller would use.

    `bundle.metadata` is the encoded wire form, so it is restored rather than
    indexed directly.
    """
    bundle = read_continuation(store, session_id=SESSION, state_ids=state_ids)
    _tensors, metadata = restore_continuation(bundle, device=torch.device("cpu"))
    return int(metadata["step"])


# --------------------------------------------------------------- 1. the property


def test_a_stale_generation_cannot_publish_when_a_guard_is_supplied(manager):
    """Once g+1 is authoritative, a publication carrying g must not commit."""
    store, registry, spec, state_ids, versions = _fenced_world(manager)

    manager.accept_epoch(SESSION, 1)
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, "at-epoch-1"),
        publication_guard=lambda: manager.publication_guard(SESSION, 1))
    versions = {k: int(v) for k, v in receipt["versions"].items()}
    assert _counter(store, state_ids) == 1

    # A second incarnation takes the fence.
    assert manager.accept_epoch(SESSION, 2) == 2

    # The first incarnation, still holding epoch 1, attempts to publish.
    with pytest.raises(StaleEpochError, match="epoch 1 is stale"):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, state_ids, versions, "stale-at-epoch-1"),
            publication_guard=lambda: manager.publication_guard(SESSION, 1))

    assert _counter(store, state_ids) == 1, (
        "the fenced publication changed observable state, so the guard is held "
        "outside the publication point rather than across it")

    # ... and the current incarnation still works.
    execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, "at-epoch-2"),
        publication_guard=lambda: manager.publication_guard(SESSION, 2))
    assert _counter(store, state_ids) == 2


def test_a_monotonic_token_is_authoritative_without_encoding_process_facts(manager):
    """Two incarnations can never hold the same accepted authority.

    This is the question the earlier write-up conflated: the token binds the
    *logical* incarnation because allocation is monotone and validation is
    transactional. Nothing here inspects a PID.
    """
    manager.create_session(session_id=SESSION)
    assert manager.accept_epoch(SESSION, 5) == 5
    with pytest.raises(StaleEpochError):
        manager.accept_epoch(SESSION, 4)
    # Re-asserting the current token does not create a second authority.
    assert manager.accept_epoch(SESSION, 5) == 5
    assert manager.get_session_info(SESSION)["epoch"] == 5


# --------------------------------------------------------------- 2. non-vacuity


def test_the_same_stale_publication_commits_with_no_guard(manager):
    """The fail-open default, which is also test 1's non-vacuity proof.

    If this passed *and* test 1 passed, the guard would be doing nothing.
    """
    store, registry, spec, state_ids, versions = _fenced_world(manager)

    manager.accept_epoch(SESSION, 1)
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, "first"),
        publication_guard=lambda: manager.publication_guard(SESSION, 1))
    versions = {k: int(v) for k, v in receipt["versions"].items()}
    manager.accept_epoch(SESSION, 2)

    # Same stale caller, but the default `publication_guard=None`.
    execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, "stale-unfenced"))

    assert _counter(store, state_ids) == 2, (
        "an unfenced stale publication was refused, which would mean the fence is "
        "not the mechanism under test")


# --------------------------------------------------------------- 3./4. wiring


def _call_sites_without_guard(path: Path) -> list[int]:
    """Line numbers of `execute_registered_transition(...)` calls lacking a guard."""
    tree = ast.parse(path.read_text())
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        name = getattr(target, "attr", None) or getattr(target, "id", None)
        if name != "execute_registered_transition":
            continue
        if not any(kw.arg == "publication_guard" for kw in node.keywords):
            offenders.append(node.lineno)
    return offenders


def _production_sources() -> list[Path]:
    """Every non-test, non-G4 source that calls the registered-transition path."""
    sources = []
    for directory in ("djinn", "scripts"):
        for path in (ROOT / directory).rglob("*.py"):
            if "execute_registered_transition(" in path.read_text():
                sources.append(path)
    return sorted(sources)


def test_no_production_call_site_fences_the_registered_transition_path():
    """The row-17 finding, pinned so it cannot change silently.

    G4's Arm D omitted `publication_guard`. So does every other caller of this path
    in the tree: the F10/F11/F13 gates, the transport endpoint, the G3 seam, the
    blocker probe. Arm D was therefore *representative*, not misconfigured — which
    is the honest form of the finding and is worse for Djinn than "a G4 setup
    artifact", not better.

    If a caller is ever fenced, this test fails and the record must be updated in
    the same commit.
    """
    unfenced = {}
    for path in _production_sources():
        lines = _call_sites_without_guard(path)
        if lines:
            unfenced[str(path.relative_to(ROOT))] = lines
    assert unfenced, (
        "no unfenced call site remains; the registered-transition path is now "
        "fenced somewhere and DJINN_IDENTITY_COVERAGE_V1.md plus the claim ledger "
        "must be corrected in this commit")
    fenced = {
        str(path.relative_to(ROOT))
        for path in _production_sources()
        if "publication_guard" in path.read_text()
        and path.name != "registered_transition.py"
    }
    assert not fenced, (
        f"these production callers now mention publication_guard: {fenced}. "
        "Re-audit row 17 rather than leaving this test's premise stale.")


def test_the_wire_and_state_program_paths_do_supply_a_guard():
    """Scope limit, pinned: the gap is the ABI path, not the server."""
    server = (ROOT / "djinn" / "server" / "server.py").read_text()
    supplied = re.findall(
        r"publication_guard=lambda: session_manager\.publication_guard\(", server)
    assert len(supplied) >= 2, (
        "server.py no longer supplies the epoch fence to its publication points; "
        "the row-17 scope limit in the claim ledger depends on it doing so")
    assert "session_mgr.accept_epoch(session_id, epoch)" in server, (
        "server.py no longer advances the fence for epoch-bearing requests")
    assert "execute_registered_transition" not in server, (
        "server.py now imports the registered-transition path; if it is exposed "
        "over the wire, whether it is fenced there is a new question")


# --------------------------------------------------------------- 5. restart


def test_epoch_authority_has_no_memory_across_manager_loss():
    """Characterisation, not a verdict.

    `SessionLease.epoch` lives in a process-local dict. A fresh `SessionManager`
    starts every session at `epoch=None` and therefore accepts a token strictly
    lower than one a previous manager had already accepted. Djinn does preserve the
    fence across *identifier reuse* inside one manager -- `create_session` carries
    `previous_epoch` forward, and `tests/test_nsdi_session_epoch.py` covers it --
    but nothing carries it across the loss of the manager itself.

    Whether that is exploitable depends on who issues tokens after a restart, which
    this repository does not test. Recorded here so the question is visible instead
    of being assumed either way.
    """
    first = SessionManager(vmu=None, heartbeat_timeout_secs=60,
                           monitor_interval_secs=60)
    try:
        first.create_session(session_id=SESSION)
        assert first.accept_epoch(SESSION, 9) == 9
    finally:
        first.close()

    second = SessionManager(vmu=None, heartbeat_timeout_secs=60,
                            monitor_interval_secs=60)
    try:
        second.create_session(session_id=SESSION)
        assert second.get_session_info(SESSION)["epoch"] is None
        assert second.accept_epoch(SESSION, 3) == 3, (
            "a fresh manager refused a token below one a previous manager accepted, "
            "so authority now survives manager loss and the claim ledger's "
            "'unproved across process restart' entry must be corrected")
    finally:
        second.close()
