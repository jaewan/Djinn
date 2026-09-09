"""DDR-2: a continuation records which transition produced it.

Closes identity-coverage row 4, gap 3, found by G3's second seam — state produced
under a transition bound to model M1 executed happily under one bound to M2, with
differing digests and nothing noticing.

The design is deliberately not "refuse a mismatch". A session may legitimately
run more than one transition over one continuation: train and evaluate, a
corrected implementation after a fix, a schema migration. So provenance is
**recorded and exposed**, and a caller who needs the guarantee **asks for it**
with `expected_producer`. Absent, behaviour is exactly as before.

The two falsifiers that keep that honest are the last two: a seeded continuation
has no producer and must stay valid, and asking for the guarantee against a
continuation that has no producer must be **refused** rather than silently not
checked.
"""

from __future__ import annotations

import pytest
import torch

from djinn.core.continuation_bundle import (
    InvalidContinuationBundle,
    build_continuation,
    decode_continuation,
    encode_continuation,
    restore_continuation,
    validate_continuation,
)
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    RegisteredTransitionError,
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)


def scale_transition(*, tensors, metadata, inputs):
    return {"tensors": {"w": tensors["w"] * 2.0},
            "metadata": {"step": int(metadata["step"]) + 1},
            "outputs": {}}


def _setup(bind_model: str):
    store = PersistentStateStore(device=torch.device("cpu"))
    registry = TransitionRegistry()
    spec = registry.register(name="scale", implementation=scale_transition,
                             input_schema={}, output_schema={},
                             binds={"model": bind_model})
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"w": torch.ones(4)}, metadata={"step": 0})
    ids, versions = seed_continuation(store, session_id="s", bundle=bundle)
    return store, registry, spec, ids, versions


def _request(spec, ids, versions, tid, **extra):
    return {"session_id": "s", "continuation_id": "c", "transition_id": tid,
            "transition_digest": spec.digest, "schema_version": spec.schema_version,
            "continuation_states": ids, "expected_versions": versions,
            "inputs": {}, **extra}


# --- 1: a produced continuation carries its producer -----------------------


def test_a_produced_continuation_records_its_producer():
    store, registry, spec, ids, versions = _setup("M1")
    execute_registered_transition(store=store, registry=registry,
                                  request=_request(spec, ids, versions, "t0"))
    final = read_continuation(store, session_id="s", state_ids=ids)
    assert final.produced_by == spec.digest


# --- 2: a seeded continuation has none, and stays valid --------------------


def test_a_seeded_continuation_has_no_producer_and_is_valid():
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"w": torch.ones(4)}, metadata={"step": 0})
    assert bundle.produced_by is None
    validate_continuation(bundle)          # must not raise
    restore_continuation(bundle)           # and must restore


# --- 3 / 4 / 5: the opt-in check ------------------------------------------


def test_matching_expected_producer_is_admitted():
    store, registry, spec, ids, versions = _setup("M1")
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, ids, versions, "t0"))
    versions = {s: receipt["versions"][s] for s in ids.values()}
    execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, ids, versions, "t1", expected_producer=spec.digest))


def test_mismatching_expected_producer_is_refused():
    store, registry, spec, ids, versions = _setup("M1")
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, ids, versions, "t0"))
    versions = {s: receipt["versions"][s] for s in ids.values()}
    with pytest.raises(RegisteredTransitionError, match="was produced by transition"):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, ids, versions, "t1", expected_producer="b" * 64))


def test_absent_expected_producer_admits_regardless():
    """Multi-transition sessions stay legal by default. This is the whole point:
    a session may train and evaluate over one continuation, and the contract has
    no business calling the second transition illegitimate."""
    store, registry, spec_a, ids, versions = _setup("M1")
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec_a, ids, versions, "t0"))
    versions = {s: receipt["versions"][s] for s in ids.values()}

    registry_b = TransitionRegistry()
    spec_b = registry_b.register(name="scale", implementation=scale_transition,
                                 input_schema={}, output_schema={},
                                 binds={"model": "M2"})
    assert spec_a.digest != spec_b.digest
    execute_registered_transition(          # no expected_producer -> admitted
        store=store, registry=registry_b,
        request=_request(spec_b, ids, versions, "t1"))


# --- 6: asking for a guarantee that cannot be given is refused -------------


def test_expected_producer_against_a_seeded_continuation_is_refused():
    """A caller that asked for the guarantee must not silently get nothing."""
    store, registry, spec, ids, versions = _setup("M1")
    with pytest.raises(RegisteredTransitionError, match="records no producing transition"):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, ids, versions, "t0", expected_producer=spec.digest))


# --- 7: the G3 S2 scenario, both ways -------------------------------------


def test_the_g3_s2_scenario_refuses_when_asked_and_admits_when_not():
    """State from an M1-bound transition, executed under an M2-bound one.

    This is the seam G3 found, and the design in one test: refused when the
    caller requires provenance, admitted when it does not.
    """
    store, registry_a, spec_a, ids, versions = _setup("M1")
    receipt = execute_registered_transition(
        store=store, registry=registry_a, request=_request(spec_a, ids, versions, "t0"))
    versions = {s: receipt["versions"][s] for s in ids.values()}

    registry_b = TransitionRegistry()
    spec_b = registry_b.register(name="scale", implementation=scale_transition,
                                 input_schema={}, output_schema={},
                                 binds={"model": "M2"})

    # The guard a caller actually wants: "I am about to run transition B over
    # this state; require the state to have been produced by B." The recorded
    # producer is A, so this must refuse. (Requiring spec_a here would be
    # satisfied and admitted -- correctly, since the state WAS produced by A.)
    with pytest.raises(RegisteredTransitionError, match="was produced by transition"):
        execute_registered_transition(
            store=store, registry=registry_b,
            request=_request(spec_b, ids, versions, "t1",
                             expected_producer=spec_b.digest))

    execute_registered_transition(
        store=store, registry=registry_b,
        request=_request(spec_b, ids, versions, "t2"))


# --- provenance must survive the wire and be bound by the digest ----------


def test_producer_survives_the_wire_form():
    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"w": torch.ones(4)}, metadata={"step": 0},
                                produced_by="a" * 64)
    decoded = decode_continuation(encode_continuation(bundle))
    assert decoded.produced_by == "a" * 64


def test_tampering_with_the_producer_breaks_the_digest():
    """Provenance is in the canonical header, so it is covered by the bundle
    digest. Rewriting it without resealing must be refused."""
    import dataclasses

    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"w": torch.ones(4)}, metadata={"step": 0},
                                produced_by="a" * 64)
    tampered = dataclasses.replace(bundle, produced_by="b" * 64)
    with pytest.raises(InvalidContinuationBundle, match="digest mismatch"):
        validate_continuation(tampered)


def test_a_malformed_producer_is_refused():
    import dataclasses

    bundle = build_continuation(session_id="s", continuation_id="c",
                                tensors={"w": torch.ones(4)}, metadata={"step": 0})
    with pytest.raises(InvalidContinuationBundle, match="produced_by"):
        validate_continuation(dataclasses.replace(bundle, produced_by=""))
