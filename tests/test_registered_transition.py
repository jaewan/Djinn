"""DDR-1 step 3 falsifiers: registered-transition execution over the store.

F5 — two writers from one base version: exactly one wins, the loser changes
     nothing.
F9 — a failure between staging and publication leaves every version unchanged
     and publishes nothing partially.

Step 3 is the only step that touches the concurrency core, and it touches it by
calling it. These tests exercise the guarantees *through* the registered
transition path rather than trusting that the store's own tests still cover them.
"""

from __future__ import annotations

import threading

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.core.transition_registry import (
    TransitionRegistry,
    TransitionSchemaError,
    UnsupportedTransition,
)
from djinn.server.persistent_state_store import (
    PersistentStateStore,
    StateVersionConflict,
)
from djinn.server.registered_transition import (
    MANIFEST_STATE_KEY,
    PAYLOAD_STATE_KEY,
    RegisteredTransitionError,
    continuation_state_values,
    execute_registered_transition,
    join_continuation,
    read_continuation,
    seed_continuation,
    split_continuation,
)

SESSION = "sess-1"
IN_SCHEMA = {"delta": "float"}
OUT_SCHEMA = {"applied": "float"}


def bump(*, tensors, metadata, inputs):
    """Add `delta` to every tensor, in place, and advance the step counter.

    In-place is not an incidental choice. An out-of-place op over two views of
    one storage allocates two independent results, so the alias partition is
    destroyed by the transition itself before the store is ever involved. A
    transition that must preserve aliasing has to mutate the storage it was
    given; `bump_out_of_place` below pins the contrasting behaviour.
    """
    delta = float(inputs["delta"])
    for value in tensors.values():
        value.add_(delta)
    meta = dict(metadata or {})
    meta["step"] = int(meta.get("step", 0)) + 1
    return {"tensors": tensors, "metadata": meta, "outputs": {"applied": delta}}


def bump_out_of_place(*, tensors, metadata, inputs):
    """The same arithmetic, allocating fresh tensors instead of mutating."""
    delta = float(inputs["delta"])
    updated = {name: value + delta for name, value in tensors.items()}
    meta = dict(metadata or {})
    meta["step"] = int(meta.get("step", 0)) + 1
    return {"tensors": updated, "metadata": meta, "outputs": {"applied": delta}}


def explode(*, tensors, metadata, inputs):
    """A transition that fails mid-flight."""
    raise RuntimeError("transition failed mid-flight")


def grow(*, tensors, metadata, inputs):
    """Add storages, as Emformer's beam does between boundaries."""
    extra = {f"extra{i}": torch.full((4,), float(i)) for i in range(5)}
    return {"tensors": {**tensors, **extra}, "metadata": metadata,
            "outputs": {"applied": 0.0}}


def drop_a_storage(*, tensors, metadata, inputs):
    """Return fewer tensors than it received, changing the storage set."""
    remaining = dict(tensors)
    remaining.pop(sorted(remaining)[0])
    return {"tensors": remaining, "metadata": metadata, "outputs": {"applied": 0.0}}


@pytest.fixture
def store():
    return PersistentStateStore(device=torch.device("cpu"))


@pytest.fixture
def registry():
    return TransitionRegistry()


@pytest.fixture
def spec(registry):
    return registry.register(
        name="bump",
        implementation=bump,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )


def _aliased_bundle():
    """A continuation whose two tensors share one storage."""
    base = torch.zeros(8, dtype=torch.float32)
    return build_continuation(
        session_id=SESSION,
        continuation_id="cont-1",
        tensors={"left": base[:4], "right": base[4:]},
        metadata={"step": 0},
    )


def _seed(store, bundle):
    return seed_continuation(store, session_id=SESSION, bundle=bundle)


def _request(spec, state_ids, versions, *, transition_id="t1", delta=1.0,
             continuation_id="cont-1"):
    return {
        "session_id": SESSION,
        "continuation_id": continuation_id,
        "transition_id": transition_id,
        "transition_digest": spec.digest,
        "schema_version": spec.schema_version,
        "continuation_states": state_ids,
        "expected_versions": versions,
        "inputs": {"delta": delta},
    }


def _read_bundle(store, state_ids):
    return read_continuation(store, session_id=SESSION, state_ids=state_ids)


# ------------------------------------------------------------------- basics


def test_split_and_join_round_trip():
    bundle = _aliased_bundle()
    manifest, payload = split_continuation(bundle)
    rebuilt = join_continuation(manifest, payload)
    assert rebuilt.digest == bundle.digest
    assert rebuilt.charged_bytes == bundle.charged_bytes


def test_a_continuation_always_occupies_exactly_two_states():
    """The storage graph lives in the manifest, so the state set is fixed."""
    small = build_continuation(
        session_id=SESSION, continuation_id="c", tensors={"a": torch.zeros(2)}
    )
    big = build_continuation(
        session_id=SESSION,
        continuation_id="c",
        tensors={f"t{i}": torch.zeros(4) for i in range(50)},
    )
    assert set(continuation_state_values(small)) == {MANIFEST_STATE_KEY, PAYLOAD_STATE_KEY}
    assert set(continuation_state_values(big)) == {MANIFEST_STATE_KEY, PAYLOAD_STATE_KEY}
    assert len(big.storages) == 50


def test_join_detects_a_corrupted_payload():
    bundle = _aliased_bundle()
    manifest, payload = split_continuation(bundle)
    corrupted = bytearray(payload)
    corrupted[0] ^= 0xFF
    with pytest.raises(Exception):
        join_continuation(manifest, bytes(corrupted))


def test_join_detects_a_truncated_payload():
    bundle = _aliased_bundle()
    manifest, payload = split_continuation(bundle)
    with pytest.raises(Exception):
        join_continuation(manifest, payload[:-4])


def test_transition_executes_and_publishes(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)

    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions)
    )
    assert receipt["status"] == "success"
    assert receipt["replayed"] is False
    assert receipt["outputs"] == {"applied": 1.0}
    assert all(version == 1 for version in receipt["versions"].values())

    after = _read_bundle(store, state_ids)
    restored, metadata = restore_continuation(after)
    assert metadata["step"] == 1
    assert torch.equal(restored["left"], torch.ones(4))
    assert torch.equal(restored["right"], torch.ones(4))


@pytest.mark.parametrize("compact", [False, True])
def test_alias_partition_survives_a_published_transition(store, registry, spec, compact):
    """The point of the representation: aliasing survives the store round trip."""
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions),
        compact_host_staging=compact,
    )
    after = _read_bundle(store, state_ids)
    restored, _ = restore_continuation(after)
    left, right = restored["left"], restored["right"]
    assert left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    left[0] = 5.0
    whole = torch.empty(0, dtype=torch.float32)
    whole.set_(left.untyped_storage(), 0, (8,), (1,))
    assert whole[0].item() == 5.0


def test_identical_resubmission_replays_without_recomputing(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions)

    first = execute_registered_transition(store=store, registry=registry, request=request)
    second = execute_registered_transition(store=store, registry=registry, request=request)

    assert first["replayed"] is False
    assert second["replayed"] is True
    assert second["versions"] == first["versions"]
    after = _read_bundle(store, state_ids)
    restored, metadata = restore_continuation(after)
    assert metadata["step"] == 1, "a replay must not apply the transition twice"


# ------------------------------------------------------------------ F5 (INV-1)


@pytest.mark.parametrize("compact", [False, True])
def test_f5_two_writers_from_one_base_version_have_one_winner(store, registry, spec, compact):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)

    barrier = threading.Barrier(2)
    results: dict[str, Any] = {}
    errors: list[BaseException] = []

    def writer(tag: str, delta: float):
        try:
            barrier.wait()
            results[tag] = execute_registered_transition(
                store=store,
                registry=registry,
                request=_request(
                    spec, state_ids, versions, transition_id=f"t-{tag}", delta=delta
                ),
                compact_host_staging=compact,
            )
        except StateVersionConflict as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=("a", 1.0)),
        threading.Thread(target=writer, args=("b", 2.0)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 1, f"exactly one writer must win, got {sorted(results)}"
    assert len(errors) == 1, "the loser must be refused, not silently dropped"

    after = _read_bundle(store, state_ids)
    restored, metadata = restore_continuation(after)
    assert metadata["step"] == 1, "the loser must not have applied its transition"
    winner_delta = 1.0 if "a" in results else 2.0
    assert torch.equal(restored["left"], torch.full((4,), winner_delta))


def test_f5_the_loser_can_retry_from_the_new_version(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions)
    )
    stale = _request(spec, state_ids, versions, transition_id="t2", delta=3.0)
    with pytest.raises(StateVersionConflict):
        execute_registered_transition(store=store, registry=registry, request=stale)

    fresh_versions = {state_id: 1 for state_id in state_ids.values()}
    receipt = execute_registered_transition(
        store=store,
        registry=registry,
        request=_request(spec, state_ids, fresh_versions, transition_id="t2", delta=3.0),
    )
    assert all(version == 2 for version in receipt["versions"].values())


# ------------------------------------------------------------------ F9 (INV-7)


@pytest.mark.parametrize("compact", [False, True])
def test_f9_failure_between_staging_and_publication_changes_nothing(store, registry, spec, compact):
    """Models worker death at the publication point."""
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    before = _read_bundle(store, state_ids)

    class Boom(RuntimeError):
        pass

    def exploding_guard():
        raise Boom("worker died before publication")

    with pytest.raises(Boom):
        execute_registered_transition(
            store=store,
            registry=registry,
            request=_request(spec, state_ids, versions),
            publication_guard=exploding_guard,
            compact_host_staging=compact,
        )

    for state_id in state_ids.values():
        _, version = store.read_versioned(state_id=state_id, session_id=SESSION)
        assert version == 0, "no version may advance when publication fails"
    after = _read_bundle(store, state_ids)
    assert after.digest == before.digest, "no partial publication"


def test_compact_staging_publishes_the_same_wire_bytes_and_replays(registry, spec):
    outcomes = []
    for compact in (False, True):
        store = PersistentStateStore(device="cpu")
        states, versions = _seed(store, _aliased_bundle())
        request = _request(spec, states, versions)
        stages = {}
        first = execute_registered_transition(
            store=store, registry=registry, request=request, compact_host_staging=compact,
            copy_observer=lambda stage, size, *_: stages.__setitem__(stage, stages.get(stage, 0) + size),
        )
        replay = execute_registered_transition(
            store=store, registry=registry, request=request, compact_host_staging=compact,
        )
        assert replay["replayed"] and replay["versions"] == first["versions"]
        outcomes.append((split_continuation(_read_bundle(store, states)), stages))
    (original, original_stages), (optimized, optimized_stages) = outcomes
    assert original == optimized
    for stage in ("restore_host_bytearray", "build_immutable_payload"):
        assert original_stages[stage] and stage not in optimized_stages
    assert optimized_stages["state_bytearray"] < original_stages["state_bytearray"]


def test_f9_a_failing_transition_body_changes_nothing(store, registry):
    spec = registry.register(
        name="explode",
        implementation=explode,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    before = _read_bundle(store, state_ids)

    with pytest.raises(RuntimeError, match="mid-flight"):
        execute_registered_transition(
            store=store, registry=registry, request=_request(spec, state_ids, versions)
        )

    for state_id in state_ids.values():
        _, version = store.read_versioned(state_id=state_id, session_id=SESSION)
        assert version == 0
    assert _read_bundle(store, state_ids).digest == before.digest


def test_f9_borrows_are_released_after_a_failure(store, registry):
    """A failed transition must not leave a state pinned forever."""
    spec = registry.register(
        name="explode2",
        implementation=explode,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    with pytest.raises(RuntimeError):
        execute_registered_transition(
            store=store, registry=registry, request=_request(spec, state_ids, versions)
        )
    # a release would block indefinitely if the borrow leaked
    for state_id in state_ids.values():
        assert store.release(state_id=state_id, session_id=SESSION) is True


# -------------------------------------------------------- admission refusals


def test_unregistered_transition_is_refused_before_touching_state(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions)
    request["transition_digest"] = "a" * 64
    with pytest.raises(Exception):
        execute_registered_transition(store=store, registry=registry, request=request)
    for state_id in state_ids.values():
        _, version = store.read_versioned(state_id=state_id, session_id=SESSION)
        assert version == 0


def test_declared_generator_consumption_is_refused(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions)
    request["generators_consumed"] = ["torch_cpu"]
    with pytest.raises(UnsupportedTransition, match="rng_not_carried"):
        execute_registered_transition(store=store, registry=registry, request=request)


def test_bad_inputs_are_refused(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions)
    request["inputs"] = {"delta": "not-a-float"}
    with pytest.raises(TransitionSchemaError):
        execute_registered_transition(store=store, registry=registry, request=request)


def test_expected_versions_must_name_every_continuation_state(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    partial = dict(list(versions.items())[:1])
    request = _request(spec, state_ids, partial)
    with pytest.raises(RegisteredTransitionError, match="exactly the continuation"):
        execute_registered_transition(store=store, registry=registry, request=request)


def test_dropping_a_storage_publishes_atomically(store, registry):
    """A shrinking storage graph needs no state deallocation."""
    spec = registry.register(
        name="drop",
        implementation=drop_a_storage,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )
    bundle = build_continuation(
        session_id=SESSION,
        continuation_id="cont-2",
        tensors={"a": torch.zeros(4), "b": torch.ones(4)},
        metadata={"step": 0},
    )
    state_ids, versions = _seed(store, bundle)
    assert len(bundle.storages) == 2
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, continuation_id="cont-2"),
    )
    assert receipt["server_resource_receipt"]["unique_storage_count"] == 1
    after = _read_bundle(store, state_ids)
    assert len(after.storages) == 1
    assert set(entry["name"] for entry in after.tensors) == {"b"}


def test_a_growing_storage_graph_publishes_atomically(store, registry):
    """Emformer's graph grows between boundaries; that must not need new states."""
    spec = registry.register(
        name="grow", implementation=grow,
        input_schema=IN_SCHEMA, output_schema=OUT_SCHEMA,
    )
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    assert len(bundle.storages) == 1
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions)
    )
    assert receipt["server_resource_receipt"]["unique_storage_count"] == 6
    assert set(receipt["versions"]) == set(state_ids.values())
    after = _read_bundle(store, state_ids)
    assert len(after.storages) == 6


def test_receipt_charges_unique_storage_once(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions)
    )
    accounting = receipt["server_resource_receipt"]
    assert accounting["unique_storage_count"] == 1
    assert accounting["charged_continuation_bytes"] == 8 * 4
    assert accounting["complete_tensor_accounting"] is True


def test_an_out_of_place_transition_changes_the_storage_graph_and_is_allowed(
    store, registry
):
    """An ordinary out-of-place op over aliased views splits the storage graph.

    Two views of one storage plus `a + delta` yields two independent results, so
    the graph goes from one storage to two. That is a real semantic change and
    the caller should see it, but it is no longer a *refusal*: the graph is
    described by the manifest, so the state set stays at two and the change
    publishes atomically. A transition that means to preserve aliasing must
    mutate in place; `bump` does, and `test_alias_partition_survives_...` pins it.
    """
    spec = registry.register(
        name="bump_out_of_place",
        implementation=bump_out_of_place,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    assert len(bundle.storages) == 1

    receipt = execute_registered_transition(
        store=store, registry=registry, request=_request(spec, state_ids, versions)
    )
    assert receipt["server_resource_receipt"]["unique_storage_count"] == 2
    after = _read_bundle(store, state_ids)
    restored, _ = restore_continuation(after)
    assert (
        restored["left"].untyped_storage().data_ptr()
        != restored["right"].untyped_storage().data_ptr()
    ), "out-of-place genuinely un-aliases; the receipt reports the new graph"


def test_an_out_of_place_transition_over_unaliased_state_is_fine(store, registry):
    """The refusal is about topology change, not about out-of-place ops."""
    spec = registry.register(
        name="bump_out_of_place",
        implementation=bump_out_of_place,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
    )
    bundle = build_continuation(
        session_id=SESSION,
        continuation_id="cont-3",
        tensors={"a": torch.zeros(4), "b": torch.ones(4)},
        metadata={"step": 0},
    )
    state_ids, versions = _seed(store, bundle)
    receipt = execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, continuation_id="cont-3"),
    )
    assert receipt["status"] == "success"


# ------------------------- Section 9 blockers 1, 2, 8: permanent regressions


def test_same_operation_id_with_different_inputs_is_a_collision(store, registry, spec):
    """Section 9 blocker 1.

    Replay was keyed on the transition identity, so a second request differing
    only in its inputs was answered with the first one's outcome: it never
    executed and its caller saw success. The key is now the complete request.
    """
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)

    first = execute_registered_transition(
        store=store, registry=registry,
        request=_request(spec, state_ids, versions, transition_id="op-1", delta=1.0),
    )
    assert first["replayed"] is False

    from djinn.server.persistent_state_store import StateTransitionCollision

    with pytest.raises(StateTransitionCollision):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, state_ids, versions, transition_id="op-1", delta=999.0),
        )
    after = _read_bundle(store, state_ids)
    restored, metadata = restore_continuation(after)
    assert metadata["step"] == 1, "the colliding request must not have executed"
    assert torch.equal(restored["left"], torch.ones(4))


def test_identical_resubmission_still_replays_after_the_fix(store, registry, spec):
    """The collision fix must not break ordinary acknowledgement-loss retries."""
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions, transition_id="op-1", delta=1.0)
    first = execute_registered_transition(store=store, registry=registry, request=request)
    again = execute_registered_transition(store=store, registry=registry, request=request)
    assert first["replayed"] is False and again["replayed"] is True
    assert again["versions"] == first["versions"]


def test_a_continuation_from_another_session_is_refused(store, registry, spec):
    """Section 9 blocker 2: the stored bundle's identity must match the request."""
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    foreign = build_continuation(
        session_id="ATTACKER", continuation_id="OTHER",
        tensors={"left": torch.zeros(4), "right": torch.zeros(4)},
        metadata={"step": 0},
    )
    values = continuation_state_values(foreign, device=store.device)
    for key, state_id in state_ids.items():
        store.write(state_id=state_id, session_id=SESSION, tensor=values[key])
    fresh = {
        sid: store.read_versioned(state_id=sid, session_id=SESSION)[1]
        for sid in state_ids.values()
    }
    with pytest.raises(RegisteredTransitionError, match="declares session"):
        execute_registered_transition(
            store=store, registry=registry,
            request=_request(spec, state_ids, fresh, transition_id="op-2"),
        )


def test_a_request_must_name_its_continuation(store, registry, spec):
    bundle = _aliased_bundle()
    state_ids, versions = _seed(store, bundle)
    request = _request(spec, state_ids, versions)
    del request["continuation_id"]
    with pytest.raises(RegisteredTransitionError, match="continuation_id is required"):
        execute_registered_transition(store=store, registry=registry, request=request)


def test_a_hostile_manifest_is_refused_before_it_is_parsed():
    """Section 9 blocker 8: a bound must precede the parser, not follow it."""
    from djinn.server.registered_transition import (
        MAX_MANIFEST_BYTES, check_manifest_bounds,
    )

    bundle = _aliased_bundle()
    _manifest, payload = split_continuation(bundle)

    nested = b'{"a":' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    with pytest.raises(Exception) as excinfo:
        join_continuation(nested, payload)
    assert "nests deeper" in str(excinfo.value), "must be a bound, not a RecursionError"

    with pytest.raises(Exception, match="over the"):
        check_manifest_bounds(b"{" + b" " * (MAX_MANIFEST_BYTES + 1))


def test_manifest_bound_ignores_brackets_inside_strings():
    """The pre-parse depth scan must not be fooled by string contents."""
    from djinn.server.registered_transition import check_manifest_bounds

    check_manifest_bounds(b'{"note": "[[[[[[[[[[ not real nesting ]]]]]]]]]]"}')
    check_manifest_bounds(b'{"note": "escaped quote \\" and [[["}')
