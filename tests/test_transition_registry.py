"""DDR-1 step 2 falsifiers: transition registry and derived identity.

F6 — a digest addresses exactly one deployed implementation.
F7 — declared generator consumption never executes.

The first two tests are regressions for collisions an audit reproduced against
the previous, assertion-based identity scheme.
"""

from __future__ import annotations

import pytest
import torch

from djinn.core.transition_registry import (
    TRANSITION_SCHEMA_VERSION,
    AdmittedTransition,
    TransitionIdentityConflict,
    TransitionNotRegistered,
    TransitionRegistry,
    TransitionRegistryError,
    TransitionSchemaError,
    UnidentifiableTransition,
    UnsupportedTransition,
    admit_transition,
    code_digest,
    dependency_receipt,
    module_receipt,
    validate_schema,
    validate_values,
)

IN_SCHEMA = {"chunk": "tensor", "beam_width": "int"}
OUT_SCHEMA = {"tokens": {"kind": "list", "of": "int"}}


# Module-level implementations: a registered transition must be one.
def impl_a(**kwargs):
    return {"tokens": [1, 2, 3]}


def impl_b(**kwargs):
    return {"tokens": [9, 9, 9]}


def impl_a_same_body(**kwargs):
    return {"tokens": [1, 2, 3]}


def make_closure(n):
    def step(**kwargs):
        return n

    return step


@pytest.fixture
def registry():
    return TransitionRegistry()


def _register(registry, implementation=impl_a, **kwargs):
    params = {
        "name": "stream_step",
        "implementation": implementation,
        "input_schema": IN_SCHEMA,
        "output_schema": OUT_SCHEMA,
    }
    params.update(kwargs)
    return registry.register(**params)


# ------------------------------------------- audit regressions (F6, INV-6)


def test_f6_caller_cannot_assert_content_to_force_a_collision(registry):
    """Regression: the old scheme hashed caller-supplied `source` bytes.

    Two different callables registered under identical claimed source received
    one digest, and the second registration silently returned the first
    implementation, so a caller who registered `b` would execute `a`. Identity
    is now derived, and `source` is gone: there is no parameter through which
    content can be asserted.
    """
    with pytest.raises(TypeError):
        registry.register(
            name="stream_step",
            implementation=impl_b,
            input_schema=IN_SCHEMA,
            output_schema=OUT_SCHEMA,
            source=b"SAME",
        )
    first = _register(registry, implementation=impl_a)
    second = _register(registry, implementation=impl_b)
    assert first.digest != second.digest
    assert registry.resolve(first.digest).implementation is impl_a
    assert registry.resolve(second.digest).implementation is impl_b


def test_f6_closures_are_refused_rather_than_colliding(registry):
    """Regression: `inspect.getsource` gave every closure from one factory the
    same text, so make(2) and make(3) collided with no caller override."""
    with pytest.raises(UnidentifiableTransition, match="closure"):
        _register(registry, implementation=make_closure(2))
    assert len(registry) == 0


def test_f6_locally_defined_functions_are_refused(registry):
    def local_impl(**kwargs):
        return {}

    with pytest.raises(UnidentifiableTransition, match="module-level"):
        _register(registry, implementation=local_impl)


def test_f6_lambdas_are_refused(registry):
    with pytest.raises(UnidentifiableTransition):
        _register(registry, implementation=lambda **k: {})


def test_f6_expected_digest_is_verified_never_trusted(registry):
    spec = _register(registry, implementation=impl_a)
    with pytest.raises(TransitionIdentityConflict, match="verified, never trusted"):
        _register(registry, implementation=impl_b, expected_digest=spec.digest)
    assert registry.resolve(spec.digest).implementation is impl_a


def test_f6_identical_bodies_in_different_functions_differ(registry):
    """Same source text, different deployed symbol: different identity."""
    first = _register(registry, implementation=impl_a)
    second = _register(registry, implementation=impl_a_same_body)
    assert first.digest != second.digest
    assert first.code_sha256 != second.code_sha256


def test_f6_code_digest_tracks_the_code_object():
    assert code_digest(impl_a) == code_digest(impl_a)
    assert code_digest(impl_a) != code_digest(impl_b)
    assert code_digest(impl_a) != code_digest(impl_a_same_body)


def test_f6_identical_artifact_registers_idempotently(registry):
    first = _register(registry, implementation=impl_a)
    second = _register(registry, implementation=impl_a)
    assert first.digest == second.digest
    assert len(registry) == 1


def test_f6_explicit_rebind_is_refused(registry):
    spec = _register(registry, implementation=impl_a)
    with pytest.raises(TransitionIdentityConflict, match="cannot be rebound"):
        registry.rebind(spec.digest, impl_b)
    assert registry.resolve(spec.digest).implementation is impl_a


def test_f6_a_name_never_silently_addresses_one_of_two(registry):
    _register(registry, implementation=impl_a)
    _register(registry, implementation=impl_b)
    assert len(registry.digests_for_name("stream_step")) == 2
    with pytest.raises(TransitionIdentityConflict, match="address by digest"):
        registry.resolve_by_name("stream_step")


def test_f6_unambiguous_name_resolves(registry):
    spec = _register(registry, implementation=impl_a)
    assert registry.resolve_by_name("stream_step").digest == spec.digest


def test_f6_changing_the_declared_schema_changes_identity(registry):
    first = _register(registry, implementation=impl_a)
    second = _register(
        registry,
        implementation=impl_a,
        input_schema={"chunk": "tensor", "beam_width": "int", "extra": "str"},
    )
    assert first.digest != second.digest


def test_f6_unregistered_and_malformed_digests_are_refused(registry):
    with pytest.raises(TransitionNotRegistered):
        registry.resolve("f" * 64)
    with pytest.raises(TransitionNotRegistered, match="SHA-256"):
        registry.resolve("not-a-digest")


def test_f6_builtins_cannot_be_registered(registry):
    with pytest.raises(UnidentifiableTransition):
        _register(registry, implementation=len)
    assert len(registry) == 0


# -------------------------------------------------- derived-identity inputs


def test_module_receipt_binds_the_deployed_file():
    receipt = module_receipt(impl_a)
    assert receipt["qualname"] == "impl_a"
    assert receipt["file"].endswith("test_transition_registry.py")
    assert len(receipt["file_sha256"]) == 64


def test_declared_dependencies_are_resolved_and_fold_into_identity(registry):
    plain = _register(registry, implementation=impl_a)
    with_dep = _register(registry, implementation=impl_a, dependencies=["torch"])
    assert plain.digest != with_dep.digest
    assert "torch" in with_dep.dependencies
    assert with_dep.dependencies["torch"]["version"]
    assert len(with_dep.dependencies["torch"]["record_sha256"]) == 64


def test_a_missing_declared_dependency_is_refused(registry):
    with pytest.raises(UnidentifiableTransition, match="not installed"):
        _register(registry, implementation=impl_a, dependencies=["definitely-not-a-package"])


def test_dependency_receipt_hashes_record_contents_not_filenames():
    """The audit found filenames being hashed instead of RECORD contents."""
    receipt = dependency_receipt(["torch"])["torch"]
    from importlib.metadata import distribution
    import hashlib

    record = distribution("torch").read_text("RECORD") or ""
    assert receipt["record_sha256"] == hashlib.sha256(record.encode()).hexdigest()
    names_only = hashlib.sha256(
        "\n".join(sorted(str(f) for f in (distribution("torch").files or []))).encode()
    ).hexdigest()
    assert receipt["record_sha256"] != names_only


def test_declared_binds_fold_into_identity(registry):
    """A transition depending on registered immutable content must declare it."""
    plain = _register(registry, implementation=impl_a)
    bound = _register(registry, implementation=impl_a, binds={"model": "bundle-v1"})
    other = _register(registry, implementation=impl_a, binds={"model": "bundle-v2"})
    assert len({plain.digest, bound.digest, other.digest}) == 3


# ------------------------------------------------------ schema immutability


def test_registered_schema_is_immutable_after_hashing(registry):
    """Regression: a nested descriptor could be changed under a fixed digest."""
    schema = {"x": {"kind": "record", "fields": {"a": "int"}}}
    spec = registry.register(
        name="m", implementation=impl_a, input_schema=schema, output_schema=OUT_SCHEMA
    )
    schema["x"]["fields"]["a"] = "str"  # mutate the caller's copy
    assert spec.input_schema["x"]["fields"]["a"] == "int", "registry kept its own copy"
    with pytest.raises(TypeError):
        spec.input_schema["x"]["fields"]["a"] = "str"
    with pytest.raises(TypeError):
        spec.input_schema["x"] = "int"


def test_schema_depth_is_bounded():
    descriptor: object = "int"
    for _ in range(40):
        descriptor = {"kind": "list", "of": descriptor}
    with pytest.raises(TransitionSchemaError, match="nests deeper"):
        validate_schema({"deep": descriptor}, label="input")


# ------------------------------------------------------------------ F7 (INV-8)


def test_f7_generator_consumption_is_refused_at_registration(registry):
    with pytest.raises(UnsupportedTransition, match="rng_not_carried"):
        _register(registry, implementation=impl_a, generators_consumed=["torch_cpu"])
    assert len(registry) == 0


def test_f7_generator_consumption_is_refused_at_admission(registry):
    spec = _register(registry, implementation=impl_a)
    with pytest.raises(UnsupportedTransition, match="rng_not_carried"):
        admit_transition(
            registry,
            {
                "transition_digest": spec.digest,
                "schema_version": spec.schema_version,
                "inputs": {"chunk": torch.zeros(2), "beam_width": 10},
                "generators_consumed": ["python"],
            },
        )


def test_f7_no_declared_generators_is_admitted(registry):
    spec = _register(registry, implementation=impl_a)
    admitted = admit_transition(
        registry,
        {
            "transition_digest": spec.digest,
            "schema_version": spec.schema_version,
            "inputs": {"chunk": torch.zeros(2), "beam_width": 10},
        },
    )
    assert isinstance(admitted, AdmittedTransition)
    assert admitted.spec.digest == spec.digest


# ------------------------------------------------------------- admission


def test_admission_refuses_unregistered_digest(registry):
    with pytest.raises(TransitionNotRegistered):
        admit_transition(
            registry, {"transition_digest": "a" * 64, "schema_version": 2, "inputs": {}}
        )


def test_admission_refuses_schema_version_mismatch(registry):
    spec = _register(registry, implementation=impl_a)
    with pytest.raises(TransitionSchemaError, match="schema version"):
        admit_transition(
            registry,
            {
                "transition_digest": spec.digest,
                "schema_version": spec.schema_version + 1,
                "inputs": {"chunk": torch.zeros(2), "beam_width": 10},
            },
        )


def test_admission_refuses_missing_undeclared_and_mistyped_inputs(registry):
    spec = _register(registry, implementation=impl_a)
    base = {"transition_digest": spec.digest, "schema_version": spec.schema_version}
    with pytest.raises(TransitionSchemaError, match="missing"):
        admit_transition(registry, {**base, "inputs": {"chunk": torch.zeros(2)}})
    with pytest.raises(TransitionSchemaError, match="undeclared"):
        admit_transition(
            registry,
            {**base, "inputs": {"chunk": torch.zeros(2), "beam_width": 1, "x": 1}},
        )
    with pytest.raises(TransitionSchemaError, match="must be a tensor"):
        admit_transition(registry, {**base, "inputs": {"chunk": [1], "beam_width": 1}})


def test_admission_refuses_a_bool_where_an_int_is_declared(registry):
    """bool is an int subclass; the schema must not accept it silently."""
    spec = _register(registry, implementation=impl_a)
    with pytest.raises(TransitionSchemaError, match="must be an int"):
        admit_transition(
            registry,
            {
                "transition_digest": spec.digest,
                "schema_version": spec.schema_version,
                "inputs": {"chunk": torch.zeros(2), "beam_width": True},
            },
        )


# ------------------------------------------------------------------ schemas


def test_nested_schema_accepts_the_emformer_beam_shape():
    schema = {
        "beam": {
            "kind": "list",
            "of": {
                "kind": "record",
                "fields": {"tokens": {"kind": "list", "of": "int"}, "score": "float"},
            },
        }
    }
    validate_schema(schema, label="input")
    validate_values(
        {"beam": [{"tokens": [1, 2], "score": -0.5}]}, schema, label="inputs"
    )


def test_nested_schema_refuses_a_bad_leaf():
    schema = {
        "beam": {
            "kind": "list",
            "of": {"kind": "record", "fields": {"tokens": {"kind": "list", "of": "int"}}},
        }
    }
    with pytest.raises(TransitionSchemaError, match=r"beam\[0\].tokens\[1\]"):
        validate_values({"beam": [{"tokens": [1, "two"]}]}, schema, label="inputs")


def test_unknown_and_malformed_schema_types_are_refused():
    with pytest.raises(TransitionSchemaError, match="unknown type"):
        validate_schema({"x": "callable"}, label="input")
    with pytest.raises(TransitionSchemaError, match="malformed"):
        validate_schema({"x": 17}, label="input")


def test_registry_is_thread_safe_under_concurrent_identical_registration():
    import threading

    registry = TransitionRegistry()
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker():
        try:
            barrier.wait()
            _register(registry, implementation=impl_a)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    assert len(registry) == 1
