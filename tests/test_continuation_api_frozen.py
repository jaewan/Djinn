"""The frozen continuation API. Changing anything here is a deliberate act.

`EXPERIMENTS/…` protocols govern experiments; this file governs the *interface*.
It exists because a frozen API documented only in prose is not frozen: nothing
stops a refactor from renaming a manifest field, widening a limit, or dropping a
required request key, and every sealed artifact and every recorded history would
silently stop meaning what it meant.

If a change here is intended, the rule is the same one `RUNTIME_INTERFACE.md`
applies to the wire: bump the version (`CONTINUATION_SCHEMA`,
`TRANSITION_SCHEMA_VERSION`, or `ReferenceModel.MODEL_VERSION`), update this
file in the same commit, and re-verify. Silent mutation is not permitted.
"""

from __future__ import annotations

import inspect

import pytest
import torch

import djinn.core.continuation_bundle as cb
import djinn.core.history as hi
import djinn.core.transition_registry as tr
import djinn.server.registered_transition as rt


# ------------------------------------------------------------ versions


def test_frozen_versions():
    assert cb.CONTINUATION_SCHEMA == "djinn.continuation/v4"
    assert tr.TRANSITION_SCHEMA_VERSION == 2
    assert hi.ReferenceModel.MODEL_VERSION == 1


# ------------------------------------------------------- public surface


FROZEN_SURFACE = {
    "djinn.core.continuation_bundle": {
        "ContinuationBundle", "TensorRef",
        "InvalidContinuationBundle", "UnsupportedContinuationState",
        "build_continuation", "validate_continuation", "restore_continuation",
        "encode_continuation", "decode_continuation",
    },
    "djinn.core.transition_registry": {
        "TransitionRegistry", "TransitionSpec", "AdmittedTransition",
        "TransitionRegistryError", "TransitionNotRegistered",
        "TransitionIdentityConflict", "UnidentifiableTransition",
        "UnsupportedTransition", "TransitionSchemaError",
        "admit_transition", "canonical_request_digest", "transition_identity",
        "code_digest", "module_receipt", "dependency_receipt",
        "validate_schema", "validate_values",
    },
    "djinn.core.history": {
        "Event", "HistoryRecorder", "ReferenceModel", "Violation", "check_history",
    },
}


@pytest.mark.parametrize("module_name", sorted(FROZEN_SURFACE))
def test_frozen_public_surface_is_present(module_name):
    module = {"djinn.core.continuation_bundle": cb,
              "djinn.core.transition_registry": tr,
              "djinn.core.history": hi}[module_name]
    missing = FROZEN_SURFACE[module_name] - set(dir(module))
    assert not missing, f"{module_name} lost frozen names: {sorted(missing)}"


def test_core_modules_do_not_depend_on_the_server():
    """Substrate neutrality: the core must not import the server, Ray, vLLM or
    SGLang. The integration decision names this dependency direction as the
    design requirement, so it is enforced rather than described."""
    import subprocess
    import sys

    code = (
        "import djinn.core.continuation_bundle, djinn.core.transition_registry, "
        "djinn.core.history, sys; "
        "bad=[m for m in sys.modules if m.startswith(('djinn.server','ray','vllm','sglang'))]; "
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", f"core pulled in {out.stdout.strip()}"


# --------------------------------------------------- bundle wire shape


def test_frozen_bundle_manifest_fields():
    bundle = cb.build_continuation(
        session_id="s", continuation_id="c",
        tensors={"x": torch.zeros(2)}, metadata={"k": 1},
    )
    assert set(bundle.storages[0]) == {
        "storage_id", "nbytes", "device_class", "offset", "sha256"
    }
    assert set(bundle.tensors[0]) == {
        "name", "storage_id", "dtype", "shape", "stride", "storage_offset",
        "requires_grad",
    }
    assert set(cb.encode_continuation(bundle)) == {
        "schema", "session_id", "continuation_id", "version", "storages",
        "tensors", "metadata", "generators_consumed", "unknown", "payload",
        "digest", "produced_by",
    }


def test_frozen_metadata_tag_vocabulary():
    """The closed type system. Widening it changes what a bundle may carry."""
    assert cb._METADATA_TAGS == {
        "null", "bool", "int", "float", "str", "bytes",
        "list", "record", "tensor_ref",
    }


def test_frozen_bundle_limits():
    assert (cb.MAX_STORAGES, cb.MAX_TENSORS) == (4096, 8192)
    assert cb.MAX_PAYLOAD_BYTES == 4 * 1024**3
    assert (cb.MAX_METADATA_DEPTH, cb.MAX_METADATA_NODES) == (32, 1_000_000)
    assert cb.MAX_COLLECTION_ITEMS == 1_048_576
    assert (cb.MAX_STRING_BYTES, cb.MAX_BYTES_VALUE) == (1024**2, 64 * 1024**2)
    assert (rt.MAX_MANIFEST_BYTES, rt.MAX_MANIFEST_DEPTH) == (64 * 1024**2, 64)


# ------------------------------------------------ transition identity


def test_frozen_transition_identity_inputs():
    """What the digest covers is the contract. Dropping a field here would let
    two different deployments share an identity."""
    params = set(inspect.signature(tr.transition_identity).parameters)
    assert params == {
        "name", "schema_version", "input_schema", "output_schema",
        "code_sha256", "module", "dependencies", "binds",
    }


def test_frozen_request_identity_inputs():
    """Section 9 blocker 1: every field that can change the outcome."""
    params = set(inspect.signature(tr.canonical_request_digest).parameters)
    assert params == {
        "session_id", "continuation_id", "transition_id", "transition_digest",
        "schema_version", "continuation_states", "expected_versions", "inputs",
        "generators_consumed",
    }


def test_registration_cannot_accept_caller_supplied_content():
    """The retracted scheme took `source=`. It must never come back."""
    params = set(inspect.signature(tr.TransitionRegistry.register).parameters)
    assert "source" not in params
    assert params == {
        "self", "name", "implementation", "input_schema", "output_schema",
        "schema_version", "dependencies", "binds", "generators_consumed",
        "expected_digest",
    }


def test_frozen_schema_type_language():
    assert tr._SCALAR_KINDS == {"tensor", "int", "float", "bool", "str", "bytes"}


# ------------------------------------------- registered-transition request


REQUIRED_REQUEST_KEYS = {
    "session_id", "continuation_id", "transition_id", "transition_digest",
    "schema_version", "continuation_states", "expected_versions", "inputs",
}


def test_frozen_request_keys_are_each_required(tmp_path):
    """Every key is load-bearing: dropping any one must be refused, not defaulted."""
    from djinn.server.persistent_state_store import PersistentStateStore

    store = PersistentStateStore(device=torch.device("cpu"))
    registry = tr.TransitionRegistry()
    spec = registry.register(
        name="noop", implementation=_noop,
        input_schema={"delta": "float"}, output_schema={"applied": "float"},
    )
    bundle = cb.build_continuation(
        session_id="s", continuation_id="c",
        tensors={"x": torch.zeros(4)}, metadata={"step": 0},
    )
    ids, versions = rt.seed_continuation(store, session_id="s", bundle=bundle)
    base = {
        "session_id": "s", "continuation_id": "c", "transition_id": "t",
        "transition_digest": spec.digest, "schema_version": spec.schema_version,
        "continuation_states": ids, "expected_versions": versions,
        "inputs": {"delta": 1.0},
    }
    assert set(base) == REQUIRED_REQUEST_KEYS
    for key in sorted(REQUIRED_REQUEST_KEYS):
        request = {k: v for k, v in base.items() if k != key}
        with pytest.raises(Exception):
            rt.execute_registered_transition(
                store=store, registry=registry, request=request)


def _noop(*, tensors, metadata, inputs):
    return {"tensors": tensors, "metadata": metadata,
            "outputs": {"applied": float(inputs["delta"])}}


def test_frozen_continuation_state_keys():
    """Storage binding: observable, so pinned — but see the DRAFT note in the
    frozen-API record; this is the server binding, not the portable ABI."""
    assert rt.CONTINUATION_STATE_KEYS == ("__manifest__", "__payload__")


# --------------------------------------------------- reference model rules


def test_frozen_model_rule_names():
    """Rule names appear in violation reports and in the takeover ledger."""
    expected = {
        "version-monotonicity", "no-publish-after-release", "existence",
        "operation-identity", "balanced-borrows", "no-borrow-after-release",
        "conflict-is-effect-free", "replay-requires-publication",
        "replay-identity", "drain-before-release", "no-tiering-after-release",
        "epoch-monotonicity", "epoch-rejection-is-justified",
        "stale-epoch-never-publishes", "no-publish-after-close",
        "no-publish-after-lease-expiry", "export-freezes-state",
        "commit-is-idempotent", "cuda-completion-precedes-publication",
    }
    source = inspect.getsource(hi.ReferenceModel.check)
    missing = {rule for rule in expected if f'"{rule}"' not in source}
    assert not missing, f"model lost frozen rules: {sorted(missing)}"


def test_model_declares_coverage_and_limits():
    assert hi.ReferenceModel.COVERAGE and hi.ReferenceModel.LIMITS
    assert "does not prove a barrier was *required*" in hi.ReferenceModel.LIMITS
