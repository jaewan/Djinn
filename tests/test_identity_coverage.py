"""Identity coverage: planted semantic-collision tests for every identifier.

Four defects in this project were one design defect. Identifiers were reviewed
for *uniqueness* and *stability* but never for **semantic completeness** —
whether the preimage of the identity covered every fact whose difference must
change it. Each time, the identifier was unique and stable and still addressed
two different things:

* a model fingerprint that did not cover weight content -> served wrong weights;
* a transition digest computed from caller-asserted source -> ran wrong code;
* a receipt key covering the transition but not the request -> returned a wrong
  outcome for a request that never executed;
* an arm-independence check covering only top-level roots -> compared objects
  with themselves.

A structural reducer cannot catch any of these: every one produced a
well-formed, internally consistent, fully provenanced artifact. Only a *planted
collision* catches them — deliberately constructing two things that must differ
and asserting the identity actually separates them.

This file is the executable half of `DJINN_IDENTITY_COVERAGE_V1.md`. Every row
of that record has at least one test here, and every known gap is an
`xfail(strict=True)` so that closing it fails the suite and forces the record to
be updated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

import djinn.core.continuation_bundle as cb
import djinn.core.transition_registry as tr


# ============================================================ 1. MODEL IDENTITY
# Must bind: exact weights, config, and code/adapters affecting execution.
# Collision oracle: same name/revision, different weights.
#
# Covered in depth by tests/test_asplos_m0_text_segment_aliasing.py, notably
# `test_same_fingerprint_different_content_is_refused_not_aliased`. Repeated
# here at the identity level so the record has one executable entry per row.


def test_model_identity_binds_weight_content():
    """Two state_dicts differing in one value must not share a content key."""
    from djinn.server.model_cache_v23 import digest_state_dict

    a = {"lin.weight": torch.ones(2, 2), "lin.bias": torch.zeros(2)}
    b = {"lin.weight": torch.ones(2, 2), "lin.bias": torch.zeros(2)}
    b["lin.weight"] = b["lin.weight"].clone()
    b["lin.weight"][0, 0] = 2.0
    assert digest_state_dict(a) != digest_state_dict(b)


def test_model_identity_is_content_not_name():
    """Identical content under different labels must share; that is the point
    of content addressing, and a fix that broke it would be a regression."""
    from djinn.server.model_cache_v23 import digest_state_dict

    a = {"w": torch.arange(4, dtype=torch.float32)}
    b = {"w": torch.arange(4, dtype=torch.float32)}
    assert digest_state_dict(a) == digest_state_dict(b)


# ======================================================= 2. TRANSITION IDENTITY
# Must bind: exact deployed behaviour and measured dependencies.
# Collision oracle: same declaration, changed global or function.

IN, OUT = {"x": "int"}, {"y": "int"}
_MUTABLE_GLOBAL = 2


def impl_reads_global(**kwargs):
    return _MUTABLE_GLOBAL


def impl_alpha(**kwargs):
    return 1


def impl_beta(**kwargs):
    return 2


def _register(registry, implementation, **kw):
    return registry.register(name="t", implementation=implementation,
                             input_schema=IN, output_schema=OUT, **kw)


def test_transition_identity_separates_different_functions():
    registry = tr.TransitionRegistry()
    assert _register(registry, impl_alpha).digest != _register(registry, impl_beta).digest


def test_transition_identity_binds_the_declared_schema():
    registry = tr.TransitionRegistry()
    first = _register(registry, impl_alpha)
    second = registry.register(name="t", implementation=impl_alpha,
                               input_schema={"x": "int", "z": "str"}, output_schema=OUT)
    assert first.digest != second.digest


def test_transition_identity_binds_declared_dependencies():
    registry = tr.TransitionRegistry()
    plain = _register(registry, impl_alpha)
    with_dep = _register(registry, impl_alpha, dependencies=["torch"])
    assert plain.digest != with_dep.digest


def test_transition_identity_binds_declared_external_content():
    """The documented mitigation for the gap below: declare it in `binds`."""
    registry = tr.TransitionRegistry()
    a = _register(registry, impl_reads_global, binds={"global": "2"})
    b = _register(registry, impl_reads_global, binds={"global": "3"})
    assert a.digest != b.digest


def test_transition_identity_refuses_caller_asserted_content():
    """The retracted `source=` channel must stay gone."""
    registry = tr.TransitionRegistry()
    with pytest.raises(TypeError):
        registry.register(name="t", implementation=impl_alpha, input_schema=IN,
                          output_schema=OUT, source=b"ANYTHING")


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN GAP, recorded in DJINN_IDENTITY_COVERAGE_V1.md row 2: an "
           "UNDECLARED mutable module global is outside the transition identity "
           "preimage. The digest covers the code object and the module file's "
           "bytes, neither of which changes when a global is rebound at "
           "runtime. Closing this gap must fail this test and update the record.",
)
def test_transition_identity_binds_undeclared_mutable_globals():
    global _MUTABLE_GLOBAL
    registry = tr.TransitionRegistry()
    _MUTABLE_GLOBAL = 2
    first = _register(registry, impl_reads_global)
    assert first.implementation() == 2
    _MUTABLE_GLOBAL = 3
    second = _register(registry, impl_reads_global)
    assert second.implementation() == 3
    _MUTABLE_GLOBAL = 2
    assert first.digest != second.digest, "behaviour changed, identity did not"


# ========================================================= 3. REQUEST IDENTITY
# Must bind: transition, inputs, states, expected versions, schema, generation.
# Collision oracle: same operation ID, different input.


def _digest_args(**overrides):
    args = dict(
        session_id="s", continuation_id="c", transition_id="op-1",
        transition_digest="d" * 64, schema_version=2,
        continuation_states={"__manifest__": "m", "__payload__": "p"},
        expected_versions={"m": 0, "p": 0},
        inputs={"delta": 1.0, "chunk": torch.zeros(4)},
        generators_consumed=(),
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "field, mutated",
    [
        ("session_id", "OTHER"),
        ("continuation_id", "OTHER"),
        ("transition_id", "op-2"),
        ("transition_digest", "e" * 64),
        ("schema_version", 3),
        ("continuation_states", {"__manifest__": "m2", "__payload__": "p"}),
        ("expected_versions", {"m": 1, "p": 0}),
        ("generators_consumed", ("torch_cpu",)),
    ],
)
def test_request_identity_binds_every_declared_field(field, mutated):
    """Each element of the preimage, mutated independently."""
    base = tr.canonical_request_digest(**_digest_args())
    assert tr.canonical_request_digest(**_digest_args(**{field: mutated})) != base


def test_request_identity_binds_scalar_input_values():
    base = tr.canonical_request_digest(**_digest_args())
    other = _digest_args()["inputs"] | {"delta": 2.0}
    assert tr.canonical_request_digest(**_digest_args(inputs=other)) != base


def test_request_identity_binds_tensor_input_bytes():
    """The blocker-1 oracle: same shape and dtype, one differing element."""
    changed = torch.zeros(4)
    changed[2] = 1.0
    base = tr.canonical_request_digest(**_digest_args())
    other = _digest_args()["inputs"] | {"chunk": changed}
    assert tr.canonical_request_digest(**_digest_args(inputs=other)) != base


def test_request_identity_binds_tensor_dtype_and_shape():
    base = tr.canonical_request_digest(**_digest_args())
    for variant in (torch.zeros(4, dtype=torch.float64), torch.zeros(5)):
        other = _digest_args()["inputs"] | {"chunk": variant}
        assert tr.canonical_request_digest(**_digest_args(inputs=other)) != base


def test_request_identity_is_stable_for_an_identical_request():
    """Retries must replay; an over-sensitive digest breaks acknowledgement loss."""
    assert tr.canonical_request_digest(**_digest_args()) == \
        tr.canonical_request_digest(**_digest_args())


# ==================================================== 4. CONTINUATION IDENTITY
# Must bind: manifest, payload, session, version, storage topology, metadata.
# Collision oracle: mutate each component independently.


def _bundle(**overrides):
    base = torch.arange(8, dtype=torch.float32)
    args = dict(session_id="s", continuation_id="c",
                tensors={"l": base[:4], "r": base[4:]},
                metadata={"step": 0}, version=0)
    args.update(overrides)
    return cb.build_continuation(**args)


@pytest.mark.parametrize(
    "field, mutated",
    [("session_id", "OTHER"), ("continuation_id", "OTHER"), ("version", 7)],
)
def test_continuation_identity_binds_its_declared_fields(field, mutated):
    assert _bundle(**{field: mutated}).digest != _bundle().digest


def test_continuation_identity_binds_payload_values():
    other = torch.arange(8, dtype=torch.float32)
    other[3] = 99.0
    assert _bundle(tensors={"l": other[:4], "r": other[4:]}).digest != _bundle().digest


def test_continuation_identity_binds_metadata():
    assert _bundle(metadata={"step": 1}).digest != _bundle().digest


def test_continuation_identity_binds_storage_topology():
    """The subtle one. Identical VALUES, identical names, identical dtypes and
    shapes -- differing only in whether the two tensors share a storage. If the
    digest missed topology, a restore could silently un-alias a continuation and
    the identity would not notice."""
    shared = _bundle()  # l and r are views of one storage
    base = torch.arange(8, dtype=torch.float32)
    independent = cb.build_continuation(
        session_id="s", continuation_id="c",
        tensors={"l": base[:4].clone(), "r": base[4:].clone()},
        metadata={"step": 0}, version=0,
    )
    restored_shared, _ = cb.restore_continuation(shared)
    restored_independent, _ = cb.restore_continuation(independent)
    assert torch.equal(restored_shared["l"], restored_independent["l"])
    assert torch.equal(restored_shared["r"], restored_independent["r"])
    assert len(shared.storages) == 1 and len(independent.storages) == 2
    assert shared.digest != independent.digest, "topology differed, identity did not"


def test_continuation_identity_binds_tensor_layout():
    """Same values, different stride: a view vs a contiguous copy."""
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    strided = cb.build_continuation(session_id="s", continuation_id="c",
                                    tensors={"t": base.t()})
    contiguous = cb.build_continuation(session_id="s", continuation_id="c",
                                       tensors={"t": base.t().contiguous()})
    # Same logical tensor, same values, same dtype and shape after restore --
    # the only difference is stride, which the view table records.
    a, _ = cb.restore_continuation(strided)
    b, _ = cb.restore_continuation(contiguous)
    assert torch.equal(a["t"], b["t"])
    assert a["t"].stride() != b["t"].stride()
    assert strided.digest != contiguous.digest


def test_continuation_identity_is_stable_for_identical_content():
    assert _bundle().digest == _bundle().digest


# =================================================== 5. EXPERIMENT ARM IDENTITY
# Must bind: the entire independent mutable object graph.
# Collision oracle: nested shared-state mutation.


def _arms(native_roots, restore_roots):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from djinn_six_natural_workloads_v2 import ArmRecord, rng_snapshot, run_oracle

    snap = rng_snapshot()
    return run_oracle(
        ArmRecord(roots=native_roots, outputs=[1.0], rng=snap, metadata={}),
        ArmRecord(roots=restore_roots, outputs=[1.0], rng=snap, metadata={}),
    )


def test_arm_identity_catches_sharing_at_depth_three():
    """Top-level roots differ, and so do their children; the *grandchild* is
    shared. A one-level check sees nothing wrong."""
    leaf = torch.nn.Linear(4, 4)

    def wrap(inner):
        outer = torch.nn.Module()
        mid = torch.nn.Module()
        mid.leaf = inner
        outer.mid = mid
        return outer

    oracle = _arms({"m": wrap(leaf)}, {"m": wrap(leaf)})
    assert oracle["passed"] is False
    assert "share" in oracle["arm_independence"]


def test_arm_identity_catches_a_shared_container():
    """Not only modules: a shared dict is shared mutable state."""
    shared_buffer = {"cache": torch.zeros(4)}
    oracle = _arms({"a": torch.zeros(2), "s": shared_buffer},
                   {"a": torch.zeros(2), "s": shared_buffer})
    assert oracle["passed"] is False


def test_arm_identity_catches_a_shared_tensor_inside_a_list():
    shared = torch.zeros(4)
    oracle = _arms({"a": [torch.zeros(2), shared]},
                   {"a": [torch.zeros(2), shared]})
    assert oracle["passed"] is False


def test_arm_identity_accepts_genuinely_independent_graphs():
    """The check must not be satisfiable only by refusing everything."""
    def build():
        outer = torch.nn.Module()
        mid = torch.nn.Module()
        mid.leaf = torch.nn.Linear(4, 4)
        outer.mid = mid
        return outer

    torch.manual_seed(0)
    left = build()
    right = build()
    right.load_state_dict(left.state_dict())
    oracle = _arms({"m": left}, {"m": right})
    assert oracle["arm_independence"] == "match"
    assert oracle["passed"] is True


# ========================================================= 6. ARTIFACT IDENTITY
# Must bind: code, environment, inputs, protocol, outputs, reducer.
# Collision oracle: replace or omit one receipt.


def _sealed_artifact(tmp_path: Path) -> Path:
    directory = tmp_path / "artifact"
    directory.mkdir()
    (directory / "adapter.sha256").write_text("a" * 64 + "  adapter.py\n")
    freeze = directory / "environment_freeze.txt"
    freeze.write_text("torch==2.8.0\n")
    (directory / "environment_freeze.sha256").write_text(
        f"{hashlib.sha256(freeze.read_bytes()).hexdigest()}  environment_freeze.txt\n")
    (directory / "receipt.json").write_text(json.dumps({"workload": "x", "ok": True}))
    lines = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            rel = path.relative_to(directory)
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}")
    (directory / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return directory


def _manifest_violations(directory: Path) -> list[str]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_six_natural_gate_v2 import _verify_manifest

    found: list[str] = []
    _verify_manifest(directory, lambda cls, detail: found.append(f"{cls}: {detail}"))
    return found


def test_artifact_identity_accepts_an_intact_seal(tmp_path):
    assert _manifest_violations(_sealed_artifact(tmp_path)) == []


def test_artifact_identity_catches_an_omitted_receipt(tmp_path):
    directory = _sealed_artifact(tmp_path)
    (directory / "receipt.json").unlink()
    assert any("absent file" in v for v in _manifest_violations(directory))


def test_artifact_identity_catches_a_replaced_receipt(tmp_path):
    directory = _sealed_artifact(tmp_path)
    (directory / "receipt.json").write_text(json.dumps({"workload": "x", "ok": False}))
    assert any("digest mismatch" in v for v in _manifest_violations(directory))


def test_artifact_identity_catches_an_added_file(tmp_path):
    directory = _sealed_artifact(tmp_path)
    (directory / "smuggled.json").write_text("{}")
    assert any("not covered by the manifest" in v for v in _manifest_violations(directory))


def test_artifact_identity_catches_two_receipts_swapped(tmp_path):
    """Both files still present, both still hashed -- only their contents traded."""
    directory = _sealed_artifact(tmp_path)
    second = directory / "receipt_b.json"
    second.write_text(json.dumps({"workload": "y", "ok": True}))
    lines = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            rel = path.relative_to(directory)
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}")
    (directory / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    assert _manifest_violations(directory) == []

    a, b = (directory / "receipt.json"), second
    a_text, b_text = a.read_text(), b.read_text()
    a.write_text(b_text)
    b.write_text(a_text)
    violations = _manifest_violations(directory)
    assert len([v for v in violations if "digest mismatch" in v]) == 2


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN GAP, recorded in DJINN_IDENTITY_COVERAGE_V1.md row 6: the "
           "manifest binds file bytes but nothing binds the artifact to the "
           "protocol commit and reducer commit that produced it. Those are "
           "recorded in git_revisions.txt as prose and are never verified, so "
           "an artifact reduced by a different reducer version cannot be "
           "detected from the seal alone.",
)
def test_artifact_identity_binds_the_reducer_that_produced_it(tmp_path):
    directory = _sealed_artifact(tmp_path)
    (directory / "git_revisions.txt").write_text("reducer_commit=deadbeef\n")
    lines = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256":
            rel = path.relative_to(directory)
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}")
    (directory / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    # The seal is internally consistent, yet the artifact claims a reducer that
    # never produced it. Nothing detects this today.
    assert _manifest_violations(directory) != []
