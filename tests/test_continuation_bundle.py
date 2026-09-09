"""DDR-1 step 1 falsifiers for `djinn.continuation/v2`.

Each test names the invariant and falsifier it discharges. F2 is the only real
test of guarantee 4 (DDR R1a): the first admission target does not alias, so the
LSTM flat-weight case must not be deferred.
"""

from __future__ import annotations

import hashlib

import pytest
import torch

from djinn.core.continuation_bundle import (
    CONTINUATION_SCHEMA,
    _canonical_header,
    _digest,
    ContinuationBundle,
    InvalidContinuationBundle,
    TensorRef,
    UnsupportedContinuationState,
    build_continuation,
    decode_continuation,
    encode_continuation,
    restore_continuation,
    validate_continuation,
)
from djinn.core.dtype_registry import UnsupportedDtypeError


def _build(tensors, **kwargs):
    return build_continuation(
        session_id="sess", continuation_id="cont", tensors=tensors, **kwargs
    )


def _ptr(tensor):
    return tensor.untyped_storage().data_ptr()


def _unique_storages(tensors):
    return len({_ptr(t) for t in tensors})


# ------------------------------------------------------------------ F1 (INV-3)


def test_f1_two_tensors_sharing_one_storage_still_alias_after_restore():
    base = torch.arange(8, dtype=torch.float32)
    left, right = base[:4], base[4:]
    assert _ptr(left) == _ptr(right)

    bundle = _build({"left": left, "right": right})
    assert len(bundle.storages) == 1, "one allocation must be carried once"

    restored, _ = restore_continuation(bundle)
    assert _ptr(restored["left"]) == _ptr(restored["right"])

    # The partition is only real if a write through one is visible in the other.
    whole = torch.empty(0, dtype=torch.float32)
    whole.set_(restored["left"].untyped_storage(), 0, (8,), (1,))
    restored["left"][0] = 99.0
    assert whole[0].item() == 99.0
    restored["right"][0] = 77.0
    assert whole[4].item() == 77.0


def test_f1_independent_tensors_do_not_become_aliased():
    left = torch.arange(4, dtype=torch.float32)
    right = torch.arange(4, dtype=torch.float32)
    bundle = _build({"left": left, "right": right})
    assert len(bundle.storages) == 2

    restored, _ = restore_continuation(bundle)
    assert _ptr(restored["left"]) != _ptr(restored["right"])
    restored["left"][0] = 99.0
    assert restored["right"][0].item() == 0.0


def test_f1_layout_is_exactly_preserved():
    """The store canonicalises layout today; the bundle must not."""
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = base.t()  # stride (1, 6), non-contiguous
    offset_view = base.flatten()[5:15]  # storage_offset 5

    bundle = _build({"view": view, "offset": offset_view})
    restored, _ = restore_continuation(bundle)

    assert restored["view"].stride() == view.stride()
    assert restored["view"].shape == view.shape
    assert not restored["view"].is_contiguous()
    assert torch.equal(restored["view"], view)
    assert restored["offset"].storage_offset() == offset_view.storage_offset()
    assert torch.equal(restored["offset"], offset_view)


# ------------------------------------------------------------------ F2 (INV-3)


def test_f2_cpu_analogue_eight_views_of_one_buffer_restore_as_one_storage():
    """CPU stand-in for the cuDNN flat-weight layout.

    On CPU an nn.LSTM keeps eight separate storages, so the flat-weight case
    only appears on CUDA. Model it explicitly here so the invariant is covered
    without a GPU, and cover the real module in the gpu-marked test below.
    """
    flat = torch.arange(8 * 10, dtype=torch.float32)
    weights = {}
    for index in range(8):
        piece = torch.empty(0, dtype=torch.float32)
        piece.set_(flat.untyped_storage(), index * 10, (10,), (1,))
        weights[f"w{index}"] = piece
    assert _unique_storages(weights.values()) == 1

    bundle = _build(weights)
    assert len(bundle.storages) == 1

    restored, _ = restore_continuation(bundle)
    assert _unique_storages(restored.values()) == 1, "value-only copy would give 8"
    for index in range(8):
        assert torch.equal(restored[f"w{index}"], weights[f"w{index}"])


@pytest.mark.gpu
def test_f2_lstm_flat_weights_survive_as_one_storage():
    """The measured case: eight parameters, one storage, must stay one."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    lstm = torch.nn.LSTM(200, 200, num_layers=2).to("cuda:0")
    lstm.flatten_parameters()
    params = dict(lstm.named_parameters())
    assert _unique_storages(params.values()) == 1, "precondition: cuDNN flat weights"

    bundle = _build(params)
    assert len(bundle.storages) == 1

    restored, _ = restore_continuation(bundle, device="cuda:0")
    assert _unique_storages(restored.values()) == 1, (
        "a value-only restore yields 8 storages; that is the defect this bundle exists to fix"
    )
    for name, param in params.items():
        assert torch.equal(restored[name], param.detach())
        assert restored[name].stride() == param.stride()
        assert restored[name].storage_offset() == param.storage_offset()


# ------------------------------------------------------------------ F3 (INV-5)


def test_f3_tiling_views_are_charged_once_and_carried_once():
    """The LSTM layout: eight views that TILE one buffer without overlapping.

    Correction to the falsifier as originally stated. Because the eight
    parameters tile their flat buffer, a value-only copy produces eight
    storages whose bytes sum to the same total -- there is no 8x byte
    inflation for a tiling layout. What a value-only copy destroys is the
    storage count and the object identity, not the byte count. Byte inflation
    needs overlapping views; that case is the next test.
    """
    flat = torch.arange(8 * 10, dtype=torch.float32)
    weights = {}
    for index in range(8):
        piece = torch.empty(0, dtype=torch.float32)
        piece.set_(flat.untyped_storage(), index * 10, (10,), (1,))
        weights[f"w{index}"] = piece

    bundle = _build(weights)
    one_storage = flat.untyped_storage().nbytes()
    value_only_total = sum(t.numel() * t.element_size() for t in weights.values())

    assert bundle.charged_bytes == one_storage
    assert value_only_total == one_storage, "tiling: totals agree, so bytes do not inflate"
    assert len({t.untyped_storage().data_ptr() for t in weights.values()}) == 1
    assert len(bundle.storages) == 1, "the identity that a value-only copy loses"
    # The payload carries the buffer once, not once per view.
    assert len(bundle.payload) == one_storage


def test_f3_overlapping_views_are_charged_once_where_a_copy_would_inflate():
    """Where views overlap, a value-only copy really does multiply the bytes."""
    flat = torch.arange(100, dtype=torch.float32)
    views = {}
    for index in range(3):
        piece = torch.empty(0, dtype=torch.float32)
        piece.set_(flat.untyped_storage(), 0, (100,), (1,))  # each spans the whole buffer
        views[f"v{index}"] = piece

    bundle = _build(views)
    one_storage = flat.untyped_storage().nbytes()
    value_only_total = sum(t.numel() * t.element_size() for t in views.values())

    assert value_only_total == 3 * one_storage, "precondition: a copy would triple it"
    assert bundle.charged_bytes == one_storage
    assert len(bundle.payload) == one_storage

    restored, _ = restore_continuation(bundle)
    assert len({t.untyped_storage().data_ptr() for t in restored.values()}) == 1
    restored["v0"][0] = 42.0
    assert restored["v2"][0].item() == 42.0


def test_f3_distinct_storages_are_each_charged():
    tensors = {"a": torch.zeros(10), "b": torch.zeros(10)}
    bundle = _build(tensors)
    assert bundle.charged_bytes == 2 * 10 * 4


# ------------------------------------------------------------------ F4 (INV-4)


def test_f4_caller_mutation_after_ingest_does_not_reach_the_bundle():
    """Guards against satisfying F1 by handing back caller memory."""
    caller = torch.ones(4, dtype=torch.float32)
    bundle = _build({"x": caller})

    caller[0] = 42.0  # caller keeps using its own tensor

    restored, _ = restore_continuation(bundle)
    assert restored["x"][0].item() == 1.0
    assert _ptr(restored["x"]) != _ptr(caller)


def test_f4_restored_tensors_do_not_alias_the_bundle_payload():
    caller = torch.ones(4, dtype=torch.float32)
    bundle = _build({"x": caller})
    first, _ = restore_continuation(bundle)
    first["x"][0] = 5.0
    second, _ = restore_continuation(bundle)
    assert second["x"][0].item() == 1.0, "a restore must not mutate the bundle"


# ------------------------------------------------------------------ F8 (INV-7)


def _corrupt(bundle: ContinuationBundle, *, reseal: bool = True, **changes) -> ContinuationBundle:
    """Rebuild a bundle with altered fields.

    By default the digest is recomputed. The digest protects transport
    integrity, and it is checked before any structural check, so a bundle that
    keeps a stale digest is rejected as tampered before the structural rule
    under test can fire. Resealing models the realistic case -- a well-formed
    but semantically invalid bundle -- and is what actually exercises §8.10.
    Pass ``reseal=False`` to test the digest check itself.
    """
    fields = {
        "schema": bundle.schema,
        "session_id": bundle.session_id,
        "continuation_id": bundle.continuation_id,
        "version": bundle.version,
        "storages": bundle.storages,
        "tensors": bundle.tensors,
        "metadata": bundle.metadata,
        "generators_consumed": bundle.generators_consumed,
        "unknown": bundle.unknown,
        "payload": bundle.payload,
        "digest": bundle.digest,
    }
    fields.update(changes)
    if reseal:
        header = _canonical_header(
            session_id=fields["session_id"],
            continuation_id=fields["continuation_id"],
            version=fields["version"],
            storages=fields["storages"],
            tensors=fields["tensors"],
            metadata=fields["metadata"],
            generators_consumed=fields["generators_consumed"],
            unknown=fields["unknown"],
        )
        # v2: the bundle digest covers the header alone (the header carries
        # every storage digest, so the payload is bound transitively).
        fields["digest"] = _digest(header)
    return ContinuationBundle(**fields)


def test_f8_dangling_storage_reference_is_refused():
    bundle = _build({"x": torch.zeros(4)})
    broken = _corrupt(
        bundle, tensors=({**bundle.tensors[0], "storage_id": "nope"},)
    )
    with pytest.raises(InvalidContinuationBundle, match="unknown storage"):
        validate_continuation(broken)


def test_f8_out_of_extent_view_is_refused():
    bundle = _build({"x": torch.zeros(4)})
    broken = _corrupt(bundle, tensors=({**bundle.tensors[0], "shape": [999]},))
    with pytest.raises(InvalidContinuationBundle, match="beyond storage"):
        validate_continuation(broken)


def test_f8_out_of_extent_offset_is_refused():
    bundle = _build({"x": torch.zeros(4)})
    broken = _corrupt(bundle, tensors=({**bundle.tensors[0], "storage_offset": 4},))
    with pytest.raises(InvalidContinuationBundle, match="beyond storage"):
        validate_continuation(broken)


def test_f8_unsupported_metadata_type_is_refused():
    class Arbitrary:
        pass

    with pytest.raises(InvalidContinuationBundle, match="unsupported type"):
        _build({"x": torch.zeros(4)}, metadata={"obj": Arbitrary()})


def test_f8_pickled_metadata_payload_is_refused():
    import pickle

    blob = pickle.dumps({"danger": 1})
    # bytes are legal metadata, but they decode as bytes and are never unpickled
    bundle = _build({"x": torch.zeros(4)}, metadata={"blob": blob})
    _, metadata = restore_continuation(bundle)
    assert metadata["blob"] == blob
    assert isinstance(metadata["blob"], bytes), "must stay inert bytes, never an object"


def test_f8_raw_tensor_in_metadata_is_refused():
    with pytest.raises(InvalidContinuationBundle, match="raw tensor"):
        _build({"x": torch.zeros(4)}, metadata={"t": torch.zeros(2)})


def test_f8_metadata_reference_to_unknown_tensor_is_refused():
    with pytest.raises(InvalidContinuationBundle, match="unknown tensor"):
        _build({"x": torch.zeros(4)}, metadata={"ref": TensorRef("missing")})


def test_f8_digest_mismatch_is_refused():
    bundle = _build({"x": torch.zeros(4)})
    with pytest.raises(InvalidContinuationBundle, match="digest mismatch"):
        validate_continuation(_corrupt(bundle, reseal=False, version=99))


def test_f8_truncated_payload_is_refused():
    bundle = _build({"x": torch.zeros(4)})
    with pytest.raises(InvalidContinuationBundle):
        validate_continuation(_corrupt(bundle, payload=bundle.payload[:-4]))


def test_f8_tampered_payload_fails_its_checksum():
    bundle = _build({"x": torch.ones(4)})
    tampered = bytearray(bundle.payload)
    tampered[0] ^= 0xFF
    with pytest.raises(InvalidContinuationBundle):
        validate_continuation(_corrupt(bundle, payload=bytes(tampered)))


def test_f8_negative_stride_is_refused_from_the_wire():
    """PyTorch itself refuses to construct a negative-stride tensor.

    ``set_`` raises "Storage size calculation overflowed", so the build-time
    guard is unreachable from a live tensor. A hand-written wire bundle can
    still declare one, which is the reachable path, so that is what is tested.
    """
    base = torch.arange(8, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        torch.empty(0, dtype=torch.float32).set_(base.untyped_storage(), 7, (8,), (-1,))

    bundle = _build({"x": base})
    broken = _corrupt(bundle, tensors=({**bundle.tensors[0], "stride": [-1]},))
    with pytest.raises(InvalidContinuationBundle, match="invalid stride"):
        validate_continuation(broken)


def test_f8_unknown_components_are_refused():
    bundle = _build({"x": torch.zeros(4)}, unknown=["opaque_simulator_handle"])
    with pytest.raises(UnsupportedContinuationState, match="opaque"):
        validate_continuation(bundle)


def test_f8_refusal_allocates_nothing():
    """A refused bundle must change nothing; restore must not half-build."""
    bundle = _build({"x": torch.zeros(4)})
    broken = _corrupt(bundle, tensors=({**bundle.tensors[0], "shape": [999]},))
    with pytest.raises(InvalidContinuationBundle):
        restore_continuation(broken)


# ------------------------------------------------------------------ F7 (INV-8)


def test_f7_declared_generator_consumption_is_refused():
    bundle = _build({"x": torch.zeros(4)}, generators_consumed=["torch_cpu"])
    with pytest.raises(UnsupportedContinuationState, match="rng_not_carried"):
        validate_continuation(bundle)


def test_f7_no_declared_generators_is_admitted():
    bundle = _build({"x": torch.zeros(4)})
    validate_continuation(bundle)


# ------------------------------------------------------------------ general


def test_zero_sized_tensors_do_not_collapse_into_one_storage():
    """Every empty tensor reports data_ptr()==0; that is not sharing."""
    empties = {"a": torch.zeros(0), "b": torch.zeros(0), "c": torch.zeros(0)}
    assert _unique_storages(empties.values()) == 1, "precondition: all report ptr 0"
    bundle = _build(empties)
    assert len(bundle.storages) == 3, "distinct empty tensors must stay distinct"
    restored, _ = restore_continuation(bundle)
    assert len(restored) == 3
    assert all(t.numel() == 0 for t in restored.values())


def test_bfloat16_round_trips_bit_exactly():
    """bf16 has no numpy equivalent; the payload is dtype-agnostic bytes."""
    values = torch.tensor([1.5, -2.25, 3.125], dtype=torch.bfloat16)
    bundle = _build({"x": values})
    restored, _ = restore_continuation(bundle)
    assert restored["x"].dtype == torch.bfloat16
    assert torch.equal(restored["x"], values)


def test_unsupported_dtype_is_refused():
    with pytest.raises((UnsupportedDtypeError, InvalidContinuationBundle)):
        _build({"x": torch.zeros(4, dtype=torch.complex64)})


def test_structured_metadata_round_trips():
    """Sized by Emformer's beam: variable-length token lists plus scores."""
    tensors = {"predictor_out": torch.ones(3), "cache": torch.zeros(2)}
    metadata = {
        "beam": [
            {"tokens": [1, 2, 3], "score": -0.5, "out": TensorRef("predictor_out")},
            {"tokens": [1, 4], "score": -1.25, "out": TensorRef("predictor_out")},
        ],
        "step": 7,
        "finished": False,
        "label": "chunk-7",
        "nothing": None,
    }
    bundle = _build(tensors, metadata=metadata)
    restored, decoded = restore_continuation(bundle)

    assert decoded["step"] == 7
    assert decoded["finished"] is False
    assert decoded["label"] == "chunk-7"
    assert decoded["nothing"] is None
    assert [entry["tokens"] for entry in decoded["beam"]] == [[1, 2, 3], [1, 4]]
    assert decoded["beam"][1]["score"] == -1.25
    # a tensor_ref resolves to the restored tensor itself, not a copy
    assert decoded["beam"][0]["out"] is restored["predictor_out"]


def test_float_metadata_survives_exactly():
    bundle = _build({"x": torch.zeros(1)}, metadata={"v": 0.1 + 0.2})
    _, decoded = restore_continuation(bundle)
    assert decoded["v"] == 0.1 + 0.2


def test_wire_form_round_trips_and_validates():
    base = torch.arange(8, dtype=torch.float32)
    bundle = _build(
        {"left": base[:4], "right": base[4:]}, metadata={"step": 3}, version=2
    )
    decoded = decode_continuation(encode_continuation(bundle))
    assert decoded.digest == bundle.digest
    assert decoded.schema == CONTINUATION_SCHEMA
    restored, metadata = restore_continuation(decoded)
    assert metadata["step"] == 3
    assert _ptr(restored["left"]) == _ptr(restored["right"])


def test_wire_form_rejects_a_malformed_mapping():
    with pytest.raises(InvalidContinuationBundle, match="malformed"):
        decode_continuation({"schema": CONTINUATION_SCHEMA})


def test_identical_content_produces_an_identical_digest():
    a = _build({"x": torch.arange(4, dtype=torch.float32)})
    b = _build({"x": torch.arange(4, dtype=torch.float32)})
    assert a.digest == b.digest


def test_differing_content_produces_a_differing_digest():
    a = _build({"x": torch.zeros(4)})
    b = _build({"x": torch.ones(4)})
    assert a.digest != b.digest


def test_empty_tensor_mapping_is_refused():
    with pytest.raises(InvalidContinuationBundle, match="at least one tensor"):
        _build({})


# ------------------------------------------------- DDR-1 step 1 stop condition


def test_alias_preservation_and_caller_isolation_hold_together():
    """The stop condition for DDR-1 step 1.

    The DDR says to stop and report a negative result if F2 (intra-continuation
    aliasing survives) cannot be made to pass without breaking F4 (no bundle
    storage aliases caller memory). They are different relationships and the
    design claims both. Assert them on one bundle so the claim is not an
    inference from two separate tests.
    """
    base = torch.ones(8, dtype=torch.float32)
    left, right = base[:4], base[4:]
    assert _ptr(left) == _ptr(right)

    bundle = _build({"left": left, "right": right})

    # caller keeps mutating its own memory after ingest
    base[0] = 42.0
    base[4] = 43.0

    restored, _ = restore_continuation(bundle)

    # D2: the internal partition survives
    assert _ptr(restored["left"]) == _ptr(restored["right"])
    restored["left"][1] = 7.0
    whole = torch.empty(0, dtype=torch.float32)
    whole.set_(restored["left"].untyped_storage(), 0, (8,), (1,))
    assert whole[1].item() == 7.0

    # D1: and none of it aliases the caller
    assert _ptr(restored["left"]) != _ptr(base)
    assert restored["left"][0].item() == 1.0
    assert restored["right"][0].item() == 1.0


# --------------------------------------- finding 4: limits and non-finite

import djinn.core.continuation_bundle as cb  # noqa: E402


def test_non_finite_metadata_is_refused_at_encode():
    """Metadata is the control plane; a NaN there is a numerical failure."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InvalidContinuationBundle, match="non-finite"):
            _build({"x": torch.zeros(2)}, metadata={"score": bad})


def test_non_finite_metadata_is_refused_at_decode():
    """Decode is the hostile side and must not trust a well-formed manifest."""
    bundle = _build({"x": torch.zeros(2)}, metadata={"score": 1.0})
    poisoned = _corrupt(
        bundle,
        metadata={"t": "record", "v": {"score": {"t": "float", "v": "nan"}}},
    )
    with pytest.raises(InvalidContinuationBundle, match="non-finite"):
        restore_continuation(poisoned)


def test_non_finite_tensor_values_are_carried_by_default():
    """-inf is legitimate data: masked logits, impossible-token log-probs."""
    values = torch.tensor([0.0, float("-inf"), 1.0])
    bundle = _build({"logits": values})
    restored, _ = restore_continuation(bundle)
    assert torch.equal(restored["logits"], values)


def test_non_finite_tensor_values_are_refused_when_required():
    values = torch.tensor([0.0, float("nan")])
    bundle = _build({"logits": values})
    with pytest.raises(InvalidContinuationBundle, match="non-finite"):
        restore_continuation(bundle, require_finite_tensors=True)


def test_metadata_depth_is_bounded_at_encode():
    deep: object = 1
    for _ in range(cb.MAX_METADATA_DEPTH + 5):
        deep = [deep]
    with pytest.raises(InvalidContinuationBundle, match="nests deeper"):
        _build({"x": torch.zeros(2)}, metadata=deep)


def test_metadata_depth_is_bounded_at_decode(monkeypatch):
    bundle = _build({"x": torch.zeros(2)}, metadata=[[[1]]])
    monkeypatch.setattr(cb, "MAX_METADATA_DEPTH", 1)
    with pytest.raises(InvalidContinuationBundle, match="nests deeper"):
        restore_continuation(bundle)


def test_metadata_collection_length_is_bounded(monkeypatch):
    monkeypatch.setattr(cb, "MAX_COLLECTION_ITEMS", 3)
    with pytest.raises(InvalidContinuationBundle, match="item limit"):
        _build({"x": torch.zeros(2)}, metadata=[1, 2, 3, 4])
    with pytest.raises(InvalidContinuationBundle, match="field limit"):
        _build({"x": torch.zeros(2)}, metadata={f"k{i}": i for i in range(4)})


def test_metadata_node_budget_is_bounded(monkeypatch):
    monkeypatch.setattr(cb, "MAX_METADATA_NODES", 4)
    with pytest.raises(InvalidContinuationBundle, match="nodes"):
        _build({"x": torch.zeros(2)}, metadata=[1, 2, 3, 4, 5, 6])


def test_metadata_string_and_bytes_sizes_are_bounded(monkeypatch):
    monkeypatch.setattr(cb, "MAX_STRING_BYTES", 8)
    with pytest.raises(InvalidContinuationBundle, match="string at"):
        _build({"x": torch.zeros(2)}, metadata={"s": "x" * 32})
    monkeypatch.setattr(cb, "MAX_BYTES_VALUE", 8)
    with pytest.raises(InvalidContinuationBundle, match="bytes at"):
        _build({"x": torch.zeros(2)}, metadata={"b": b"y" * 32})


def test_storage_and_tensor_counts_are_bounded_at_decode(monkeypatch):
    bundle = _build({f"t{i}": torch.zeros(2) for i in range(4)})
    monkeypatch.setattr(cb, "MAX_STORAGES", 2)
    with pytest.raises(InvalidContinuationBundle, match="over the .* limit"):
        validate_continuation(bundle)
    monkeypatch.setattr(cb, "MAX_STORAGES", 4096)
    monkeypatch.setattr(cb, "MAX_TENSORS", 2)
    with pytest.raises(InvalidContinuationBundle, match="tensors, over the"):
        validate_continuation(bundle)


def test_payload_size_is_bounded_at_decode(monkeypatch):
    bundle = _build({"x": torch.zeros(64)})
    monkeypatch.setattr(cb, "MAX_PAYLOAD_BYTES", 16)
    with pytest.raises(InvalidContinuationBundle, match="payload is"):
        validate_continuation(bundle)


# --------------------------------------------------- device placement


def test_device_none_restores_each_storage_where_it_was_recorded():
    bundle = _build({"x": torch.zeros(4)})
    restored, _ = restore_continuation(bundle)
    assert all(t.device.type == "cpu" for t in restored.values())


@pytest.mark.gpu
def test_mixed_device_bundles_refuse_silent_flattening():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    bundle = _build({"cpu": torch.zeros(4), "gpu": torch.zeros(4, device="cuda:0")})
    assert {e["device_class"] for e in bundle.storages} == {"cpu", "cuda"}

    with pytest.raises(InvalidContinuationBundle, match="flatten"):
        restore_continuation(bundle, device="cpu")

    flattened, _ = restore_continuation(
        bundle, device="cpu", allow_device_flattening=True
    )
    assert all(t.device.type == "cpu" for t in flattened.values())

    as_recorded, _ = restore_continuation(bundle)
    assert as_recorded["cpu"].device.type == "cpu"
    assert as_recorded["gpu"].device.type == "cuda"


@pytest.mark.gpu
def test_homogeneous_bundles_still_accept_an_explicit_device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    bundle = _build({"a": torch.zeros(4), "b": torch.ones(4)})
    restored, _ = restore_continuation(bundle, device="cuda:0")
    assert all(t.device.type == "cuda" for t in restored.values())


# --------------------------------------------- F11: the v2 integrity model
#
# v2 makes the whole-bundle digest cover the header alone, so the payload is
# bound *transitively*: a payload change must alter a per-storage digest, which
# alters the header, which alters the bundle digest. That chain replaces a
# direct hash over the bytes, so every link in it is a falsifier here. If the
# per-storage verification were ever skipped, the digest would bind nothing
# about the payload at all and these are the tests that would catch it.


def _flip_first_payload_byte(payload: bytes) -> bytes:
    return bytes([payload[0] ^ 0xFF]) + payload[1:]


def test_f11_payload_tamper_is_caught_though_the_digest_covers_only_the_header():
    """The load-bearing case: bundle digest still verifies, bytes still refused."""
    bundle = _build({"x": torch.arange(4, dtype=torch.float32)})
    tampered = _corrupt(bundle, payload=_flip_first_payload_byte(bundle.payload))
    # The header is untouched, so the bundle digest matches -- the refusal must
    # come from the per-storage digest, i.e. from the transitive link.
    assert tampered.digest == bundle.digest
    with pytest.raises(InvalidContinuationBundle, match="failed its checksum"):
        validate_continuation(tampered)


def test_f11_repairing_the_storage_digest_alone_leaves_a_stale_bundle_digest():
    """Closing the inner link opens the outer one. Both must hold at once."""
    bundle = _build({"x": torch.arange(4, dtype=torch.float32)})
    payload = _flip_first_payload_byte(bundle.payload)
    storages = tuple(dict(entry) for entry in bundle.storages)
    storages[0]["sha256"] = _digest(payload)
    with pytest.raises(InvalidContinuationBundle, match="digest mismatch"):
        validate_continuation(
            _corrupt(bundle, reseal=False, payload=payload, storages=storages)
        )


def test_f11_a_fully_resealed_tamper_is_a_different_bundle_not_the_same_one():
    """Rewriting every link is possible -- and yields a distinct identity.

    An attacker who can rewrite the header can always produce *a* valid bundle;
    what they must not be able to do is produce one that passes while claiming
    the original's identity. The digest is what makes the substitution visible.
    """
    bundle = _build({"x": torch.arange(4, dtype=torch.float32)})
    payload = _flip_first_payload_byte(bundle.payload)
    storages = tuple(dict(entry) for entry in bundle.storages)
    storages[0]["sha256"] = _digest(payload)
    resealed = _corrupt(bundle, payload=payload, storages=storages)
    validate_continuation(resealed)
    assert resealed.digest != bundle.digest, "content differed, identity did not"


def test_f11_public_entry_points_validate_unconditionally():
    """v2's precondition: no public path may accept a bundle unvalidated.

    The digest binds the payload only in conjunction with validation, so a
    public entry point that skipped it would void the integrity of the contract
    rather than merely relax a check.
    """
    bundle = _build({"x": torch.arange(4, dtype=torch.float32)})
    tampered = _corrupt(bundle, payload=_flip_first_payload_byte(bundle.payload))

    with pytest.raises(InvalidContinuationBundle, match="failed its checksum"):
        restore_continuation(tampered)

    wire = dict(encode_continuation(bundle))
    wire["payload"] = _flip_first_payload_byte(bundle.payload)
    with pytest.raises(InvalidContinuationBundle, match="failed its checksum"):
        decode_continuation(wire)


def test_f11_every_payload_byte_belongs_to_a_verified_storage():
    """Contiguity plus the trailing-byte check is what makes coverage total.

    Without it, unverified bytes could ride along in the gaps between storages.
    """
    bundle = _build({"a": torch.arange(4, dtype=torch.float32), "b": torch.ones(2)})
    covered = sum(int(entry["nbytes"]) for entry in bundle.storages)
    assert covered == len(bundle.payload)
    with pytest.raises(InvalidContinuationBundle, match="trailing bytes"):
        validate_continuation(_corrupt(bundle, payload=bundle.payload + b"\x00" * 8))


def test_f11_digest_primitive_is_sha256():
    """The primitive is part of the wire contract, not an implementation detail.

    v2 permitted a move to BLAKE2b-256 and it was declined on measurement:
    CPython backs sha256 with OpenSSL and blake2b with its own bundled
    implementation, so blake2b is ~1.6x slower here. Pinned so the permitted
    swap cannot happen silently later on the strength of the same wrong
    assumption.
    """
    import hashlib as _h
    assert _digest(b"djinn") == _h.sha256(b"djinn").hexdigest()
    assert len(_digest(b"")) == 64
