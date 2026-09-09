from dataclasses import replace

import pytest
import torch

from djinn.core.continuation_bundle import (
    InvalidContinuationBundle,
    build_continuation,
    restore_continuation,
    validate_continuation,
    _canonical_header,
    _digest,
)


def _rehash(bundle, tensors):
    header = _canonical_header(
        session_id=bundle.session_id, continuation_id=bundle.continuation_id,
        version=bundle.version, storages=bundle.storages, tensors=tensors,
        metadata=bundle.metadata, generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown, produced_by=bundle.produced_by,
    )
    return replace(bundle, tensors=tuple(tensors), digest=_digest(header))


def _as_legacy_v3(bundle):
    entries = []
    for entry in bundle.tensors:
        legacy = dict(entry)
        legacy.pop("requires_grad")
        entries.append(legacy)
    header = _canonical_header(
        session_id=bundle.session_id, continuation_id=bundle.continuation_id,
        version=bundle.version, storages=bundle.storages, tensors=entries,
        metadata=bundle.metadata, generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown, produced_by=bundle.produced_by,
        schema="djinn.continuation/v3",
    )
    return replace(
        bundle, schema="djinn.continuation/v3", tensors=tuple(entries),
        digest=_digest(header),
    )


def test_requires_grad_round_trip_preserves_alias_layout_and_flags():
    base = torch.arange(20.0).reshape(4, 5).requires_grad_()
    view = base.t()[:, 1:]
    bundle = build_continuation(
        session_id="grad", continuation_id="round-trip",
        tensors={"base": base, "view": view, "plain": torch.ones(2)},
    )
    restored, _ = restore_continuation(bundle, device="cpu")
    assert restored["base"].requires_grad is True
    assert restored["view"].requires_grad is True
    assert restored["plain"].requires_grad is False
    assert restored["base"].untyped_storage()._cdata == restored["view"].untyped_storage()._cdata
    assert restored["view"].stride() == view.stride()
    assert restored["view"].storage_offset() == view.storage_offset()


def test_requires_grad_manifest_requires_a_boolean():
    bundle = build_continuation(
        session_id="grad", continuation_id="bad",
        tensors={"x": torch.ones(2)},
    )
    entries = [dict(entry) for entry in bundle.tensors]
    entries[0]["requires_grad"] = "yes"
    with pytest.raises(InvalidContinuationBundle, match="requires_grad"):
        validate_continuation(_rehash(bundle, entries))


def test_integer_tensor_cannot_declare_requires_grad():
    bundle = build_continuation(
        session_id="grad", continuation_id="integer",
        tensors={"x": torch.ones(2, dtype=torch.int64)},
    )
    entries = [dict(entry) for entry in bundle.tensors]
    entries[0]["requires_grad"] = True
    with pytest.raises(InvalidContinuationBundle, match="unsupported dtype"):
        validate_continuation(_rehash(bundle, entries))


def test_legacy_v3_bundle_remains_readable_and_defaults_grad_false():
    bundle = build_continuation(
        session_id="grad", continuation_id="legacy",
        tensors={"x": torch.ones(2, requires_grad=True)},
    )
    restored, _ = restore_continuation(_as_legacy_v3(bundle), device="cpu")
    assert restored["x"].requires_grad is False


def test_v4_refuses_missing_requires_grad_instead_of_silently_downgrading():
    bundle = build_continuation(
        session_id="grad", continuation_id="missing",
        tensors={"x": torch.ones(2)},
    )
    entries = [dict(entry) for entry in bundle.tensors]
    entries[0].pop("requires_grad")
    with pytest.raises(InvalidContinuationBundle, match="omits v4 requires_grad"):
        validate_continuation(_rehash(bundle, entries))
