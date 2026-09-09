"""Audit observations for frozen commit 940acbc, not desired post-fix behavior."""

import pytest

from state_census.audit.frozen_probes import (
    probe_dormant_lifecycle_allocation,
    probe_mutated_model_cached_fingerprint,
    probe_public_model_value_fingerprint,
    probe_text_model_id_collision,
)


def test_text_path_no_longer_aliases_unequal_registered_state() -> None:
    """The one audit observation in this file that has been remediated.

    At frozen commit 940acbc this probe recorded the aliasing as fact, not risk:
    registering two unequal models under one Text ``model_id`` shared their
    parameter and buffer storage and overwrote the second model's values with the
    first's. It asserted ``parameter_storage_shared``, ``buffer_storage_shared``,
    ``second_parameter_overwritten``, ``second_buffer_overwritten`` and ``unsafe``.

    ``ModelCacheV23`` now content-addresses weight storage, so unequal models
    cannot land on one entry regardless of the public name they were registered
    under. The observation stands for the audited commit; the behaviour it observed
    is fixed, which is what this file's header anticipates -- these results are
    "not desired behavior to preserve after a fix". See the ``model_cache_v23.py``
    entry in ``AUTHORIZED_DEVIATIONS`` for the repair and its authorization, and
    ``tests/test_asplos_m0_text_segment_aliasing_gpu.py`` for the behavioural
    contract on a real device.
    """
    result = probe_text_model_id_collision()

    # The defect, gone: neither model may be given the other's values. This is the
    # probe's own unsafe predicate, and it is the assertion that matters.
    assert not result.second_parameter_overwritten
    assert not result.second_buffer_overwritten
    assert not result.unsafe

    # ``parameter_storage_shared``/``buffer_storage_shared`` stay True, and that is
    # correct rather than residual aliasing. The Text Segment is one slab, so every
    # entry is a slice of a single torch storage object and
    # ``untyped_storage()._cdata`` compares equal for any two entries in it. That
    # made the field a sound aliasing signal at the audited commit -- where the two
    # models genuinely occupied the same bytes -- but it is not one in general,
    # because it cannot see the offset. Disjointness is established by the value
    # assertions above and, on a real device, by comparing ``data_ptr()`` in
    # tests/test_asplos_m0_text_segment_aliasing_gpu.py.
    assert result.parameter_storage_shared
    assert result.buffer_storage_shared


def test_frozen_public_model_fingerprint_is_value_blind_by_default() -> None:
    result = probe_public_model_value_fingerprint()
    assert result.collision


def test_frozen_fingerprint_cache_does_not_notice_parameter_mutation() -> None:
    result = probe_mutated_model_cached_fingerprint()
    assert result.collision


@pytest.mark.parametrize("operation", ("kv_cache_update", "aten::cat", "custom_state_update"))
def test_dormant_lifecycle_helper_routes_state_candidates_to_stack(operation) -> None:
    result = probe_dormant_lifecycle_allocation(operation)
    assert result.unsafe_drop_candidate


def test_dormant_allocator_ignores_even_a_reported_persistent_lifecycle() -> None:
    result = probe_dormant_lifecycle_allocation("kv_cache_update")
    assert result.reported_lifecycle == "persistent"
    assert result.allocation_action == "stack"
