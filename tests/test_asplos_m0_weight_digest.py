"""The content digest that makes worker weight sharing safe.

``ModelCacheV23`` keys the shared Text Segment by ``fingerprint/digest`` over the
``state_dict`` it is about to store, so identical content shares one copy and
different content cannot collide. That property rests entirely on this digest, so
it is tested directly rather than only through the GPU path.

These run on CPU: the digest never needs a device.
"""

import pytest
import torch

from djinn.server.model_cache_v23 import (
    DIGEST_MODE_FULL,
    DIGEST_MODE_SAMPLE,
    digest_state_dict,
)

MODES = [DIGEST_MODE_FULL, DIGEST_MODE_SAMPLE]


@pytest.mark.parametrize("mode", MODES)
def test_identical_content_digests_identically(mode):
    """Sharing depends on this: equal weights must produce one key."""
    a = {"w": torch.ones(8, 8), "b": torch.zeros(8)}
    b = {"w": torch.ones(8, 8), "b": torch.zeros(8)}
    assert digest_state_dict(a, mode) == digest_state_dict(b, mode)


@pytest.mark.parametrize("mode", MODES)
def test_key_order_does_not_change_the_digest(mode):
    """Two loads of one checkpoint must share even if dict order differs."""
    a = {"w": torch.ones(4), "b": torch.full((4,), 2.0)}
    b = {"b": torch.full((4,), 2.0), "w": torch.ones(4)}
    assert digest_state_dict(a, mode) == digest_state_dict(b, mode)


@pytest.mark.parametrize("mode", MODES)
def test_a_rescaled_tensor_changes_the_digest(mode):
    """The demonstrated aliasing case: same shapes and dtypes, scaled values.

    Sampling catches this because a rescaled tensor differs almost everywhere.
    """
    base = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
    a = {"w": base}
    b = {"w": base * 1.25}
    assert digest_state_dict(a, mode) != digest_state_dict(b, mode)


@pytest.mark.parametrize("mode", MODES)
def test_shape_dtype_and_name_are_identity_bearing(mode):
    """Folded in explicitly, so permuted tensors cannot collide under sampling."""
    assert digest_state_dict({"w": torch.ones(4, 2)}, mode) != digest_state_dict(
        {"w": torch.ones(2, 4)}, mode
    )
    assert digest_state_dict({"w": torch.ones(4)}, mode) != digest_state_dict(
        {"v": torch.ones(4)}, mode
    )
    assert digest_state_dict(
        {"w": torch.ones(4, dtype=torch.float32)}, mode
    ) != digest_state_dict({"w": torch.ones(4, dtype=torch.float16)}, mode)
    # Two tensors swapped between names: same bytes, different assignment.
    ones, twos = torch.ones(4), torch.full((4,), 2.0)
    assert digest_state_dict({"a": ones, "b": twos}, mode) != digest_state_dict(
        {"a": twos, "b": ones}, mode
    )


def test_full_mode_detects_a_single_element_difference():
    """Exact content addressing, which is why it is the default."""
    a = torch.zeros(1024, 1024)
    b = a.clone()
    b[500, 500] = 1.0
    assert digest_state_dict({"w": a}, DIGEST_MODE_FULL) != digest_state_dict(
        {"w": b}, DIGEST_MODE_FULL
    )


def test_sample_mode_is_documented_as_weaker():
    """Honest bound: sampling cannot see a difference it does not sample.

    This is why ``full`` is the default and ``sample`` logs a warning. Stated by
    construction rather than by guessing one offset: sampling reads a fixed budget
    per tensor, so for a tensor far larger than that budget there must exist
    single-byte changes it cannot detect. Scanning a spread of offsets finds one
    without depending on where this process's salt happens to place the chunks --
    the earlier version hard-coded a "mid-span" offset, which the salt made
    nondeterministic.
    """
    a = torch.zeros(4096, 1024)  # 16 MiB against a 64 KiB sample budget
    total_elements = a.numel()

    missed = 0
    detected_by_full = 0
    for step in range(1, 40):
        b = a.clone()
        b.view(-1)[(total_elements * step) // 40] = 1.0
        if digest_state_dict({"w": a}, DIGEST_MODE_FULL) != digest_state_dict(
            {"w": b}, DIGEST_MODE_FULL
        ):
            detected_by_full += 1
        if digest_state_dict({"w": a}, DIGEST_MODE_SAMPLE) == digest_state_dict(
            {"w": b}, DIGEST_MODE_SAMPLE
        ):
            missed += 1

    assert detected_by_full == 39, "full mode must detect every difference"
    assert missed > 0, (
        "sample mode detected every single-byte change across 39 offsets, which "
        "contradicts its bounded read budget -- check the sampling logic"
    )


def test_sample_offsets_and_digests_are_process_private():
    """Unsalted sampling is a forgeable substitution vector, not just weaker.

    The offsets would be fixed and public, so a caller able to supply weight bytes
    could craft a checkpoint agreeing with a victim's sampled chunks and be handed
    the victim's shared copy. The salt makes which bytes are read unknowable from
    outside the worker.
    """
    import importlib

    import djinn.server.model_cache_v23 as module

    state = {"w": torch.arange(2_000_000, dtype=torch.float32)}
    before_salt = module._SAMPLE_SALT
    sampled_before = module.digest_state_dict(state, DIGEST_MODE_SAMPLE)
    full_before = module.digest_state_dict(state, DIGEST_MODE_FULL)

    # Sharing depends on the digest being stable *within* a process.
    assert module.digest_state_dict(state, DIGEST_MODE_SAMPLE) == sampled_before

    importlib.reload(module)  # stands in for a second worker process
    try:
        assert module._SAMPLE_SALT != before_salt
        assert module.digest_state_dict(state, DIGEST_MODE_SAMPLE) != sampled_before
        # `full` reads every byte, so it is already unforgeable and stays
        # reproducible across processes -- useful for debugging.
        assert module.digest_state_dict(state, DIGEST_MODE_FULL) == full_before
    finally:
        importlib.reload(module)


def test_salting_does_not_break_detection_of_a_rescaled_tensor():
    """The case the aliasing bug actually involved must still be caught cheaply."""
    base = torch.arange(500_000, dtype=torch.float32)
    assert digest_state_dict({"w": base}, DIGEST_MODE_SAMPLE) != digest_state_dict(
        {"w": base * 1.25}, DIGEST_MODE_SAMPLE
    )


def test_the_two_modes_are_not_interchangeable():
    """A digest carries its mode, so switching modes cannot produce a false share."""
    state = {"w": torch.arange(65536, dtype=torch.float32)}
    assert digest_state_dict(state, DIGEST_MODE_FULL) != digest_state_dict(
        state, DIGEST_MODE_SAMPLE
    )


@pytest.mark.parametrize("mode", MODES)
def test_bfloat16_is_digestible(mode):
    """numpy cannot represent bf16, so the reinterpretation happens in torch."""
    a = {"w": torch.ones(128, dtype=torch.bfloat16)}
    b = {"w": torch.full((128,), 2.0, dtype=torch.bfloat16)}
    assert digest_state_dict(a, mode) != digest_state_dict(b, mode)
    assert digest_state_dict(a, mode) == digest_state_dict(
        {"w": torch.ones(128, dtype=torch.bfloat16)}, mode
    )


@pytest.mark.parametrize("mode", MODES)
def test_non_contiguous_and_empty_tensors_are_handled(mode):
    """Real state dicts contain both; neither may raise."""
    source = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    transposed = source.t()
    assert digest_state_dict({"w": transposed}, mode)
    # A transpose has the same bytes in a different logical order, so it must not
    # digest the same as the original.
    assert digest_state_dict({"w": transposed}, mode) != digest_state_dict(
        {"w": source}, mode
    )
    assert digest_state_dict({"w": torch.zeros(0)}, mode)


@pytest.mark.parametrize("mode", MODES)
def test_non_tensor_entries_are_identity_bearing(mode):
    """Some checkpoints carry scalars or metadata in the state dict."""
    assert digest_state_dict({"step": 1}, mode) != digest_state_dict({"step": 2}, mode)
