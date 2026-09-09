"""A parallel digest must equal the serial one, byte for byte and in order.

Batching the per-storage hash across a thread pool is exactly the kind of change
that can silently reorder results, drop a range, or swallow a worker exception
and return a short list. Any of those would produce a bundle whose recorded
digests do not describe its payload, which the integrity model would then happily
"verify" against itself.

So the acceptance criterion for the parallel path is equivalence to the serial
one, not speed. The size distribution used here is the real Emformer one --
including the 4-byte and 0-byte storages, which are the cases a byte-balanced
partitioner is most likely to mishandle.
"""

from __future__ import annotations

import hashlib
import os

import pytest
import torch

import djinn.core.continuation_bundle as cb


def _serial(buffer, ranges):
    return [hashlib.sha256(buffer[o : o + n]).hexdigest() for o, n in ranges]


def _ranges_from(sizes):
    ranges, offset = [], 0
    for size in sizes:
        ranges.append((offset, size))
        offset += size
    return ranges


# The measured Emformer distribution, plus the awkward tails.
REAL_SIZES = [102400] * 40 + [40960] * 3 + [4096] * 2 + [2048] * 60 + [4] * 20 + [0] * 20


def test_parallel_matches_serial_on_the_real_distribution():
    ranges = _ranges_from(REAL_SIZES)
    buffer = memoryview(bytearray(os.urandom(sum(REAL_SIZES))))
    assert cb._digest_ranges(buffer, ranges) == _serial(buffer, ranges)


def test_parallel_path_is_actually_taken():
    """Guard against the equivalence test passing only because it stayed serial."""
    total = sum(REAL_SIZES)
    assert total >= cb._HASH_MIN_PAYLOAD
    assert len(REAL_SIZES) >= cb._HASH_WORKERS


@pytest.mark.parametrize(
    "sizes",
    [
        [],
        [0],
        [0] * 200,
        [1] * 500,
        [4] * 200,
        [cb._HASH_MIN_PAYLOAD * 2],                    # one huge range
        [cb._HASH_MIN_PAYLOAD * 2] + [0] * 50,         # one huge plus empties
        [1] * 7 + [cb._HASH_MIN_PAYLOAD * 2],          # fewer ranges than workers
        [cb._HASH_MIN_PAYLOAD // 4] * 9,               # just over the threshold
        [3, 0, 5, 0, 0, 7, 1, 0, 9, 0, 11],
    ],
)
def test_parallel_matches_serial_on_edge_shapes(sizes):
    ranges = _ranges_from(sizes)
    buffer = memoryview(bytearray(os.urandom(max(sum(sizes), 1))))
    assert cb._digest_ranges(buffer, ranges) == _serial(buffer, ranges)


def test_every_range_is_covered_exactly_once():
    """Order and count, checked independently of the digest values.

    A partitioner that dropped or duplicated a run could still return a list of
    the right length if two errors cancelled; distinct content per range makes
    that detectable.
    """
    sizes = [64] * 200
    buffer = bytearray()
    for index in range(len(sizes)):
        buffer.extend(bytes([index % 251]) * 64)
    view = memoryview(bytes(buffer))
    ranges = _ranges_from(sizes)
    got = cb._digest_ranges(view, ranges)
    assert got == _serial(view, ranges)
    assert len(got) == len(sizes)


def test_worker_exception_propagates_rather_than_being_swallowed():
    """A failure inside a worker must raise, not yield a short or partial list."""
    ranges = _ranges_from(REAL_SIZES)
    buffer = memoryview(bytearray(os.urandom(sum(REAL_SIZES))))
    original = cb._digest
    calls = {"n": 0}

    def exploding(data):
        calls["n"] += 1
        if calls["n"] > 20:
            raise RuntimeError("planted digest failure")
        return original(data)

    cb._digest = exploding
    try:
        with pytest.raises(RuntimeError, match="planted digest failure"):
            cb._digest_ranges(buffer, ranges)
    finally:
        cb._digest = original


def test_bundle_digests_are_unchanged_by_parallelism():
    """End to end: a real bundle's recorded digests must match a serial recompute."""
    tensors = {f"t{i}": torch.arange(3000, dtype=torch.float32) for i in range(90)}
    bundle = cb.build_continuation(
        session_id="s", continuation_id="c", tensors=tensors
    )
    assert len(bundle.payload) >= cb._HASH_MIN_PAYLOAD
    for entry in bundle.storages:
        start, size = int(entry["offset"]), int(entry["nbytes"])
        assert entry["sha256"] == hashlib.sha256(
            bundle.payload[start : start + size]
        ).hexdigest()
    cb.validate_continuation(bundle)


def test_a_tampered_payload_is_still_caught_on_the_parallel_path():
    """The threshold must not become a hole: big bundles validate too."""
    tensors = {f"t{i}": torch.arange(3000, dtype=torch.float32) for i in range(90)}
    bundle = cb.build_continuation(
        session_id="s", continuation_id="c", tensors=tensors
    )
    payload = bytearray(bundle.payload)
    payload[len(payload) // 2] ^= 0xFF
    import dataclasses

    tampered = dataclasses.replace(bundle, payload=bytes(payload))
    with pytest.raises(cb.InvalidContinuationBundle, match="failed its checksum"):
        cb.validate_continuation(tampered)


@pytest.mark.gpu
def test_pinned_staging_is_reused_and_thread_local():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    first = cb._pinned_staging(1 << 20)
    second = cb._pinned_staging(1 << 20)
    # Identity is the wrong check now that the helper returns a *view* of a
    # bucketed buffer -- two views of one allocation are distinct objects. What
    # must hold is that they share backing storage.
    assert first.data_ptr() == second.data_ptr(), (
        "staging buffer must be reused, not reallocated"
    )
    assert first.is_pinned()

    seen = []
    import threading

    def other():
        seen.append(cb._pinned_staging(1 << 20))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert seen[0].data_ptr() != first.data_ptr(), (
        "staging buffer is shared across threads; two concurrent builds of the "
        "same size would corrupt each other"
    )


# ------------------------------------------------- pinned staging behaviour


def test_pinned_staging_buckets_growing_sizes():
    """A growing payload must not allocate a new pinned buffer every call.

    This is a regression test for a defect the fixed-size benchmark hid
    completely. An Emformer continuation grows ~48.6 KiB per boundary, so keying
    the staging cache on the exact byte count makes every call a cache miss, and
    a first-encounter pinned allocation costs 13-22 ms -- an order of magnitude
    more than the transfer the cache exists to speed up.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    base = 4_400_000
    first = cb._pinned_staging(base)
    assert first.numel() == base
    # Several boundaries' worth of growth must land in the same bucket.
    same_bucket = [cb._pinned_staging(base + i * 49766) for i in range(1, 6)]
    for view in same_bucket:
        assert view.is_pinned()
        assert view.data_ptr() == first.data_ptr(), (
            "growing sizes allocated distinct buffers; the cache is keyed too "
            "tightly and every boundary pays a cold pinned allocation"
        )


def test_pinned_staging_returns_exactly_the_requested_length():
    """Callers index it and take .numpy() on it, so it must not be longer."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    for size in (1, 1000, 1 << 20, (1 << 20) + 1, 4_400_000):
        view = cb._pinned_staging(size)
        assert view.numel() == size
        assert len(memoryview(view.numpy())) == size


def test_state_tensor_round_trip_is_byte_identical():
    """The staged host->device conversion must not alter a single byte."""
    import djinn.server.registered_transition as rt

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for size in (0, 1, 4095, 49_033, 1_048_577, 5_249_766):
        blob = bytes((i * 37 + 11) % 256 for i in range(min(size, 4096)))
        blob = (blob * (size // max(len(blob), 1) + 1))[:size]
        out = rt._bytes_to_state_tensor(blob, device)
        assert out.numel() == size
        assert bytes(out.cpu().numpy()) == blob, f"round trip differs at {size}"


def test_state_tensor_conversion_is_safe_across_threads():
    """Concurrent conversions must not share a staging buffer."""
    import threading

    import djinn.server.registered_transition as rt

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    blobs = [bytes([i]) * 2_000_003 for i in range(1, 5)]
    results: dict[int, bool] = {}

    def convert(index):
        out = rt._bytes_to_state_tensor(blobs[index], device)
        results[index] = bytes(out.cpu().numpy()) == blobs[index]

    threads = [threading.Thread(target=convert, args=(i,)) for i in range(len(blobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(results.values()), f"cross-thread corruption: {results}"
