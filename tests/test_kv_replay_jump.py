"""P2.0 F5: growth_split's replay jumps over runs of in-place appends.

The reference below is the pre-change _replay (one pass over every tensor per
forward), kept verbatim to prove the faster replay returns identical results.
"""
import copy
import random
import time

import pytest

from djinn.server import kv_append
from djinn.server.kv_append import chunk_tokens


def reference_replay(state, extents, appends, append_path):
    """Advance ``state`` through ``appends``; return (peak, live, first) bytes."""
    chunk = chunk_tokens() if append_path else 0
    live = peak = first = 0
    for forward, n in enumerate(appends):
        for item in state:
            length, capacity, key, per_token, orig, intermediate = item
            if (key is not None and capacity is not None and extents.get(key) == length
                    and length + n <= capacity):
                extents[key] = length + n
                item[0] = length + n
                continue
            new_capacity = length + n + chunk
            new_bytes = new_capacity * per_token
            peak = max(peak, live + new_bytes)          # old and new coexist
            if intermediate:
                live -= capacity * per_token if capacity is not None else length * per_token
            live += new_bytes
            if append_path:
                key = object()
                extents[key] = length + n
                item[:] = [length + n, new_capacity, key, per_token, orig, True]
            else:
                item[:] = [length + n, new_capacity, None, per_token, orig, True]
        peak = max(peak, live)
        if forward == 0:
            first = live
    return peak, live, first



def _state(rng, items, shared):
    state, extents, keys = [], {}, []
    for i in range(items):
        length = rng.randint(1, 300)
        kind = rng.random()
        if kind < 0.15:                                   # not owned: stock append
            state.append([length, None, None, 4, length * 4, False])
            continue
        capacity = length + rng.randint(0, 200)
        if shared and keys and rng.random() < 0.3:        # alias an earlier buffer
            key = rng.choice(keys)
        else:
            key = object()
            keys.append(key)
            extents[key] = length if rng.random() < 0.85 else length + rng.randint(1, 3)
        state.append([length, capacity, key, rng.choice([2, 4, 8]), length * 4, False])
    return state, extents


@pytest.mark.parametrize("seed", range(300))
def test_jumping_replay_equals_the_stepwise_reference(seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setenv(kv_append.ENV, str(rng.choice([0, 1, 16, 128])))
    append_path = rng.random() < 0.9
    state, extents = _state(rng, rng.randint(1, 12), shared=rng.random() < 0.3)
    appends = [rng.randint(1, 40)] + [1] * rng.randint(0, 700)
    if rng.random() < 0.2:                                # arbitrary multi-token forwards too
        appends += [rng.randint(1, 9) for _ in range(rng.randint(1, 20))] + [1] * rng.randint(0, 300)
    s1, e1 = copy.deepcopy((state, extents))
    # deepcopy maps the key objects consistently between state and extents
    got = kv_append._replay(state, extents, appends, append_path)
    want = reference_replay(s1, e1, appends, append_path)
    assert got == want
    assert [item[:2] + item[3:] for item in state] == [item[:2] + item[3:] for item in s1]
    # Keys: the same sharing pattern (which items share a record, which are
    # None) and the same extent per record (review: compare these too).
    def shape(st, ext):
        ids = {}
        return [(None if it[2] is None else ids.setdefault(id(it[2]), len(ids)),
                 None if it[2] is None else ext.get(it[2])) for it in st]
    assert shape(state, extents) == shape(s1, e1)
    assert len(extents) == len(e1)


def test_replay_cost_scales_with_regrowths_not_generation_steps(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "128")
    state = [[2048, 2048 + 128, object(), 512, 0, False] for _ in range(64)]
    extents = {item[2]: item[0] for item in state}
    appends = [1] * 200_000
    t0 = time.perf_counter()
    kv_append._replay(state, extents, appends, True)
    assert time.perf_counter() - t0 < 0.5            # stepwise: 12.8M item visits (seconds)
