"""Frozen study constants and scientific decisions, shared with CPU-only kernels."""
import hashlib
import json
import math
import random
from pathlib import Path

REVISION = "315b20096dc791d381d514deb5f8bd9c8d6d3061"
LAYERS = (8, 12, 16, 20)
SEEDS = (1201, 1202, 1203, 1204, 1205, 1206)
CASE_SEED = 20261202
CAPACITY = (4, 8, 12, 16, 24, 32, 48, 64)
TIMERS = (None, 2, 10, 30)
POLICIES = ("compact", "recompute", "menu")
DURATION = 1800
PREDICTIONS = [
    "Returning-cell latency benefits from local reuse above a measured payload size.",
    "At memory pressure stored Djinn may serve more verified investigations or on-time peers.",
    "Framework-visible boundaries and future inputs can improve placement for either worker.",
]


def dump(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recovery(clean, edit, patched):
    """Signed movement in logits toward the clean preference; retain overshoot and ties."""
    return (patched - edit) * ((clean > edit) - (clean < edit))


def selection(clean, edit, patches):
    scores = {int(k): recovery(clean, edit, v) for k, v in patches.items()}
    if set(scores) != set(LAYERS):
        raise ValueError("four block results are required")
    layer = max(scores, key=lambda k: (scores[k], -k))
    return layer, scores[layer] <= 0, scores


def final_result(clean, a, b, patches, follow, threshold=0.0):
    layer, neighbor, scores = selection(clean, a, patches)
    return dict(block=layer, neighbor=neighbor, recovery_a=scores[layer],
                recovery_b=recovery(clean, b, follow), threshold=threshold,
                recovered_a=scores[layer] > threshold,
                transferred=recovery(clean, b, follow) > threshold)


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    lower = math.floor(index)
    return values[lower] + (values[math.ceil(index)] - values[lower]) * (index-lower)


def cohort_start(user):
    return (0, 45, 100, 180)[user % 4] + 20 * (user // 4)


def case_orders(cases, n, seed):
    """Disjoint paper streams guarantee distinct active papers at unequal service speeds."""
    rows = list(cases)
    random.Random(seed).shuffle(rows)
    if n > len(rows):
        raise ValueError(f"{n} distinct notebooks need at least {n} distinct papers")
    return [rows[i::n] for i in range(n)]
