"""Deterministic inputs for P1-P5, with digests both arms must match.

v1.3 requires byte-identical initial tensor values across arms, confirmed by
digest BEFORE execution. Values are committed and deterministic; dimensions are
reduced while preserving rank and operator sequence, which v1.3 section 5 permits.
"""
import hashlib

import torch

SEED = 20260819
DTYPE = torch.float32
N, D_IN, H, D_OUT = 8, 32, 16, 4
LEARNING_RATE = 1e-6
P2_K = 2
P4_REPETITIONS = (0, 3)


def _g():
    return torch.Generator().manual_seed(SEED)


def digest(*tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        c = t.detach().to("cpu").contiguous()
        h.update(str(tuple(c.shape)).encode())
        h.update(str(c.dtype).encode())
        h.update(c.numpy().tobytes())
    return h.hexdigest()


def make():
    """All inputs, on CPU, deterministic."""
    g = _g()
    r = lambda *s: torch.randn(*s, generator=g, dtype=DTYPE)
    d = {
        "x": r(N, D_IN), "y": r(N, D_OUT),
        "w1": r(D_IN, H), "w2": r(H, D_OUT),
        "p2_base": r(4, 5), "p2_delta": r(P2_K, 4),
        "wi": r(H, D_IN), "bi": r(H), "wm": r(H, H), "bm": r(H),
        "wo": r(D_OUT, H), "bo": r(D_OUT),
        "p5_x": r(64), "p5_y": r(64),
        "a": r(()), "b": r(()), "c": r(()), "d": r(()),
    }
    return d


def digests(d) -> dict:
    return {k: digest(v) for k, v in sorted(d.items())}
