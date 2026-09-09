"""Djinn arm adapters for P1-P5. These spans are COUNTED for F2.

The tensor-program bodies live in programs.py and are excluded from both arms.
What appears here is only what the application author writes because the workload
crosses Djinn's remote boundary.

Committed input bytes are placed on the worker through the documented
persist/as_lazy path, so both arms consume byte-identical values as v1.3 requires.
"""
import torch
import djinn
from programs import (p1_forward_loss, p2_view_mutation, p3_training_step,
                      p4_dynamic, p5_polynomial)


def djinn_connect(address):
    djinn.init(server_address=address, auto_connect=True)


def _remote(t):
    handle = djinn.persist(t)
    return handle, handle.as_lazy()


def djinn_p1(d):
    hs, ts = zip(*[_remote(d[k]) for k in ("x", "y", "w1", "w2")])
    loss = p1_forward_loss(*ts)
    value = float(loss.cpu())
    for h in hs:
        h.close()
    return {"loss": value}


def djinn_p2(d):
    hs, ts = zip(*[_remote(d[k]) for k in ("p2_base", "p2_delta")])
    base, view, subview = p2_view_mutation(ts[0], ts[1], 2)
    observed = {
        "base_shape": list(base.shape), "view_shape": list(view.shape),
        "subview_shape": list(subview.shape),
        "view_contiguous": bool(view.is_contiguous()),
        "base_checksum": float(base.cpu().to(torch.float64).sum()),
    }
    for h in hs:
        h.close()
    return observed


def djinn_p3(d):
    hs, ts = zip(*[_remote(d[k]) for k in ("x", "y", "w1", "w2")])
    loss, w1o, w2o = p3_training_step(ts[0], ts[1], ts[2], ts[3], 1e-6)
    out = {"loss": float(loss.cpu()),
           "w1_checksum": float(w1o.cpu().to(torch.float64).sum()),
           "w2_checksum": float(w2o.cpu().to(torch.float64).sum())}
    for h in hs:
        h.close()
    return out


def djinn_p4(d, repetitions):
    keys = ("x", "wi", "bi", "wm", "bm", "wo", "bo")
    hs, ts = zip(*[_remote(d[k]) for k in keys])
    y = p4_dynamic(*ts, repetitions)
    value = float(y.cpu().to(torch.float64).sum())
    for h in hs:
        h.close()
    return value


def djinn_p5(d):
    keys = ("p5_x", "p5_y", "a", "b", "c", "d")
    hs, ts = zip(*[_remote(d[k]) for k in keys])
    loss = p5_polynomial(*ts)
    value = float(loss.cpu())
    for h in hs:
        h.close()
    return {"loss": value}
