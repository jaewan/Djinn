"""Ray arm adapters for P1-P5. These spans are COUNTED for F2.

Same counting boundary: the tensor-program bodies are excluded. Written against
the reusable facade (ray_client_facade.py), which is infrastructure reported
separately, exactly as Djinn's frontend is.
"""
from ray_client_facade import RemoteSession
from programs import (p1_forward_loss, p2_view_mutation, p3_training_step,
                      p4_dynamic, p5_polynomial)


def ray_connect(dtype="float32", namespace=None):
    return RemoteSession(name="hlt1-svc", dtype=dtype, namespace=namespace)


def ray_p1(session, d):
    def program_p1(ctx):
        i = ctx["inputs"]
        return p1_forward_loss(i["x"], i["y"], i["w1"], i["w2"])
    loss = session.run(program_p1, **{k: d[k] for k in ("x", "y", "w1", "w2")})
    return {"loss": float(loss)}


def ray_p2(session, d):
    def program_p2(ctx):
        i = ctx["inputs"]
        base, view, subview = p2_view_mutation(i["p2_base"], i["p2_delta"], 2)
        t = ctx["torch"]
        return t.tensor([
            base.shape[0], base.shape[1], view.shape[0], view.shape[1],
            subview.shape[0], subview.shape[1],
            view.stride()[0], view.stride()[1],
            subview.storage_offset(), int(view.is_contiguous()),
            int(view.data_ptr() == base.data_ptr()),
            float(base.to(t.float64).sum()),
        ], dtype=t.float64)
    v = session.run(program_p2, p2_base=d["p2_base"], p2_delta=d["p2_delta"]).tolist()
    return {"base_shape": [int(v[0]), int(v[1])], "view_shape": [int(v[2]), int(v[3])],
            "subview_shape": [int(v[4]), int(v[5])],
            "view_stride": [int(v[6]), int(v[7])], "subview_offset": int(v[8]),
            "view_contiguous": bool(v[9]), "view_shares_base": bool(v[10]),
            "base_checksum": v[11]}


def ray_p3(session, d):
    def program_p3(ctx):
        i, t = ctx["inputs"], ctx["torch"]
        loss, w1o, w2o = p3_training_step(i["x"], i["y"], i["w1"], i["w2"], 1e-6)
        return t.tensor([float(loss), float(w1o.to(t.float64).sum()),
                         float(w2o.to(t.float64).sum())], dtype=t.float64)
    v = session.run(program_p3, **{k: d[k] for k in ("x", "y", "w1", "w2")}).tolist()
    return {"loss": v[0], "w1_checksum": v[1], "w2_checksum": v[2]}


def ray_p4(session, d, repetitions):
    keys = ("x", "wi", "bi", "wm", "bm", "wo", "bo")
    def program_p4(ctx):
        i, t = ctx["inputs"], ctx["torch"]
        y = p4_dynamic(*[i[k] for k in keys], i["repetitions"])
        return y.to(t.float64).sum()
    v = session.run(program_p4, repetitions=repetitions, **{k: d[k] for k in keys})
    return float(v)


def ray_p5(session, d):
    keys = ("p5_x", "p5_y", "a", "b", "c", "d")
    def program_p5(ctx):
        i = ctx["inputs"]
        return p5_polynomial(*[i[k] for k in keys])
    return {"loss": float(session.run(program_p5, **{k: d[k] for k in keys}))}
