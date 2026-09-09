"""Native reference oracle for P1-P5. Not an arm; not counted."""
import torch
from programs import (p1_forward_loss, p2_view_mutation, p3_training_step,
                      p4_dynamic, p5_polynomial)


def observe_alias(base, view, subview):
    """The properties P2 must compare: partition, strides, offsets, contiguity."""
    return {
        "base_shape": list(base.shape), "view_shape": list(view.shape),
        "subview_shape": list(subview.shape),
        "base_stride": list(base.stride()), "view_stride": list(view.stride()),
        "subview_stride": list(subview.stride()),
        "base_offset": base.storage_offset(), "view_offset": view.storage_offset(),
        "subview_offset": subview.storage_offset(),
        "view_contiguous": bool(view.is_contiguous()),
        "base_contiguous": bool(base.is_contiguous()),
        "view_shares_base": view.data_ptr() == base.data_ptr(),
        "subview_shares_base": subview.untyped_storage().data_ptr() == base.untyped_storage().data_ptr(),
        "base_checksum": float(base.to(torch.float64).sum()),
    }


def run_all(d, device="cpu"):
    t = {k: v.to(device).clone() for k, v in d.items()}
    out = {}
    out["P1"] = {"loss": float(p1_forward_loss(t["x"], t["y"], t["w1"], t["w2"]))}

    base = t["p2_base"].clone()
    b, v, s = p2_view_mutation(base, t["p2_delta"].to(device), 2)
    out["P2"] = observe_alias(b, v, s)

    w1, w2 = t["w1"].clone(), t["w2"].clone()
    loss, w1o, w2o = p3_training_step(t["x"], t["y"], w1, w2, 1e-6)
    out["P3"] = {"loss": float(loss),
                 "w1_checksum": float(w1o.to(torch.float64).sum()),
                 "w2_checksum": float(w2o.to(torch.float64).sum())}

    out["P4"] = {}
    for reps in (0, 3):
        y = p4_dynamic(t["x"], t["wi"], t["bi"], t["wm"], t["bm"], t["wo"], t["bo"], reps)
        out["P4"][f"reps{reps}"] = float(y.to(torch.float64).sum())

    out["P5"] = {"loss": float(p5_polynomial(t["p5_x"], t["p5_y"], t["a"], t["b"], t["c"], t["d"]))}
    return out
