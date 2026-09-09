"""Ray arm: contract-facing adapters for the F2 comparison.

Same counting boundary. The tensor-program bodies are byte-identical in intent to
the Djinn arm's and are excluded from both.
"""
import ray
import ray.cloudpickle as cloudpickle

from ray_tensor_service import TensorService


def tensor_program_chain(x, b, n):
    """NOT COUNTED: the arithmetic, identical in both arms."""
    for _ in range(n):
        x = x + b
    return x


def tensor_program_refine(x, scale):
    """NOT COUNTED: the arithmetic, identical in both arms."""
    return (x * scale).relu()


def ray_w1_adapter(n):
    svc = TensorService.options(name="lt-svc", get_if_exists=True).remote()
    gen = ray.get(svc.open_session.remote("w1"))["generation"]
    def program(ctx):
        t = ctx["torch"]
        a = t.randn(64, 64, device="cuda", dtype=ctx["dtype"])
        b = t.randn(64, 64, device="cuda", dtype=ctx["dtype"])
        return tensor_program_chain(a, b, ctx["inputs"]["n"])
    out = ray.get(svc.execute.remote("w1", gen, "r1", cloudpickle.dumps(program),
                                     None, {"n": n}))
    ray.get(svc.close_session.remote("w1"))
    return out["value"]


def ray_w2_adapter(n, scale):
    svc = TensorService.options(name="lt-svc", get_if_exists=True).remote()
    gen = ray.get(svc.open_session.remote("w2"))["generation"]
    def make(ctx):
        t = ctx["torch"]
        a = t.randn(64, 64, device="cuda", dtype=ctx["dtype"])
        b = t.randn(64, 64, device="cuda", dtype=ctx["dtype"])
        mid = tensor_program_chain(a, b, ctx["inputs"]["n"])
        return {"mid": mid, "observed": float(mid.sum())}
    first = ray.get(svc.execute.remote("w2", gen, "r1", cloudpickle.dumps(make),
                                       None, {"n": n}, None, True))
    handle_id = first["handles"]["mid"]
    observed = first["handles"]["observed"]
    def refine(ctx):
        return tensor_program_refine(ctx["handles"][ctx["inputs"]["h"]], ctx["inputs"]["scale"])
    out = ray.get(svc.execute.remote("w2", gen, "r2", cloudpickle.dumps(refine),
                                     [handle_id], {"h": handle_id, "scale": scale},
                                     None, False, 300.0, 300.0, 300.0,
                                     {handle_id: 0}))
    ray.get(svc.release.remote("w2", gen, handle_id))
    ray.get(svc.close_session.remote("w2"))
    return observed, out["value"]
