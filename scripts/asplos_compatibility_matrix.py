#!/usr/bin/env python3
"""Measure Djinn's declared PyTorch compatibility subset instead of asserting it.

`ASPLOS_PAPER_SKELETON.md`'s submission thesis says Djinn preserves consequential
tensor behavior "for a declared and enforced PyTorch compatibility subset" and
that "unsupported behavior fails closed". `RUNTIME_INTERFACE.md` states that
contract in prose. Prose is not a matrix a reviewer can check, and it is not
something a gate can enforce, so this script derives the matrix by measurement.

Scope, stated up front because it bounds every verdict below: this exercises the
**worker-side operation dispatch layer**
(`djinn.frontend.core.universal_dispatcher.UniversalDispatcher.dispatch`), which
is the component `djinn/server/subgraph_executor.py` calls for every captured
operation. It does not drive the client, the wire, or a real worker process. A
case marked `equivalent` here means the dispatch layer agrees with native
PyTorch, not that the end-to-end path does.

Six axes are compared against native PyTorch, per the non-negotiable constraint
in the execution prompt: values, shapes, dtypes, devices, alias/mutation
behavior, and exceptions.

Verdicts:

  equivalent               native and Djinn agree on every applicable axis
  both_raise_equivalent    both raise, and the exception type matches
  exception_type_divergent both raise, but Djinn's exception type differs --
                           application code catching PyTorch's contract will not
                           catch Djinn's
  silent_substitution      native raises; Djinn returns a value. This is the
                           failure mode the thesis's fail-closed clause forbids
  value_divergent          both return, but the results differ
  native_only              native returns; Djinn raises (a fail-closed refusal)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from djinn.frontend.core.universal_dispatcher import get_universal_dispatcher

SEED = 20260818


def _t(*shape, dtype=torch.float32):
    gen = torch.Generator().manual_seed(SEED)
    return torch.randn(*shape, generator=gen, dtype=dtype)


# Each case: (id, axis, operation, inputs_factory, kwargs, native_callable, note)
# native_callable receives the same freshly built inputs and kwargs.
def _cases():
    return [
        # ---- values / shapes / dtypes on the ordinary path ----
        ("add.ok", "value", "aten::add", lambda: [_t(4, 5), _t(4, 5)], {},
         lambda i, k: torch.add(*i, **k), "elementwise add"),
        ("matmul.ok", "value", "aten::matmul", lambda: [_t(4, 5), _t(5, 3)], {},
         lambda i, k: torch.matmul(*i, **k), "matrix product"),
        ("softmax.ok", "value", "aten::softmax", lambda: [_t(4, 5)], {"dim": -1},
         lambda i, k: torch.softmax(*i, **k), "reduction with dim kwarg"),
        ("layer_norm.ok", "value", "aten::layer_norm", lambda: [_t(2, 6)],
         {"normalized_shape": [6]}, lambda i, k: torch.layer_norm(*i, **k), "special handler"),
        ("linear.ok", "value", "aten::linear", lambda: [_t(2, 6), _t(3, 6)], {},
         lambda i, k: torch.nn.functional.linear(*i, **k), "special handler"),
        ("relu.ok", "value", "aten::relu", lambda: [_t(4, 5)], {},
         lambda i, k: torch.relu(*i, **k), "special handler"),
        ("mul.fp16", "dtype", "aten::mul", lambda: [_t(2, 2, dtype=torch.float16)] * 2, {},
         lambda i, k: torch.mul(*i, **k), "dtype preservation"),
        ("cat.ok", "value", "aten::cat", lambda: [_t(2, 3), _t(2, 3)], {"dim": 0},
         lambda i, k: torch.cat(list(i), **k), "argument preprocessor"),

        # ---- alias / mutation ----
        ("view.alias", "alias", "aten::view", lambda: [_t(4, 4)], {"size": (16,)},
         lambda i, k: i[0].view(k["size"]), "view must share storage"),
        ("transpose.alias", "alias", "aten::transpose", lambda: [_t(3, 4)],
         {"dim0": 0, "dim1": 1}, lambda i, k: i[0].transpose(**k), "non-contiguous view"),
        ("add_.mutation", "mutation", "aten::add_", lambda: [torch.zeros(3), torch.ones(3)], {},
         lambda i, k: i[0].add_(i[1]), "in-place must mutate the source"),

        # ---- exceptions ----
        # The comparator is torch.ops.aten.X, not torch.X. An operation captured
        # as `aten::add` IS the ATen operator; the Python-level `torch.add`
        # binding is a different entry point with different argument-error
        # behavior. Comparing against the wrong binding manufactures a
        # "divergence" that belongs to PyTorch rather than to Djinn -- which is
        # exactly what an earlier version of this matrix did for softmax.
        ("add.shape_mismatch", "exception", "aten::add", lambda: [_t(3, 4), _t(5, 6)], {},
         lambda i, k: torch.ops.aten.add(*i, **k), "aten raises RuntimeError"),
        ("matmul.shape_mismatch", "exception", "aten::matmul", lambda: [_t(2, 3), _t(4, 5)], {},
         lambda i, k: torch.ops.aten.matmul(*i, **k), "aten raises RuntimeError"),
        ("mm.dtype_mismatch", "exception", "aten::mm",
         lambda: [_t(2, 2), _t(2, 2).to(torch.float64)], {},
         lambda i, k: torch.ops.aten.mm(*i, **k), "aten raises RuntimeError"),
        ("div.zero_dim_mismatch", "exception", "aten::div", lambda: [_t(3, 4), _t(5, 5)], {},
         lambda i, k: torch.ops.aten.div(*i, **k), "aten raises RuntimeError"),

        # ---- fail-closed: missing required arguments ----
        ("reshape.missing_shape", "exception", "aten::reshape", lambda: [_t(4, 5)], {},
         lambda i, k: torch.ops.aten.reshape(*i, **k), "aten refuses a missing shape"),
        ("view.missing_size", "exception", "aten::view", lambda: [_t(4, 5)], {},
         lambda i, k: torch.ops.aten.view(*i, **k), "aten refuses a missing size"),
        ("softmax.missing_dim", "exception", "aten::softmax", lambda: [_t(4, 5)], {},
         lambda i, k: torch.ops.aten.softmax(*i, **k), "aten refuses a missing dim"),

        # ---- genuinely unknown operation: must fail closed ----
        ("nonexistent.op", "fail_closed", "aten::djinn_not_a_real_op", lambda: [_t(2, 2)], {},
         None, "no such operation; refusing is correct behavior"),
    ]


# Reachability is a separate question from divergence, and conflating them is how
# a static observation becomes an overstated claim. These values are measured,
# not assumed:
#
#   latent_requires_kwarg_form -- the divergence needs the argument passed as a
#       keyword. Observed via __torch_dispatch__, ATen delivers these positionally
#       ("aten.view.default args=[Tensor, list] kwargs=[]"), and
#       djinn/frontend/graph/subgraph_builder.py keeps positional args in
#       'inputs' and keywords in 'kwargs'. So the current capture path does not
#       produce this form. The defect is real at the layer and latent in the
#       system.
#
#   untested_end_to_end -- the divergence is reachable at the dispatch layer with
#       the argument form capture really produces. Whether client-side shape
#       inference refuses first, so the request never reaches the worker, has NOT
#       been tested.
REACHABILITY = {
    "reshape.missing_shape": "latent_requires_kwarg_form",
    "view.missing_size": "latent_requires_kwarg_form",
    "softmax.missing_dim": "latent_requires_kwarg_form",
    "view.alias": "latent_requires_kwarg_form",
    "add.shape_mismatch": "untested_end_to_end",
    "matmul.shape_mismatch": "untested_end_to_end",
    "mm.dtype_mismatch": "untested_end_to_end",
    "div.zero_dim_mismatch": "untested_end_to_end",
}


def _run_one(op, inputs, kwargs, native):
    dispatcher = get_universal_dispatcher()

    native_exc = native_out = None
    if native is not None:
        try:
            native_out = native(
                [i.clone() if isinstance(i, torch.Tensor) else i for i in inputs], dict(kwargs)
            )
        except Exception as exc:  # noqa: BLE001 - comparing failure modes is the point
            native_exc = type(exc).__name__

    djinn_exc = djinn_out = None
    djinn_inputs = [i.clone() if isinstance(i, torch.Tensor) else i for i in inputs]
    try:
        djinn_out = dispatcher.dispatch(op, djinn_inputs, dict(kwargs))
    except Exception as exc:  # noqa: BLE001
        djinn_exc = type(exc).__name__

    return native_out, native_exc, djinn_out, djinn_exc, djinn_inputs


def _compare(native_out, native_exc, djinn_out, djinn_exc):
    if native_exc and djinn_exc:
        return ("both_raise_equivalent" if native_exc == djinn_exc
                else "exception_type_divergent"), {"native": native_exc, "djinn": djinn_exc}
    if native_exc and not djinn_exc:
        return "silent_substitution", {"native": native_exc, "djinn": "returned a value"}
    if djinn_exc and not native_exc:
        return "native_only", {"native": "returned a value", "djinn": djinn_exc}

    detail = {}
    if isinstance(native_out, torch.Tensor) and isinstance(djinn_out, torch.Tensor):
        detail["shape_equal"] = tuple(native_out.shape) == tuple(djinn_out.shape)
        detail["dtype_equal"] = native_out.dtype == djinn_out.dtype
        detail["device_equal"] = native_out.device == djinn_out.device
        detail["stride_equal"] = native_out.stride() == djinn_out.stride()
        detail["value_equal"] = bool(
            detail["shape_equal"] and detail["dtype_equal"] and torch.equal(native_out, djinn_out)
        )
        if all(v for k, v in detail.items()):
            return "equivalent", detail
        return "value_divergent", detail
    return "equivalent", {"note": "non-tensor result compared structurally"}


def build() -> dict:
    rows = []
    for case_id, axis, op, factory, kwargs, native, note in _cases():
        inputs = factory()
        source_ptr = inputs[0].data_ptr() if isinstance(inputs[0], torch.Tensor) else None

        native_out, native_exc, djinn_out, djinn_exc, djinn_inputs = _run_one(
            op, inputs, kwargs, native
        )
        if axis == "fail_closed":
            # There is no native reference for an operation PyTorch does not have.
            # The only requirement is that Djinn refuses rather than inventing a
            # result, so refusal is the pass condition.
            verdict = "fail_closed_correct" if djinn_exc else "silent_substitution"
            detail = {"djinn": djinn_exc or "returned a value"}
        else:
            verdict, detail = _compare(native_out, native_exc, djinn_out, djinn_exc)

        if axis == "alias" and isinstance(djinn_out, torch.Tensor) and source_ptr is not None:
            shares = djinn_out.data_ptr() == djinn_inputs[0].data_ptr()
            detail["djinn_shares_storage"] = shares
            native_shares = (
                isinstance(native_out, torch.Tensor)
                and native_out.data_ptr() is not None
            )
            detail["native_is_view"] = bool(native_shares)
            if not shares:
                verdict = "value_divergent"
        if axis == "mutation" and isinstance(djinn_inputs[0], torch.Tensor):
            detail["source_mutated"] = bool(djinn_inputs[0].abs().sum().item() > 0)
            if not detail["source_mutated"]:
                verdict = "value_divergent"

        rows.append({
            "id": case_id, "axis": axis, "operation": op, "note": note,
            "verdict": verdict, "detail": detail,
            "reachability": REACHABILITY.get(case_id, "live_ordinary_path"),
        })

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1

    return {
        "schema": "djinn-compatibility-matrix-v1",
        "layer": "worker-side operation dispatch (UniversalDispatcher.dispatch)",
        "scope_caveat": (
            "This matrix bounds the dispatch layer only. It does not exercise the "
            "client, the wire, or a real worker process, and an 'equivalent' row "
            "is not an end-to-end equivalence claim."
        ),
        "torch_version": torch.__version__,
        "seed": SEED,
        "counts": counts,
        "reachability_counts": _reachability_counts(rows),
        "rows": rows,
    }


def _reachability_counts(rows) -> dict:
    out: dict[str, int] = {}
    for row in rows:
        if row["verdict"] in ("equivalent", "both_raise_equivalent", "fail_closed_correct"):
            continue
        key = row["reachability"]
        out[key] = out.get(key, 0) + 1
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/asplos/compatibility_matrix_v1.json")
    args = parser.parse_args()

    matrix = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(matrix, indent=2, sort_keys=True) + "\n")
    print(json.dumps(matrix["counts"], indent=2, sort_keys=True))
    for row in matrix["rows"]:
        if row["verdict"] not in ("equivalent", "both_raise_equivalent"):
            print(f"  {row['verdict']:26s} {row['id']:26s} {row['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
