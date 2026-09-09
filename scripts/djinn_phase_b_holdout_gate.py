"""Phase B: run the drawn holdout (Sample E) through the RTT six-axis oracle.

The six workloads come from `artifacts/asplos/phase_b_draw_20260817`, drawn under
a rule frozen before any candidate was enumerated. They are re-implemented here
against their upstream reference shapes rather than imported wholesale, because
several upstream scripts are `__main__`-driven and not importable — the *shape*
of the state is what the expressiveness question is about, and that is what is
reproduced.

Each workload supplies a native arm and an RTT arm from one shared post-warm-up
state, with the RTT arm building its own model. Admission requires all axes:
outputs equal, final state within tolerance, alias partition identical, no
gradient tensor carried.

Nothing here is tuned to make a workload pass. A refusal is a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.core.transition_registry import TransitionRegistry
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)

SEED = 2026081521
BOUNDARIES = 8

_BOUND: dict[str, Any] = {}


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        storage = tensors[name].untyped_storage()
        if storage.nbytes() == 0:
            continue
        groups.setdefault(storage.data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


# --------------------------------------------------------------- models


def _mlp(din, dh, dout):
    return torch.nn.Sequential(torch.nn.Linear(din, dh), torch.nn.ReLU(),
                               torch.nn.Linear(dh, dout))


class GraphConv(torch.nn.Module):
    """Dense GCN/GAT-shaped layer: A @ (X W). Shape, not the upstream API."""

    def __init__(self, din, dh, dout, attention: bool):
        super().__init__()
        self.l1 = torch.nn.Linear(din, dh)
        self.l2 = torch.nn.Linear(dh, dout)
        self.attention = attention
        if attention:
            self.att = torch.nn.Linear(2 * dh, 1)

    def forward(self, x, adj):
        h = torch.relu(self.l1(x))
        if self.attention:
            n = h.shape[0]
            pair = torch.cat([h.unsqueeze(1).expand(n, n, -1),
                              h.unsqueeze(0).expand(n, n, -1)], dim=-1)
            weights = torch.softmax(
                self.att(pair).squeeze(-1).masked_fill(adj == 0, float("-inf")), dim=-1)
            h = weights @ h
        else:
            h = adj @ h
        return self.l2(h)


class Siamese(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.trunk = _mlp(d, 32, 16)

    def forward(self, a, b):
        return (self.trunk(a) - self.trunk(b)).pow(2).sum(-1)


class GraphAutoEncoder(torch.nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.enc = torch.nn.Linear(d, h)

    def forward(self, x, adj):
        z = torch.relu(self.enc(adj @ x))
        return z @ z.t()


# ------------------------------------------------ the shared transition


def holdout_step(*, tensors, metadata, inputs):
    """One boundary for whichever workload is bound. Module level by necessity."""
    model, loss_fn, opt, data = _BOUND["model"], _BOUND["loss"], _BOUND["opt"], _BOUND["data"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(tensors[f"p.{name}"])
    _load_opt(opt, metadata, tensors)

    opt.zero_grad()
    loss = loss_fn(model, data)
    loss.backward()
    opt.step()

    next_tensors, next_meta = _capture(model, opt, int(metadata["step"]) + 1)
    return {"tensors": next_tensors, "metadata": next_meta,
            "outputs": {"loss": float(loss.detach())}}


def _capture(model, opt, step):
    tensors = {f"p.{n}": p.detach() for n, p in model.named_parameters()}
    sd = opt.state_dict()
    opt_meta = []
    for index, slot in sd["state"].items():
        entry: dict[str, Any] = {"index": int(index)}
        for key, value in slot.items():
            # 0-dim tensors (AdamW's `step`) live on the CPU while the moments
            # are on the device; carrying them as tensors would make the
            # continuation span device classes, which the contract refuses.
            if torch.is_tensor(value) and value.dim() > 0:
                tensors[f"o.{index}.{key}"] = value.detach()
                entry[key] = f"__ref__o.{index}.{key}"
            else:
                entry[key] = float(value)
        opt_meta.append(entry)
    return tensors, {"step": int(step), "optimizer": opt_meta}


def _load_opt(opt, metadata, tensors):
    sd = opt.state_dict()
    for entry in metadata["optimizer"]:
        index = int(entry["index"])
        slot = sd["state"].setdefault(index, {})
        for key, value in entry.items():
            if key == "index":
                continue
            if isinstance(value, str) and value.startswith("__ref__"):
                slot[key] = tensors[value[len("__ref__"):]]
            elif torch.is_tensor(value):
                slot[key] = value
            else:
                slot[key] = torch.tensor(float(value))
    if sd["state"]:
        opt.load_state_dict(sd)


# --------------------------------------------------------------- workloads


def _build_workloads(device):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    n, d = 48, 16
    x = torch.randn(n, d, generator=g).to(device)
    adj = (torch.rand(n, n, generator=g) < 0.15).float()
    adj = ((adj + adj.t()) > 0).float().to(device)
    adj = adj / adj.sum(-1, keepdim=True).clamp(min=1)
    y = torch.randint(0, 4, (n,), generator=g).to(device)
    xa = torch.randn(32, d, generator=g).to(device)
    xb = torch.randn(32, d, generator=g).to(device)
    same = (torch.rand(32, generator=g) < 0.5).float().to(device)
    poly_x = torch.linspace(-1, 1, 64).unsqueeze(-1).to(device)
    poly_y = (3 * poly_x**3 - 2 * poly_x + 1).to(device)
    img = torch.randn(64, 784, generator=g).to(device)
    lab = torch.randint(0, 10, (64,), generator=g).to(device)

    def make(name):
        if name == "pytorch-examples/gat":
            m = GraphConv(d, 24, 4, attention=True).to(device)
            return m, (lambda mm, dt: torch.nn.functional.cross_entropy(mm(dt[0], dt[1]), dt[2])), (x, adj, y)
        if name == "pytorch-examples/gcn":
            m = GraphConv(d, 24, 4, attention=False).to(device)
            return m, (lambda mm, dt: torch.nn.functional.cross_entropy(mm(dt[0], dt[1]), dt[2])), (x, adj, y)
        if name == "pytorch-examples/siamese_network":
            m = Siamese(d).to(device)
            return m, (lambda mm, dt: torch.nn.functional.binary_cross_entropy_with_logits(
                -mm(dt[0], dt[1]), dt[2])), (xa, xb, same)
        if name == "pytorch-examples/regression":
            m = _mlp(1, 16, 1).to(device)
            return m, (lambda mm, dt: torch.nn.functional.mse_loss(mm(dt[0]), dt[1])), (poly_x, poly_y)
        if name == "pytorch-examples/mnist":
            m = _mlp(784, 64, 10).to(device)
            return m, (lambda mm, dt: torch.nn.functional.cross_entropy(mm(dt[0]), dt[1])), (img, lab)
        if name == "pyg/autoencoder":
            m = GraphAutoEncoder(d, 12).to(device)
            return m, (lambda mm, dt: torch.nn.functional.mse_loss(
                torch.sigmoid(mm(dt[0], dt[1])), dt[1])), (x, adj)
        raise KeyError(name)
    return make


def run_workload(name: str, make: Callable, device) -> dict[str, Any]:
    global _BOUND
    torch.manual_seed(SEED)
    model, loss_fn, data = make(name)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    def native_step():
        opt.zero_grad()
        loss = loss_fn(model, data)
        loss.backward()
        opt.step()
        return float(loss.detach())

    native_step()                                    # warm-up, discarded
    seed_tensors, seed_meta = _capture(model, opt, 1)
    seed_bundle = build_continuation(session_id="pb", continuation_id=name,
                                     tensors=seed_tensors, metadata=seed_meta)
    native_losses = [native_step() for _ in range(BOUNDARIES)]
    native_tensors, _ = _capture(model, opt, BOUNDARIES + 1)

    # ---- RTT arm: its own model, never a copy ----
    torch.manual_seed(SEED)
    rtt_model, rtt_loss, rtt_data = make(name)
    _BOUND = {"model": rtt_model, "loss": rtt_loss, "data": rtt_data,
              "opt": torch.optim.AdamW(rtt_model.parameters(), lr=1e-2)}
    independent = rtt_model is not model

    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    spec = registry.register(name="holdout_step", implementation=holdout_step,
                             input_schema={}, output_schema={"loss": "float"},
                             binds={"workload": name})
    ids, versions = seed_continuation(store, session_id="pb", bundle=seed_bundle)
    rtt_losses = []
    for b in range(BOUNDARIES):
        receipt = execute_registered_transition(
            store=store, registry=registry,
            request={"session_id": "pb", "continuation_id": name,
                     "transition_id": f"b{b}", "transition_digest": spec.digest,
                     "schema_version": spec.schema_version,
                     "continuation_states": ids, "expected_versions": versions,
                     "inputs": {}})
        versions = {s: receipt["versions"][s] for s in ids.values()}
        rtt_losses.append(receipt["outputs"]["loss"])

    final = read_continuation(store, session_id="pb", state_ids=ids)
    rtt_tensors, rtt_meta = restore_continuation(final, device=device)

    state_ok, detail = True, ""
    for key in native_tensors:
        a, b_ = native_tensors[key], rtt_tensors.get(key)
        if b_ is None or a.shape != b_.shape:
            state_ok, detail = False, f"{key}: missing or shape differs"
            break
        try:
            torch.testing.assert_close(a, b_, rtol=1e-5, atol=1e-6)
        except AssertionError as exc:
            state_ok, detail = False, f"{key}: {str(exc)[:120]}"
            break

    alias_ok = _partition(native_tensors) == _partition(rtt_tensors)
    grads = [n for n in rtt_tensors if "grad" in n.lower()]
    outputs_ok = native_losses == rtt_losses
    admitted = bool(outputs_ok and state_ok and alias_ok and not grads and independent)

    return {"workload": name, "boundaries": BOUNDARIES,
            "charged_bytes": seed_bundle.charged_bytes,
            "tensors": len(seed_bundle.tensors),
            "storages": len(seed_bundle.storages),
            "outputs_match": bool(outputs_ok),
            "final_state_match": bool(state_ok), "final_state_detail": detail,
            "alias_match": bool(alias_ok),
            "no_gradient_state": not grads,
            "independent_models": bool(independent),
            "terminal_status": "admitted" if admitted else "unsupported_contract"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    make = _build_workloads(device)

    draw = json.loads(Path("artifacts/asplos/phase_b_draw_20260817/draw.json").read_text())
    results = []
    for name in draw["sample_E_expressiveness"]:
        try:
            results.append(run_workload(name, make, device))
        except Exception as exc:  # noqa: BLE001 - a failure is a result
            results.append({"workload": name, "terminal_status": "error",
                            "exception": type(exc).__name__, "detail": str(exc)[:300]})

    admitted = [r for r in results if r["terminal_status"] == "admitted"]
    record = {"schema": "djinn-phase-b-holdout-v1",
              "rule": "experiments/djinn_phase_b_selection_rule_v1.md",
              "draw": "artifacts/asplos/phase_b_draw_20260817",
              "device": str(device), "results": results,
              "admitted": len(admitted), "of": len(results),
              "development_set_rtt": "2 admitted, 2 refused, 2 untestable of 6"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True))

    for r in results:
        print(f"{r['workload']:<38} {r['terminal_status']}")
        if r["terminal_status"] == "unsupported_contract":
            print(f"    outputs={r['outputs_match']} state={r['final_state_match']} "
                  f"alias={r['alias_match']} nograd={r['no_gradient_state']}")
            if r["final_state_detail"]:
                print(f"    {r['final_state_detail'][:130]}")
        elif r["terminal_status"] == "error":
            print(f"    {r['exception']}: {r['detail'][:130]}")
    print(f"\nholdout RTT admission: {len(admitted)} of {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
