"""F12 / `botorch_closed_loop`: same three tests as the DQN probe.

Implements `experiments/djinn_f12_remaining_rtt_v1.md` for BoTorch.

This workload turns out to be *simpler* to carry than DQN, which is worth stating
because the StateProgram refusal reason ("SciPy-backed acquisition optimization,
GP refitting, and QMC sampler state are Python control flow") reads as though it
were harder. The GP model and the sampler are **rebuilt from scratch every
iteration**, so neither is state; the only thing crossing a boundary is
`(train_x, train_y)`. RTT executes arbitrary Python, so the refitting and the
SciPy optimisation are not blockers at all.

T3 is the pre-registered uncertain one: the protocol recorded that the QMC
sampler's effect on the acquisition argmax might not separate the arms in ten
boundaries.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import (  # noqa: E402
    UnsupportedContinuationState,
    build_continuation,
    validate_continuation,
)

ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from botorch import fit_gpytorch_mll
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.input import Normalize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.test_functions import Hartmann
    from botorch.utils.sampling import draw_sobol_samples
    from gpytorch.mlls import ExactMarginalLogLikelihood

    device, dtype = torch.device("cuda:0"), torch.double

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def rng_snapshot():
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()}

    def rng_restore(s):
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        torch.cuda.set_rng_state_all(s["cuda"])

    seed_all(ACCEPTANCE_SEED)
    problem = Hartmann(dim=6, negate=True).to(device=device, dtype=dtype)
    bounds = torch.stack([torch.zeros(6, device=device, dtype=dtype),
                          torch.ones(6, device=device, dtype=dtype)])
    Q, NUM_RESTARTS, RAW_SAMPLES, MC_SAMPLES = 2, 2, 32, 64

    def observe(x):
        return problem(x).unsqueeze(-1)

    def iteration(train_x, train_y):
        model = SingleTaskGP(train_x, train_y,
                             input_transform=Normalize(d=train_x.shape[-1])).to(device)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acqf = qLogExpectedImprovement(
            model=model, best_f=train_y.max(),
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES])),
        )
        candidates, _ = optimize_acqf(
            acq_function=acqf, bounds=bounds, q=Q, num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES, options={"batch_limit": 5, "maxiter": 20},
        )
        new_x = candidates.detach()
        return torch.cat([train_x, new_x]), torch.cat([train_y, observe(new_x)])

    train_x = draw_sobol_samples(bounds=bounds, n=8, q=1).squeeze(1)
    train_y = observe(train_x)
    train_x, train_y = iteration(train_x, train_y)  # warm-up, discarded

    record: dict[str, Any] = {
        "schema": "djinn-f12-botorch-rtt-probe-v1",
        "protocol": "experiments/djinn_f12_remaining_rtt_v1.md",
        "workload": "botorch_closed_loop",
        "seed": ACCEPTANCE_SEED, "boundaries": N_BOUNDARIES,
    }

    # ---------------------------------------------------------------- T1
    # The whole inter-boundary state. The GP and the sampler are rebuilt every
    # iteration, so they are not state and are not carried.
    try:
        bundle = build_continuation(
            session_id="botorch", continuation_id="c",
            tensors={"train_x": train_x.detach(), "train_y": train_y.detach()},
            metadata={"boundary": 1, "q": Q, "num_restarts": NUM_RESTARTS,
                      "raw_samples": RAW_SAMPLES, "mc_samples": MC_SAMPLES},
        )
        validate_continuation(bundle)
        t1 = {"status": "expressible", "charged_bytes": bundle.charged_bytes,
              "tensor_count": len(bundle.tensors),
              "storage_count": len(bundle.storages),
              "note": "GP model and QMC sampler are rebuilt per iteration, so "
                      "neither is inter-boundary state"}
    except Exception as exc:  # noqa: BLE001 - any failure is a finding
        t1 = {"status": "REFUSED", "exception": type(exc).__name__,
              "detail": str(exc)[:400]}
    record["T1_expressibility"] = t1

    # ---------------------------------------------------------------- T2
    t2: dict[str, Any] = {}
    declared = build_continuation(
        session_id="botorch", continuation_id="c",
        tensors={"x": torch.zeros(4, device=device, dtype=dtype)},
        metadata={"k": 1}, generators_consumed=["torch_cpu"],
    )
    t2["build_records_declaration"] = list(declared.generators_consumed)
    try:
        validate_continuation(declared)
        t2["bundle_site"] = "NOT REFUSED"
    except UnsupportedContinuationState as exc:
        t2["bundle_site"] = f"refused: {exc}"
    record["T2_refusal"] = t2

    # ---------------------------------------------------------------- T3
    snap_x, snap_y = train_x.detach().clone(), train_y.detach().clone()
    snap_rng = rng_snapshot()

    native = []
    x, y = train_x, train_y
    for _ in range(N_BOUNDARIES):
        x, y = iteration(x, y)
        native.append(float(y.max()))

    def replay(restore_rng: bool):
        if restore_rng:
            rng_restore(snap_rng)
        rx, ry = snap_x.clone(), snap_y.clone()
        out = []
        for _ in range(N_BOUNDARIES):
            rx, ry = iteration(rx, ry)
            out.append(float(ry.max()))
        return out

    with_rng = replay(True)
    without_rng = replay(False)
    t3 = {
        "native_best_f": native,
        "restore_with_rng": with_rng,
        "restore_without_rng": without_rng,
        "control_reproduces": with_rng == native,
        "diverges_without_rng": without_rng != native,
        "first_divergence_index": next(
            (i for i, (a, b) in enumerate(zip(native, without_rng)) if a != b), None),
        "max_abs_deviation_without_rng": max(
            (abs(a - b) for a, b in zip(native, without_rng)), default=0.0),
    }
    record["T3_rng_load_bearing"] = t3

    if t1.get("status") != "expressible":
        verdict = f"refused: {t1.get('detail','unknown')[:80]}"
    elif not t3["control_reproduces"]:
        verdict = "inconclusive: the RNG-restored control did not reproduce"
    elif t3["diverges_without_rng"]:
        verdict = "refused: rng_not_carried"
    else:
        verdict = "refused: rng_not_carried (OVER-STRICT)"
    record["verdict"] = verdict

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"T1 expressibility : {t1.get('status')}")
    if t1.get("status") == "expressible":
        print(f"   {t1['charged_bytes']} bytes, {t1['tensor_count']} tensors, "
              f"{t1['storage_count']} storages")
    print(f"T2 bundle refusal : {t2['bundle_site'][:90]}")
    print(f"T3 control reproduces : {t3['control_reproduces']}")
    print(f"T3 diverges w/o RNG   : {t3['diverges_without_rng']} "
          f"(first at {t3['first_divergence_index']}, "
          f"max dev {t3['max_abs_deviation_without_rng']:.6g})")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
