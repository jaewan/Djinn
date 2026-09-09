"""Arm R adapter for `emformer_online_asr`.

Counted as Arm R marginal trusted code: `step`, `capture`, `restore`. `build` is
native workload construction, excluded in both arms; `declare` is in the separate
declaration bucket.

The beam is converted to plain nested lists on capture. `torch.load(weights_only=
True)` admits a closed type set, and a `NamedTuple` subclass from torchaudio is
not in it -- so the conversion is required by §4.1's decision to use the safe
decoder, not a stylistic choice. `state` is already a nested list of tensors and
is carried as is; `torch.save` preserves its alias partition in one call.
"""

from __future__ import annotations

import torch

from ray_transactional import step_identity
from workloads import BEAM_WIDTH, build_emformer


def build(device: torch.device):
    return build_emformer(device)


def step(live, inputs: dict) -> dict:
    with torch.no_grad():
        live.hypos, live.state = live.decoder.infer(
            inputs["features"], inputs["length"], BEAM_WIDTH,
            state=live.state, hypothesis=live.hypos)
    return {"tokens": [int(token) for token in live.hypos[0][0]]}


def capture(live) -> dict:
    return {
        "state": live.state,
        "hypos": [[[int(t) for t in h[0]], h[1], h[2], float(h[3])]
                  for h in live.hypos],
    }


def restore(live, state: dict) -> None:
    live.state = state["state"]
    live.hypos = [(h[0], h[1], h[2], h[3]) for h in state["hypos"]]


def declare(live) -> str:
    return step_identity(
        step, dependencies={"torch": torch.__version__}, binds=live.binds)


def step_digest(live) -> str:
    return declare(live)
