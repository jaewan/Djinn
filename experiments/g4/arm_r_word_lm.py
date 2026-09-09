"""Arm R adapter for `rnn_word_lm`: the workload-specific half of the baseline.

Counted as Arm R marginal trusted code (G4 v2 §3): `step`, `capture`, `restore`.
`build` is native workload construction and is excluded in both arms. `declare` is
a per-workload identity/bound declaration and is reported in the separate
declaration bucket, symmetrically with Arm D's `registry.register(...)` call --
neither is in the marginal figure, and both are reported.

`capture` deliberately returns **views**, not clones. An `nn.LSTM` holds its eight
parameters in one flat weight buffer, and cloning would give each its own storage
-- destroying the alias partition while leaving every value identical, so only the
alias axis of the oracle would catch it. `torch.save` copies the bytes out, so
returning views is both safe and what preserves the sharing. This is the same
trap the DQN adapter fell into once (v3 memo O1); the baseline is written to avoid
it because a baseline that fails row 1 is not a baseline.
"""

from __future__ import annotations

import torch

from ray_transactional import step_identity
from workloads import BPTT, CLIP, LR, build_word_lm


def build(device: torch.device):
    live = build_word_lm(device, warm_up=True)
    live.step = 1                      # the warm-up boundary is boundary 0
    return live


def step(live, inputs: dict) -> dict:
    index = live.step * BPTT
    length = min(BPTT, len(live.train_data) - 1 - index)
    data = live.train_data[index : index + length]
    target = live.train_data[index + 1 : index + 1 + length].reshape(-1)
    live.model.zero_grad()
    hidden = tuple(item.detach() for item in live.hidden)
    output, hidden = live.model(data, hidden)
    loss = live.criterion(output, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(live.model.parameters(), CLIP)
    with torch.no_grad():
        for parameter in live.model.parameters():
            parameter.add_(parameter.grad, alpha=-LR)
    live.hidden = hidden
    live.step += 1
    return {"loss": float(loss.detach())}


def capture(live) -> dict:
    return {
        "params": {name: p.detach() for name, p in live.model.named_parameters()},
        "hidden": [live.hidden[0].detach(), live.hidden[1].detach()],
        "step": live.step,
    }


def restore(live, state: dict) -> None:
    with torch.no_grad():
        for name, parameter in live.model.named_parameters():
            parameter.copy_(state["params"][name])
    live.hidden = (state["hidden"][0], state["hidden"][1])
    live.step = int(state["step"])


def declare(live) -> str:
    return step_identity(
        step, dependencies={"torch": torch.__version__}, binds=live.binds)


def step_digest(live) -> str:
    return declare(live)
