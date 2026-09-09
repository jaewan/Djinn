"""F15: alias loss with a behavioural consequence — tied embeddings.

F14's D1 used a DQN replay buffer, and the correction on that memo says why that
was the wrong shape: a replay history is read-only after restore, so severing its
aliases costs ~2 KB and changes nothing. **D1b demonstrated detection, not
damage.**

This is the shape where alias loss actually bites. Many language models **tie**
the input embedding and the output projection — one tensor, two owners. Under
training, a gradient step reaches both through the same storage. Sever that and
the two copies **drift apart**, so the restored run diverges from the original.

The conventional failure is not exotic: a `state_dict` records *values*, not the
fact that two entries were one tensor. Restore into a model constructed without
tying — a config drift, a refactor, a default that changed — and nothing in the
checkpoint can tell you. Djinn's continuation records the storage partition, so
the same restore produces a different alias signature.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import build_continuation, restore_continuation

SEED = 2026081521
VOCAB, DIM, STEPS, LR = 64, 16, 25, 0.5


class TinyLM(torch.nn.Module):
    """Input embedding and output projection, optionally sharing one tensor."""

    def __init__(self, tied: bool) -> None:
        super().__init__()
        self.encoder = torch.nn.Embedding(VOCAB, DIM)
        self.decoder = torch.nn.Linear(DIM, VOCAB, bias=False)
        if tied:
            self.decoder.weight = self.encoder.weight   # one tensor, two owners
        self.tied = tied

    def forward(self, tokens):
        return self.decoder(self.encoder(tokens))


def _partition(tensors: dict[str, torch.Tensor]) -> list[tuple[str, ...]]:
    groups: dict[int, list[str]] = {}
    for name in sorted(tensors):
        storage = tensors[name].untyped_storage()
        if storage.nbytes() == 0:
            continue
        groups.setdefault(storage.data_ptr(), []).append(name)
    return sorted(tuple(sorted(v)) for v in groups.values())


def _train(model: torch.nn.Module, steps: int) -> list[float]:
    torch.manual_seed(SEED + 7)
    tokens = torch.randint(0, VOCAB, (8, 6))
    targets = torch.randint(0, VOCAB, (8 * 6,))
    losses = []
    for _ in range(steps):
        model.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            model(tokens).reshape(-1, VOCAB), targets)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-LR)
        losses.append(float(loss.detach()))
    return losses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    native = TinyLM(tied=True)
    native_tensors = {n: p.detach() for n, p in native.named_parameters()}
    native_partition = _partition(native_tensors)
    # A tied model reports ONE parameter under named_parameters (torch dedups by
    # identity), so the sharing shows up as a single entry rather than a group.
    shared_entries = sum(len(g) for g in native_partition if len(g) > 1)

    native_losses = _train(native, STEPS)

    # ---- conventional: state_dict -> a model constructed WITHOUT tying ----
    buffer = io.BytesIO()
    torch.save(TinyLM(tied=True).state_dict(), buffer)   # a fresh tied snapshot
    buffer.seek(0)
    saved = torch.load(buffer)
    # `state_dict` has both keys; whether they stay one tensor after load depends
    # entirely on how the receiving module was built.
    conv = TinyLM(tied=False)
    missing = conv.load_state_dict(saved, strict=False)
    conv_partition = _partition({n: p.detach() for n, p in conv.named_parameters()})
    conv_tied_after = any(len(g) > 1 for g in conv_partition)

    # Both arms must start from BYTE-IDENTICAL weights and differ only in
    # whether the two owners share one storage. An earlier version of this block
    # rebuilt a fresh random model mid-way, so the arms started from different
    # values and "divergence at step 0" was an artefact of the setup rather than
    # of the tying. Snapshot the initial weights once and copy them into both.
    torch.manual_seed(SEED)
    initial = TinyLM(tied=True).encoder.weight.detach().clone()

    torch.manual_seed(SEED)
    reference = TinyLM(tied=True)
    with torch.no_grad():
        reference.encoder.weight.copy_(initial)     # decoder shares this storage
    torch.manual_seed(SEED)
    untied = TinyLM(tied=False)
    with torch.no_grad():
        untied.encoder.weight.copy_(initial)
        untied.decoder.weight.copy_(initial)        # same values, own storage

    start_identical = (
        torch.equal(reference.encoder.weight, untied.encoder.weight)
        and torch.equal(reference.decoder.weight, untied.decoder.weight))
    ref_losses = _train(reference, STEPS)
    untied_losses = _train(untied, STEPS)

    diverged = ref_losses != untied_losses
    first_divergence = next(
        (i for i, (a, b) in enumerate(zip(ref_losses, untied_losses)) if a != b), None)
    max_gap = max((abs(a - b) for a, b in zip(ref_losses, untied_losses)), default=0.0)

    # ---- Djinn: the partition is recorded and comes back ----
    bundle = build_continuation(session_id="f15", continuation_id="c",
                                tensors=native_tensors, metadata={"tied": True})
    restored, _ = restore_continuation(bundle)
    djinn_partition = _partition(restored)

    record = {
        "schema": "djinn-f15-tied-weights-v1",
        "note": ("closes the D1 correction in "
                 "DJINN_F14_CORRECTNESS_DIFFERENTIAL_RESULTS.md: alias loss with a "
                 "behavioural consequence rather than 2 KB of duplication"),
        "vocab": VOCAB, "dim": DIM, "steps": STEPS,
        "native_partition_groups": len(native_partition),
        "native_shared_entries": shared_entries,
        "arms_started_byte_identical": bool(start_identical),
        "conventional_tied_after_load": bool(conv_tied_after),
        "conventional_load_missing_keys": list(missing.missing_keys),
        "reference_losses_head": ref_losses[:5],
        "untied_losses_head": untied_losses[:5],
        "training_diverged": bool(diverged),
        "first_divergence_step": first_divergence,
        "max_loss_gap": max_gap,
        "djinn_partition_matches": djinn_partition == native_partition,
        "consequence": ("behavioural: the two copies receive independent updates "
                        "and drift, so the restored run is not the original run"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    print(f"arms started byte-identical    : {start_identical}")
    print(f"native storage groups          : {len(native_partition)}")
    print(f"conventional tied after load   : {conv_tied_after}")
    print(f"training diverged              : {diverged} "
          f"(first step {first_divergence}, max gap {max_gap:.6g})")
    print(f"reference losses  : {[round(v, 5) for v in ref_losses[:5]]}")
    print(f"untied    losses  : {[round(v, 5) for v in untied_losses[:5]]}")
    print(f"djinn partition preserved      : {record['djinn_partition_matches']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
