"""Phase B: enumerate candidates, apply the frozen criteria, and draw.

Implements the draw procedure in `experiments/djinn_phase_b_selection_rule_v1.md`,
which was committed **before** any candidate here was enumerated.

Nothing in this file evaluates a candidate against Djinn. The criteria are
properties of the workload itself — does it have a repeating boundary, does it
carry state across boundaries, can it be made deterministic, does it need one GPU
and no run-time network. Every rejection is recorded with its reason, because
`pyg_tgn` was excluded on determinism in the development set and that exclusion
turned out to be a finding rather than housekeeping.

Ordering is `sha256(workload_id + seed)` with the seed fixed in the frozen rule.
A hash of the name is reproducible, fixed in advance, and does not let me pick.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DRAW_SEED = "2026081521"

# The development set. Excluded by rule §3, and their variants by §5.4.
DEV_SET = {
    "pytorch-examples/word_language_model",
    "pytorch-tutorials/reinforcement_q_learning",
    "torchaudio/emformer_rnnt_streaming",
    "botorch/closed_loop_hartmann",
    "diffusers/sd15_ddim",
    "pyg/tgn",
}

# Enumerated from the checked-out upstream repositories. `verdict` is either
# "candidate" or a rejection reason keyed to the frozen criteria.
ENUMERATION: list[dict[str, Any]] = [
    # ---- pytorch/examples -------------------------------------------------
    {"id": "pytorch-examples/word_language_model", "verdict": "reject",
     "reason": "S3: development set"},
    {"id": "pytorch-examples/time_sequence_prediction", "verdict": "candidate",
     "note": "synthetic sine data generated in-repo; LSTM; boundary = optimizer "
             "step; state = model + LBFGS optimizer"},
    {"id": "pytorch-examples/regression", "verdict": "candidate",
     "note": "synthetic polynomial fit; boundary = step; state = model params"},
    {"id": "pytorch-examples/vae", "verdict": "candidate",
     "note": "MNIST, acquirable ahead of time; boundary = batch; state = model + "
             "Adam"},
    {"id": "pytorch-examples/mnist", "verdict": "candidate",
     "note": "MNIST; boundary = batch; state = model + Adadelta + LR scheduler"},
    {"id": "pytorch-examples/mnist_rnn", "verdict": "candidate",
     "note": "MNIST as a sequence; boundary = batch; recurrent state"},
    {"id": "pytorch-examples/dcgan", "verdict": "candidate",
     "note": "two models and two optimizers -- a structurally distinct state "
             "shape; dataset acquirable ahead of time"},
    {"id": "pytorch-examples/siamese_network", "verdict": "candidate",
     "note": "MNIST pairs; boundary = batch"},
    {"id": "pytorch-examples/reinforcement_learning", "verdict": "candidate",
     "note": "REINFORCE / actor-critic on CartPole. BORDERLINE under S5.4: same "
             "environment as the dev set's DQN, but a different algorithm with "
             "genuinely different state -- policy net and optimizer, no replay "
             "buffer, no target network. Included, and the borderline is recorded "
             "rather than resolved silently."},
    {"id": "pytorch-examples/mnist_forward_forward", "verdict": "candidate",
     "note": "layer-wise objective; unusual optimizer structure"},
    {"id": "pytorch-examples/gat", "verdict": "candidate",
     "note": "Cora; full-batch graph attention; boundary = epoch"},
    {"id": "pytorch-examples/gcn", "verdict": "candidate",
     "note": "Cora; full-batch; boundary = epoch"},
    {"id": "pytorch-examples/super_resolution", "verdict": "candidate",
     "note": "BSDS300, acquirable ahead of time; boundary = batch"},
    {"id": "pytorch-examples/fast_neural_style", "verdict": "reject",
     "reason": "S4.1: training needs the COCO train set (~13 GB) and a full pass "
               "exceeds the 30-minute budget"},
    {"id": "pytorch-examples/imagenet", "verdict": "reject",
     "reason": "S4.1: ImageNet is not available here and a run exceeds 30 minutes"},
    {"id": "pytorch-examples/mnist_hogwild", "verdict": "reject",
     "reason": "S5.3: multiprocess Hogwild is racy by construction and cannot be "
               "made deterministic under a fixed seed"},
    {"id": "pytorch-examples/distributed", "verdict": "reject",
     "reason": "S5.1: multi-process/multi-GPU by design"},
    {"id": "pytorch-examples/language_translation", "verdict": "reject",
     "reason": "S4.1: dataset acquisition plus training exceeds the budget"},
    {"id": "pytorch-examples/fx", "verdict": "reject",
     "reason": "S4.2/S4.3: graph-transform demos, no repeating boundary carrying "
               "state"},
    {"id": "pytorch-examples/cpp", "verdict": "reject",
     "reason": "S3: not a Python reference workload"},
    # ---- pytorch/tutorials -------------------------------------------------
    {"id": "pytorch-tutorials/reinforcement_q_learning", "verdict": "reject",
     "reason": "S3: development set"},
    {"id": "pytorch-tutorials/dqn_with_rnn", "verdict": "reject",
     "reason": "S5.4: a variant of the development set's DQN CartPole"},
    {"id": "pytorch-tutorials/char_rnn_classification", "verdict": "candidate",
     "note": "bundled name corpus; boundary = sample; recurrent state"},
    {"id": "pytorch-tutorials/char_rnn_generation", "verdict": "candidate",
     "note": "bundled corpus; boundary = sample; generation state"},
    {"id": "pytorch-tutorials/seq2seq_translation", "verdict": "candidate",
     "note": "encoder/decoder with attention; two models, two optimizers"},
    {"id": "pytorch-tutorials/reinforcement_ppo", "verdict": "candidate",
     "note": "TorchRL PPO; boundary = collection batch; state = policy, value "
             "net, optimizer, replay/collector state"},
    {"id": "pytorch-tutorials/mario_rl", "verdict": "reject",
     "reason": "S5.2: gym-super-mario-bros is not installed and the emulator ROM "
               "must be fetched at run time"},
    {"id": "pytorch-tutorials/ax_multiobjective_nas", "verdict": "reject",
     "reason": "S5.2: the Ax scheduler drives external trials"},
    # ---- pytorch_geometric --------------------------------------------------
    {"id": "pyg/tgn", "verdict": "reject", "reason": "S3: development set"},
    {"id": "pyg/gcn_cora", "verdict": "candidate",
     "note": "Planetoid Cora, acquirable ahead of time; boundary = epoch"},
    {"id": "pyg/gat_cora", "verdict": "candidate",
     "note": "Planetoid Cora; boundary = epoch"},
    {"id": "pyg/autoencoder", "verdict": "candidate",
     "note": "graph autoencoder; boundary = epoch; encoder state"},
    {"id": "pyg/graph_sage_unsup_ppi", "verdict": "candidate",
     "note": "neighbour sampling; sampler state across boundaries"},
    {"id": "pyg/cluster_gcn_reddit", "verdict": "reject",
     "reason": "S4.1: the Reddit dataset and a full run exceed the budget"},
    {"id": "pyg/dgcnn_segmentation", "verdict": "reject",
     "reason": "S4.1: ShapeNet acquisition plus training exceeds the budget"},
    # ---- botorch ------------------------------------------------------------
    {"id": "botorch/closed_loop_hartmann", "verdict": "reject",
     "reason": "S3: development set"},
    {"id": "botorch/multi_fidelity_bo", "verdict": "candidate",
     "note": "documented end-to-end example; boundary = BO iteration; state = "
             "observed X/Y and fidelity bookkeeping. BORDERLINE under S5.4: same "
             "library as the dev set but a different loop with different state; "
             "recorded rather than resolved silently."},
    # ---- diffusers ----------------------------------------------------------
    {"id": "diffusers/sd15_ddim", "verdict": "reject",
     "reason": "S3: development set"},
    {"id": "diffusers/train_text_to_image_lora", "verdict": "candidate",
     "note": "LoRA fine-tune; boundary = step; state = adapter params + optimizer "
             "while base weights stay frozen -- a distinct state shape"},
    {"id": "diffusers/train_unconditional", "verdict": "reject",
     "reason": "S4.1: a meaningful run exceeds the 30-minute budget"},
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for entry in ENUMERATION:
        assert entry["id"] not in DEV_SET or entry["verdict"] == "reject", entry["id"]

    candidates = [e for e in ENUMERATION if e["verdict"] == "candidate"]
    rejects = [e for e in ENUMERATION if e["verdict"] == "reject"]

    for entry in candidates:
        entry["order_key"] = hashlib.sha256(
            (entry["id"] + DRAW_SEED).encode()).hexdigest()
    ordered = sorted(candidates, key=lambda e: e["order_key"])

    sample_e = [e["id"] for e in ordered[:6]]

    # Sample V needs the screen's two inputs to exist at all: a measurable
    # per-session state size, and a duty cycle that can be stated. Every
    # candidate here is a training or iterative loop with per-session state, so
    # the ordering decides rather than a further filter -- recorded so that is
    # visible rather than assumed.
    sample_v = [e["id"] for e in ordered[:4]]

    record = {
        "schema": "djinn-phase-b-draw-v1",
        "rule": "experiments/djinn_phase_b_selection_rule_v1.md",
        "draw_seed": DRAW_SEED,
        "enumerated": len(ENUMERATION),
        "candidates": len(candidates),
        "rejected": len(rejects),
        "rejections": [{"id": e["id"], "reason": e["reason"]} for e in rejects],
        "ordering": [{"id": e["id"], "order_key": e["order_key"][:16]} for e in ordered],
        "sample_E_expressiveness": sample_e,
        "sample_V_value": sample_v,
        "borderlines_recorded": [
            e["id"] for e in candidates if "BORDERLINE" in e.get("note", "")],
        "note": ("nothing here was evaluated against Djinn; the criteria are "
                 "properties of the workload itself"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True))

    print(f"enumerated {len(ENUMERATION)}  candidates {len(candidates)}  "
          f"rejected {len(rejects)}")
    print("\nrejections:")
    for e in rejects:
        print(f"  {e['id']:<48} {e['reason']}")
    print("\nSample E (expressiveness, n=6):")
    for i, wid in enumerate(sample_e, 1):
        print(f"  {i}. {wid}")
    print("\nSample V (value, n=4):")
    for i, wid in enumerate(sample_v, 1):
        print(f"  {i}. {wid}")
    print(f"\nborderlines recorded: {record['borderlines_recorded']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
