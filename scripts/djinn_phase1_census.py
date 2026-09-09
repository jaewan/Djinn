"""Phase 1 application census: the record, and the mechanical kill-criterion scorer.

Protocol: `experiments/djinn_phase1_census_v1.md`, frozen before any candidate was
selected. This file holds the census **data** and applies §9's thresholds without
interpretation. It is a census, not an experiment that shows Djinn wins.

Every decision-relevant field carries an evidence grade, and §6's rule is enforced in
code rather than in prose: **a kill criterion is decided only on `M` or `R` evidence.**
A criterion whose deciding fields are `D`, `I` or absent is reported `indeterminate`
with the missing evidence named, and an indeterminate criterion does **not** rescue
the thesis -- it withholds a verdict.

Grades: `M` measured here under seal, `R` read from upstream source at the pinned
revision, `D` upstream documentation only, `I` inferred by the author (not evidence),
`-` absent.

The three prior development workloads are present as `prior=True` reference rows and
are excluded from every count a kill criterion reads, per §4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Planning constants, from the review via DJINN_PARKING_VALUE_SCREEN.md §8/§9.
B_BYTES_PER_S = 5.27e9
U = 0.5
F = 0.25
M_GIB = 44.5

SOURCES = {
    "examples": ("pytorch/examples", "acc295dc7b90714f1bf47f06004fc19a7fe235c4"),
    "tutorials": ("pytorch/tutorials", "4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531"),
    "botorch": ("pytorch/botorch", "db15bbc49e347bdf226a3f47db8c6d3a8506934d"),
    "pyg": ("pyg-team/pytorch_geometric", "cc678a392255a1467872f54582724b8dce434603"),
    "diffusers": ("huggingface/diffusers", "7685bffe89041496c2c0ae07ea933df1c80d1f43"),
    "audio": ("pytorch/audio", "2.8.0 (installed wheel)"),
}


def g(value: Any, grade: str, source: str) -> dict:
    """One graded field."""
    assert grade in {"M", "R", "D", "I", "-"}, grade
    return {"value": value, "evidence": grade, "source": source}


CANDIDATES: list[dict] = [
    # ---------------------------------------------------------------- S2
    {
        "id": "imagenet_resnet_training",
        "stratum": "S2",
        "repo": SOURCES["examples"][0], "revision": SOURCES["examples"][1],
        "path": "imagenet/main.py",
        "natural_boundary": g("epoch", "R", "for epoch in range(args.start_epoch, args.epochs)"),
        "consequential_state": g("model parameters, SGD momentum buffers, scheduler, epoch counter, best_acc1",
                                 "R", "save_checkpoint({'epoch','state_dict','best_acc1','optimizer','scheduler'})"),
        "tensor_bytes": g("~89 MB for resnet18 fp32 (11.7M params + equal-size momentum)",
                          "R", "arithmetic over the declared architecture; not measured"),
        "alias_structure": g(None, "-", "not inspected; no sharing implied by the code"),
        "non_tensor_state": g("epoch, best_acc1, argparse config", "R", "checkpoint dict"),
        "rng_use": g(True, "R", "random.seed / torch.manual_seed; nondeterminism warned about in --seed help"),
        "external_effects": g("writes checkpoint files, prints", "R", "save_checkpoint"),
        "native_persistence": g("torch.save/torch.load checkpoint with --resume", "R", "lines 210-224, save_checkpoint"),
        "current_actor_checkpoint_serving_use": g("ordinary file checkpointing; torch.distributed for multi-GPU",
                                                  "R", "main_worker / DistributedDataParallel"),
        "wait_distribution": g(None, "-", "no wait: training runs to completion"),
        "mutation_frequency": g("every minibatch", "R", "train()"),
        "live_actor_suffices": g(True, "R", "state never leaves the process between boundaries; resume is a file"),
        "untrusted_exchange_required": g(False, "R", "single-tenant training script"),
        "multi_state_atomicity_required": g(False, "R", "one checkpoint file, written whole"),
        "relocation_or_worker_loss_recovery_required": g(True, "R", "--resume exists precisely for worker loss"),
        "lifecycle_requirement_real": g(True, "R", "resume-after-failure is the documented purpose of --resume"),
        "state_owned_elsewhere": g(True, "R", "ordinary torch.save checkpoint tooling already owns it"),
        "strongest_practical_baseline": g("torch.save checkpoint + --resume, already in the upstream code",
                                          "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "no Djinn adapter exists for it and none was written"),
    },
    {
        "id": "time_sequence_prediction_lstm",
        "stratum": "S2",
        "repo": SOURCES["examples"][0], "revision": SOURCES["examples"][1],
        "path": "time_sequence_prediction/train.py",
        "natural_boundary": g("LBFGS optimisation step (15 outer iterations)", "R", "for i in range(opt.steps)"),
        "consequential_state": g("LSTMCell parameters, LBFGS history", "R", "seq.parameters(), optim.LBFGS"),
        "tensor_bytes": g("<1 MB (two LSTMCells, hidden 51)", "R", "arithmetic over the declared architecture"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("iteration index", "R", "loop variable only"),
        "rng_use": g(True, "R", "np.random.seed(0); torch.manual_seed(0)"),
        "external_effects": g("writes predict%d.pdf", "R", "plt.savefig"),
        "native_persistence": g("none", "R", "no torch.save anywhere in the file"),
        "current_actor_checkpoint_serving_use": g("none", "R", "single process, no framework"),
        "wait_distribution": g(None, "-", "no wait"),
        "mutation_frequency": g("every LBFGS closure evaluation", "R", "optimizer.step(closure)"),
        "live_actor_suffices": g(True, "R", "runs to completion in one process; nothing crosses a boundary"),
        "untrusted_exchange_required": g(False, "R", "single-tenant demo"),
        "multi_state_atomicity_required": g(False, "R", "no publication point"),
        "relocation_or_worker_loss_recovery_required": g(False, "R", "no resume path, and none needed at this scale"),
        "lifecycle_requirement_real": g(False, "R", "the upstream author added no persistence at all"),
        "state_owned_elsewhere": g(False, "R", "nothing owns it because nothing needs to"),
        "strongest_practical_baseline": g("none required", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "no adapter written"),
    },
    {
        "id": "mnist_hogwild_shared_memory",
        "stratum": "S2",
        "repo": SOURCES["examples"][0], "revision": SOURCES["examples"][1],
        "path": "mnist_hogwild/main.py",
        "natural_boundary": g("epoch, per worker process", "R", "mp.Process(target=train, ...)"),
        "consequential_state": g("model parameters in POSIX shared memory across processes",
                                 "R", "model.share_memory()"),
        "tensor_bytes": g("~5 MB (small convnet)", "R", "arithmetic over the declared architecture"),
        "alias_structure": g("all workers alias ONE parameter storage set by construction",
                             "R", "model.share_memory() is the whole point of the example"),
        "non_tensor_state": g("per-process epoch", "R", "train(rank, args, model, ...)"),
        "rng_use": g(True, "R", "torch.manual_seed(args.seed)"),
        "external_effects": g("writes MNIST_hogwild.pt", "R", "torch.save at exit"),
        "native_persistence": g("torch.save(state_dict) at the end only", "R", "line 102"),
        "current_actor_checkpoint_serving_use": g("torch.multiprocessing; OS shared memory owns the sharing",
                                                  "R", "share_memory + mp.Process"),
        "wait_distribution": g(None, "-", "no wait"),
        "mutation_frequency": g("every minibatch, concurrently from every worker", "R", "train loop"),
        "live_actor_suffices": g(True, "R", "the OS already provides cross-process shared mutable tensor state"),
        "untrusted_exchange_required": g(False, "R", "one trust domain by construction"),
        "multi_state_atomicity_required": g(False, "R", "Hogwild deliberately has NO atomicity requirement"),
        "relocation_or_worker_loss_recovery_required": g(False, "R", "no resume path; workers are fungible"),
        "lifecycle_requirement_real": g(False, "R", "no relocation, replay or provenance requirement in the code"),
        "state_owned_elsewhere": g(True, "R", "OS shared memory owns the aliased state"),
        "strongest_practical_baseline": g("torch.multiprocessing shared memory, already upstream", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "no adapter written"),
    },
    # ---------------------------------------------------------------- S3
    {
        "id": "actor_critic_cartpole",
        "stratum": "S3",
        "repo": SOURCES["examples"][0], "revision": SOURCES["examples"][1],
        "path": "reinforcement_learning/actor_critic.py",
        "natural_boundary": g("episode", "R", "for i_episode in count(1)"),
        "consequential_state": g("policy/value parameters, Adam moments, saved_actions and rewards lists",
                                 "R", "model.saved_actions, model.rewards"),
        "tensor_bytes": g("<1 MB", "R", "arithmetic over the declared architecture"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("running_reward, episode counter, Python lists of log-probs", "R", "main()"),
        "rng_use": g(True, "R", "m.sample() draws the action; torch.manual_seed(args.seed)"),
        "external_effects": g("env.step drives a simulator", "R", "gym env"),
        "native_persistence": g("none", "R", "no torch.save anywhere in the file"),
        "current_actor_checkpoint_serving_use": g("none", "R", "single process"),
        "wait_distribution": g(None, "-", "no wait; the simulator is in-process"),
        "mutation_frequency": g("every episode", "R", "finish_episode()"),
        "live_actor_suffices": g(True, "R", "nothing crosses a process boundary"),
        "untrusted_exchange_required": g(False, "R", "single-tenant"),
        "multi_state_atomicity_required": g(False, "R", "no publication point"),
        "relocation_or_worker_loss_recovery_required": g(False, "R", "no resume path"),
        "lifecycle_requirement_real": g(False, "R", "no persistence, relocation or provenance in the code"),
        "state_owned_elsewhere": g(False, "R", "nothing owns it"),
        "strongest_practical_baseline": g("none required", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-",
                                          "INELIGIBLE for Djinn's frozen contract regardless: it samples, and "
                                          "DJINN_CONTINUATION_API_FROZEN_V1.md §4.2 excludes sampling transitions"),
    },
    {
        "id": "mario_ddqn_replay",
        "stratum": "S3",
        "repo": SOURCES["tutorials"][0], "revision": SOURCES["tutorials"][1],
        "path": "intermediate_source/mario_rl_tutorial.py",
        "natural_boundary": g("episode", "R", "for e in range(episodes)"),
        "consequential_state": g("online/target net parameters, Adam moments, exploration_rate, curr_step, "
                                 "and a 100k-transition replay buffer",
                                 "R", "TensorDictReplayBuffer(storage=LazyMemmapStorage(100000))"),
        "tensor_bytes": g("replay buffer dominates and is MEMORY-MAPPED TO DISK by torchrl, not resident",
                          "R", "LazyMemmapStorage(100000, device=cpu)"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("exploration_rate, curr_step, save counter", "R", "MarioNet save()"),
        "rng_use": g(True, "R", "np.random.rand() gates exploration; buffer sampling"),
        "external_effects": g("emulator steps, writes .chkpt files", "R", "save()"),
        "native_persistence": g("torch.save({'model', 'exploration_rate'}) every save_every steps; "
                                "the replay buffer is separately disk-backed by torchrl",
                                "R", "save(); LazyMemmapStorage"),
        "current_actor_checkpoint_serving_use": g("torchrl owns the replay buffer, including its disk backing",
                                                  "R", "torchrl.data imports"),
        "wait_distribution": g(None, "-", "no wait; emulator is in-process"),
        "mutation_frequency": g("every environment step", "R", "cache() per step"),
        "live_actor_suffices": g(True, "R", "state is process-local plus a torchrl-managed memmap"),
        "untrusted_exchange_required": g(False, "R", "single-tenant tutorial"),
        "multi_state_atomicity_required": g(False, "R", "net and buffer are checkpointed independently upstream"),
        "relocation_or_worker_loss_recovery_required": g(True, "R", "save()/load path exists for long runs"),
        "lifecycle_requirement_real": g(True, "R", "periodic checkpointing is in the upstream code"),
        "state_owned_elsewhere": g(True, "R", "torchrl owns the large mutable tensor state"),
        "strongest_practical_baseline": g("torchrl replay buffer + torch.save checkpoint, already upstream",
                                          "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "samples; ineligible for the frozen contract"),
    },
    {
        "id": "ppo_inverted_pendulum",
        "stratum": "S3",
        "repo": SOURCES["tutorials"][0], "revision": SOURCES["tutorials"][1],
        "path": "intermediate_source/reinforcement_ppo.py",
        "natural_boundary": g("collector batch", "R", "for i, tensordict_data in enumerate(collector)"),
        "consequential_state": g("policy and value parameters, Adam moments, scheduler", "R", "loss_module, optim"),
        "tensor_bytes": g("<10 MB (small MLPs)", "R", "arithmetic over the declared architecture"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("collector position, logs", "R", "collector loop"),
        "rng_use": g(True, "R", "ProbabilisticActor samples; SamplerWithoutReplacement"),
        "external_effects": g("simulator steps", "R", "GymEnv"),
        "native_persistence": g("none in the tutorial", "R", "no torch.save"),
        "current_actor_checkpoint_serving_use": g("torchrl collectors and replay buffer", "R", "torchrl imports"),
        "wait_distribution": g(None, "-", "no wait"),
        "mutation_frequency": g("every sub-batch", "R", "inner loop"),
        "live_actor_suffices": g(True, "R", "the replay buffer is per-batch and does not cross the boundary"),
        "untrusted_exchange_required": g(False, "R", "single-tenant"),
        "multi_state_atomicity_required": g(False, "R", "no publication point"),
        "relocation_or_worker_loss_recovery_required": g(False, "R", "no resume path"),
        "lifecycle_requirement_real": g(False, "R", "no persistence in the tutorial"),
        "state_owned_elsewhere": g(True, "R", "torchrl owns the buffer; the buffer is intra-boundary anyway"),
        "strongest_practical_baseline": g("torchrl, already upstream", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "samples; ineligible for the frozen contract"),
    },
    # ---------------------------------------------------------------- S4
    {
        "id": "dreambooth_personalisation",
        "stratum": "S4",
        "repo": SOURCES["diffusers"][0], "revision": SOURCES["diffusers"][1],
        "path": "examples/dreambooth/train_dreambooth.py",
        "natural_boundary": g("checkpointing_steps global step", "R", "--checkpointing_steps"),
        "consequential_state": g("UNet and text-encoder parameters, optimizer, LR scheduler, GradScaler, "
                                 "dataloader sampler position, step counter, and ALL RNG generators",
                                 "R", "accelerator.save_state; accelerate/checkpointing.py save_accelerator_state"),
        "tensor_bytes": g("~3.4 GB for SD-1.5 UNet+TE fp32 plus AdamW moments; unmeasured here",
                          "R", "arithmetic over the pipeline; not measured"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("global_step, sampler state, argparse config, RNG states", "R", "save_accelerator_state"),
        "rng_use": g(True, "R", "diffusion noise sampling; accelerate persists random/np/torch/cuda RNG"),
        "external_effects": g("writes checkpoints, optionally pushes to the Hub", "R", "push_to_hub"),
        "native_persistence": g("accelerate save_state/load_state with --resume_from_checkpoint, plus custom "
                                "save/load hooks; persists optimizer, scheduler, sampler AND RNG",
                                "R", "accelerate 1.14.0 checkpointing.py lines 156-176, 294-299"),
        "current_actor_checkpoint_serving_use": g("HuggingFace Accelerate owns the whole training lifecycle",
                                                  "R", "accelerator.register_save_state_pre_hook"),
        "wait_distribution": g(None, "-", "training runs continuously; no application wait"),
        "mutation_frequency": g("every step", "R", "training loop"),
        "live_actor_suffices": g(True, "R", "Accelerate already resumes a full training state in one process"),
        "untrusted_exchange_required": g(False, "R", "the tenant supplies its own images and weights"),
        "multi_state_atomicity_required": g(True, "R", "several files must agree; Accelerate writes a directory "
                                                       "per checkpoint and resumes from it as a unit"),
        "relocation_or_worker_loss_recovery_required": g(True, "R", "--resume_from_checkpoint exists for it"),
        "lifecycle_requirement_real": g(True, "R", "checkpoint/resume is a documented, used feature"),
        "state_owned_elsewhere": g(True, "R", "Accelerate owns it, INCLUDING the RNG state Djinn's contract refuses"),
        "strongest_practical_baseline": g("accelerate save_state/load_state, already upstream", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "samples; ineligible for the frozen contract"),
    },
    # ---------------------------------------------------------------- S5
    {
        "id": "botorch_closed_loop_bo",
        "stratum": "S5",
        "repo": SOURCES["botorch"][0], "revision": SOURCES["botorch"][1],
        "path": "botorch/optim/optimize.py + the canonical closed-loop BO pattern",
        "natural_boundary": g("one BO iteration: propose, evaluate externally, refit",
                              "R", "optimize_acqf then model refit on augmented (X, Y)"),
        "consequential_state": g("observed design matrix X and observations Y, GP hyperparameters, "
                                 "and the fitted model state",
                                 "R", "SingleTaskGP(train_X, train_Y) refit each iteration"),
        "tensor_bytes": g("kilobytes to megabytes: X and Y grow by one batch per iteration",
                          "R", "shapes are (n, d) and (n, m)"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("iteration index, acquisition configuration", "R", "loop"),
        "rng_use": g(True, "R", "quasi-MC samplers (SobolQMCNormalSampler) and random restarts in optimize_acqf"),
        "external_effects": g("THE EVALUATION ITSELF is external and may be a physical experiment",
                              "R", "closed-loop BO is defined by an external objective"),
        "native_persistence": g("none in the library; the state is a small tensor pair the caller holds",
                                "R", "no torch.save in the model modules"),
        "current_actor_checkpoint_serving_use": g("Ax (the recommended front end) owns experiment state and storage",
                                                  "D", "botorch docs/botorch_and_ax.md names Ax as the managed layer"),
        "wait_distribution": g("PLAUSIBLY LONG -- hours to weeks when the objective is a physical experiment -- "
                               "but no distribution is documented in the corpus",
                               "D", "closed-loop BO literature; no trace in the repository"),
        "mutation_frequency": g("once per BO iteration", "R", "loop"),
        "live_actor_suffices": g(False, "R", "the wait is unbounded and external, so holding a live process across "
                                             "it is exactly what one would not want -- the one candidate where "
                                             "this is false"),
        "untrusted_exchange_required": g(False, "R", "the experimenter owns both ends"),
        "multi_state_atomicity_required": g(False, "R", "X and Y are appended together by the caller"),
        "relocation_or_worker_loss_recovery_required": g(True, "D", "a week-long campaign cannot hold a process; "
                                                                   "Ax persists experiments for this reason"),
        "lifecycle_requirement_real": g(True, "D", "Ax's storage layer exists precisely for campaign durability"),
        "state_owned_elsewhere": g(True, "D", "Ax owns experiment persistence; and the state is KILOBYTES, so "
                                              "a JSON or SQL row is the natural mechanism, not a tensor ABI"),
        "strongest_practical_baseline": g("Ax experiment storage, or a database row: the state is tiny",
                                          "D", "botorch_and_ax.md"),
        "declaration_burden_estimable": g(False, "-", "no adapter written; samples via QMC in any case"),
    },
    {
        "id": "ogbn_graph_training",
        "stratum": "S5",
        "repo": SOURCES["pyg"][0], "revision": SOURCES["pyg"][1],
        "path": "examples/ogbn_train.py",
        "natural_boundary": g("epoch", "R", "for epoch in range(1, num_epochs + 1)"),
        "consequential_state": g("GNN parameters, Adam moments", "R", "optimizer = torch.optim.Adam"),
        "tensor_bytes": g("tens of MB for the model; the graph itself is immutable input, not mutable state",
                          "R", "NeighborLoader over a fixed dataset"),
        "alias_structure": g(None, "-", "not inspected"),
        "non_tensor_state": g("epoch, loader position", "R", "loop"),
        "rng_use": g(True, "R", "NeighborLoader samples neighbourhoods"),
        "external_effects": g("prints, optional logging", "R", "loop"),
        "native_persistence": g("none in the example", "R", "no torch.save"),
        "current_actor_checkpoint_serving_use": g("none in the example; PyG provides distributed loaders",
                                                  "R", "examples/distributed exists separately"),
        "wait_distribution": g(None, "-", "no wait"),
        "mutation_frequency": g("every minibatch", "R", "train()"),
        "live_actor_suffices": g(True, "R", "single process, immutable graph input"),
        "untrusted_exchange_required": g(False, "R", "single-tenant"),
        "multi_state_atomicity_required": g(False, "R", "no publication point"),
        "relocation_or_worker_loss_recovery_required": g(False, "R", "no resume path in the example"),
        "lifecycle_requirement_real": g(False, "R", "no persistence in the example"),
        "state_owned_elsewhere": g(False, "R", "nothing owns it because nothing needs to"),
        "strongest_practical_baseline": g("torch.save checkpoint if it were needed", "R", "upstream"),
        "declaration_burden_estimable": g(False, "-", "no adapter written"),
    },
]

# Strata with no canonical reference implementation in ANY admitted corpus. This is a
# census finding, not an omission: the selection rule asks for the implementation the
# corpus's own documentation names, and for these two there is none.
EMPTY_STRATA = {
    "S6": "multimodal or tool-using agents with learned non-token state -- no canonical "
          "reference implementation found in any admitted corpus at its pinned revision",
    "S7": "recurrent world-model or robotics -- the named candidates (dreamerv3, "
          "habitat-lab) are outside the local corpora and outside PyTorch's own "
          "reference sets; no R-grade evidence was obtainable in this pass",
}

# Prior development workloads, retained as reference rows and excluded from all counts.
PRIOR = [
    {"id": "rnn_word_lm", "stratum": "S2", "prior": True,
     "tensor_bytes": g("56,014,712 B measured", "M",
                       "artifacts/asplos/g4_ray_substitution_v3_20260817_4c71563"),
     "alias_structure": g("6 storage groups, 1 shared (LSTM flat weight), 13 tensors", "M", "same"),
     "note": "selected during development for contract properties; not census population"},
    {"id": "emformer_online_asr", "stratum": "S1", "prior": True,
     "tensor_bytes": g("5,480,528 B measured", "M",
                       "artifacts/asplos/g4_ray_substitution_v3_20260817_4c71563"),
     "alias_structure": g("126 storage groups, 3 shared, 150 tensors", "M", "same"),
     "note": "the canonical streaming-ASR reference in pytorch/audio IS this workload, so "
             "stratum S1 cannot be represented by a non-prior candidate under the frozen "
             "selection rule"},
    {"id": "dqn_cartpole", "stratum": "S3", "prior": True,
     "tensor_bytes": g(None, "-", "not re-measured"),
     "alias_structure": g(None, "-", "not re-measured"),
     "note": "ineligible for the frozen contract a priori: it samples"},
]

DECIDABLE = {"M", "R"}


def _fraction(field: str, want: bool) -> dict:
    """Fraction of decidable candidates whose `field` equals `want`."""
    decidable = [c for c in CANDIDATES if c[field]["evidence"] in DECIDABLE]
    hits = [c["id"] for c in decidable if c[field]["value"] is want]
    weak = [f"{c['id']}({c[field]['evidence']})" for c in CANDIDATES
            if c[field]["evidence"] not in DECIDABLE]
    return {"decidable": len(decidable), "of": len(CANDIDATES),
            "hits": hits, "fraction": (len(hits) / len(decidable)) if decidable else None,
            "not_decidable": weak}


def score() -> dict:
    strata = sorted({c["stratum"] for c in CANDIDATES})
    results: dict[str, Any] = {}

    results["K1_too_few"] = {
        "threshold": "fewer than 8 candidates or fewer than 4 strata",
        "candidates": len(CANDIDATES), "strata": strata,
        "empty_strata": EMPTY_STRATA,
        "fires": len(CANDIDATES) < 8 or len(strata) < 4,
        "evidence": "R",
    }

    actor = _fraction("live_actor_suffices", True)
    results["K2_live_actor_suffices"] = {
        "threshold": "> 50% of candidates", **actor,
        "fires": bool(actor["fraction"] is not None and actor["fraction"] > 0.5),
        "evidence": "R",
    }

    owned = _fraction("state_owned_elsewhere", True)
    results["K3_state_owned_elsewhere"] = {
        "threshold": "> 50% of candidates", **owned,
        "fires": bool(owned["fraction"] is not None and owned["fraction"] > 0.5),
        "evidence": "R",
    }

    # K4: the parking screen. Per protocol §7-B and PARKING_VALUE_SCREEN §9, the screen
    # needs a JOINT DISTRIBUTION over a session population. Check whether the census
    # obtained the wait distributions it would require.
    waits = [c for c in CANDIDATES if c["wait_distribution"]["evidence"] in DECIDABLE
             and c["wait_distribution"]["value"] is not None]
    results["K4_parking_screen"] = {
        "threshold": ("T_eff >= 2*sum(S_i)/(u*B), or the joint distribution cannot be "
                      "obtained"),
        "constants": {"B_bytes_per_s": B_BYTES_PER_S, "u": U, "f": F, "M_GiB": M_GIB},
        "candidates_with_decidable_wait_distribution": [c["id"] for c in waits],
        "joint_distribution_obtainable": bool(waits),
        "fires": not bool(waits),
        "why": ("no candidate in the census has an M- or R-grade wait distribution. "
                "One candidate (botorch closed-loop BO) has a PLAUSIBLY long wait, "
                "graded D from the literature, with no trace in any corpus. The screen "
                "requires the joint distribution of state size, wait, duty cycle, "
                "burstiness, direction and predictability over a session population; "
                "source code cannot supply it."),
        "missing_evidence": ("deployment traces or operator telemetry giving, per "
                            "session: state bytes, wait duration, duty cycle, resume "
                            "synchronisation, transfer direction, next-use predictability"),
        "inequality_evaluated": False,
        "fires_on": ("the frozen alternative clause of K4 -- 'or the joint distribution "
                     "needed to evaluate it cannot be obtained' -- NOT on the inequality, "
                     "which remains unevaluated. The meta-observation that no corpus "
                     "carries wait distributions is itself R-grade: it was checked per "
                     "candidate."),
        "evidence": "R (absence of wait-distribution evidence, verified per candidate)",
    }

    need = _fraction("lifecycle_requirement_real", True)
    results["K5_lifecycle_need_not_real"] = {
        "threshold": "< 25% of candidates", **need,
        "fires": bool(need["fraction"] is not None and need["fraction"] < 0.25),
        "evidence": "R",
    }

    estimable = [c["id"] for c in CANDIDATES if c["declaration_burden_estimable"]["value"]]
    results["K6_declarations_comparable"] = {
        "threshold": "baseline <= 1.25x Djinn where both are estimable",
        "estimable_candidates": estimable,
        "fires": False,
        "indeterminate": not estimable,
        "why": ("no census candidate has a Djinn adapter, so the comparison is not "
                "estimable on any of them without writing one -- which the protocol "
                "forbids (candidates are not adapted to Djinn). The only comparable "
                "data remain G4's two workloads, where the marginal-code condition "
                "was defeated."),
        "evidence": "-",
    }

    untrusted = _fraction("untrusted_exchange_required", True)
    results["K7_untrusted_exchange_self_created"] = {
        "threshold": "the only aliased untrusted exchange found is one Djinn introduces",
        **untrusted,
        "fires": bool(untrusted["fraction"] == 0.0),
        "why": ("not one census candidate requires aliased tensor state to cross a "
                "trust boundary. Every candidate is single-tenant or tenant-owned at "
                "both ends."),
        "evidence": "R",
    }

    results["K8_no_owner"] = {
        "threshold": "no coherent user community or deployment owner can be named",
        "fires": False,
        "indeterminate": True,
        "why": ("a source-code census cannot decide this. Individual strata plainly "
                "have owners (ASR vendors, diffusion-tuning services, BO practitioners); "
                "what the census could not find is an owner for the POPULATION as "
                "defined -- applications wanting one contract for pause/resume, "
                "relocation, retry and provenance of non-KV tensor state. Absence of a "
                "named owner in this record is not evidence of absence, and it does not "
                "rescue the thesis either."),
        "missing_evidence": "operator interviews or deployment surveys",
        "evidence": "I",
    }
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = score()
    fired = [k for k, v in results.items() if v.get("fires")]
    indeterminate = [k for k, v in results.items() if v.get("indeterminate")]

    record = {
        "schema": "djinn-phase1-census-v1",
        "protocol": "experiments/djinn_phase1_census_v1.md",
        "sources": {k: {"repo": v[0], "revision": v[1]} for k, v in SOURCES.items()},
        "candidates": CANDIDATES,
        "prior_reference_rows_excluded_from_counts": PRIOR,
        "empty_strata": EMPTY_STRATA,
        "kill_criteria": results,
        "kill_criteria_fired": fired,
        "kill_criteria_indeterminate": indeterminate,
        "census_decision": (
            "insufficient population: kill criteria fired on M/R evidence"
            if fired else
            "no kill criterion fired on M/R evidence"),
        "question_A_contract_need": (
            "NEGATIVE on the census population. Every candidate whose lifecycle need is "
            "real already has an incumbent that meets it, and the strongest incumbent "
            "(HuggingFace Accelerate) persists optimizer, scheduler, dataloader sampler "
            "position and ALL RNG generators -- a superset of Djinn's frozen contract, "
            "which refuses RNG categorically."),
        "question_B_economic_opportunity": (
            "INDETERMINATE. No candidate has an M/R-grade wait distribution, and the "
            "screen requires a joint distribution over a session population that source "
            "code cannot supply. One candidate (closed-loop BO) has plausibly long waits "
            "but kilobyte-scale state, which is the wrong end of the reclaim constraint."),
        "question_C_security_opportunity": (
            "NEGATIVE. Zero of nine candidates require aliased tensor state to cross a "
            "genuinely untrusted boundary."),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True))

    print(f"candidates: {len(CANDIDATES)}   strata: "
          f"{sorted({c['stratum'] for c in CANDIDATES})}   empty: {sorted(EMPTY_STRATA)}")
    for name, value in results.items():
        state = ("FIRES" if value.get("fires")
                 else "indeterminate" if value.get("indeterminate") else "not fired")
        extra = (f"  fraction={value['fraction']:.2f}"
                 if value.get("fraction") is not None else "")
        print(f"  {name:38} {state:<14} evidence={value['evidence']}{extra}")
    print(f"\nfired: {fired}")
    print(f"indeterminate: {indeterminate}")
    print(f"decision: {record['census_decision']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
