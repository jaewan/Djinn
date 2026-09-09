"""F12 / `dqn_cartpole`: is RNG the only thing the RTT contract cannot carry?

Implements `experiments/djinn_f12_remaining_rtt_v1.md` for DQN. Three tests:

* **T1** build a continuation from the workload's real state -- policy and target
  parameters, AdamW moments, the replay buffer including its aliased pairs, the
  current state, `steps_done`, and the CartPole simulator's internals as
  metadata -- and validate it. If this passes, everything except RNG is
  carryable and the contract is not too weak for this workload.
* **T2** declare `generators_consumed` and confirm both refusal sites fire.
* **T3** run the restore arm without restoring RNG and compare outputs. This is
  the decisive one: it turns DDR D4's "fail closed rather than run silently
  without it" from a design preference into a measured claim.

Note there are three generators in play and they are not equivalent. Python's
`random` and torch's are **process-global**; the gym env's `np_random` is
**object-local** and is already captured by `env_snapshot` as ordinary state.
Only the global ones are what the contract refuses.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import deque, namedtuple
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import (  # noqa: E402
    InvalidContinuationBundle,
    TensorRef,
    UnsupportedContinuationState,
    build_continuation,
    validate_continuation,
)

ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
BATCH_SIZE, GAMMA = 128, 0.99
EPS_START, EPS_END, EPS_DECAY = 0.9, 0.01, 2500
TAU, LR = 0.005, 3e-4

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


def _noop_transition(*, tensors, metadata, inputs):
    """Module-level by necessity: the registry refuses a nested function, because
    a closure's qualname is not a stable identity. Only used to reach the
    admission path for T2; it never executes."""
    return {"tensors": tensors, "metadata": metadata, "outputs": {}}


def _load_dqn(tutorial: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("upstream_dqn", tutorial)
    module = importlib.util.module_from_spec(spec)
    source = tutorial.read_text()
    # The tutorial is a literate script; take only the class definitions.
    namespace: dict[str, Any] = {"torch": torch, "nn": torch.nn,
                                 "F": torch.nn.functional, "random": random,
                                 "namedtuple": namedtuple, "deque": deque,
                                 "Transition": Transition, "math": math}
    body, keep = [], False
    for line in source.splitlines():
        if line.startswith("class ReplayMemory") or line.startswith("class DQN"):
            keep = True
        elif line and not line[0].isspace() and not line.startswith(("class ", "#", "@")):
            keep = False
        if keep:
            body.append(line)
    exec("\n".join(body), namespace)  # noqa: S102 - pinned upstream source
    return namespace["DQN"], namespace["ReplayMemory"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path,
        default=Path("/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/six_natural_sources_v2_40e42b9"),
    )
    args = parser.parse_args()

    import gymnasium as gym

    tutorial = args.source_root / "tutorials" / "intermediate_source" / "reinforcement_q_learning.py"
    DQN, ReplayMemory = _load_dqn(tutorial)

    device = torch.device("cuda:0")

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def rng_snapshot():
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()}

    def rng_restore(snap):
        random.setstate(snap["python"])
        np.random.set_state(snap["numpy"])
        torch.set_rng_state(snap["torch"])
        torch.cuda.set_rng_state_all(snap["cuda"])

    seed_all(ACCEPTANCE_SEED)

    def build_env():
        env = gym.make("CartPole-v1")
        env.action_space.seed(ACCEPTANCE_SEED)
        observation, _ = env.reset(seed=ACCEPTANCE_SEED)
        return env, observation

    env, observation = build_env()
    n_actions, n_observations = env.action_space.n, len(observation)

    def build_agent():
        policy = DQN(n_observations, n_actions).to(device)
        target = DQN(n_observations, n_actions).to(device)
        target.load_state_dict(policy.state_dict())
        return policy, target, torch.optim.AdamW(policy.parameters(), lr=LR, amsgrad=True)

    def env_snapshot(e):
        u = e.unwrapped
        return {"state": np.array(u.state, dtype=np.float64),
                "steps_beyond_terminated": u.steps_beyond_terminated,
                "np_random": u.np_random.bit_generator.state,
                "action_space_np_random": e.action_space.np_random.bit_generator.state}

    def env_restore(e, snap):
        u = e.unwrapped
        u.state = np.array(snap["state"], dtype=np.float64)
        u.steps_beyond_terminated = snap["steps_beyond_terminated"]
        u.np_random.bit_generator.state = snap["np_random"]
        e.action_space.np_random.bit_generator.state = snap["action_space_np_random"]

    def select_action(e, net, state, steps_done):
        sample = random.random()
        eps = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
        steps_done += 1
        if sample > eps:
            with torch.no_grad():
                return net(state).max(1).indices.view(1, 1), steps_done
        return (torch.tensor([[e.action_space.sample()]], device=device,
                             dtype=torch.long), steps_done)

    def optimize(net, target, opt, memory):
        if len(memory) < BATCH_SIZE:
            return None
        batch = Transition(*zip(*memory.sample(BATCH_SIZE)))
        mask = torch.tensor(tuple(s is not None for s in batch.next_state),
                            device=device, dtype=torch.bool)
        non_final = torch.cat([s for s in batch.next_state if s is not None])
        values = net(torch.cat(batch.state)).gather(1, torch.cat(batch.action))
        next_values = torch.zeros(BATCH_SIZE, device=device)
        with torch.no_grad():
            next_values[mask] = target(non_final).max(1).values
        expected = (next_values * GAMMA) + torch.cat(batch.reward)
        loss = torch.nn.SmoothL1Loss()(values, expected.unsqueeze(1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(net.parameters(), 100)
        opt.step()
        return float(loss.detach())

    def transition(e, net, target, opt, memory, state, steps_done):
        action, steps_done = select_action(e, net, state, steps_done)
        obs, reward, terminated, truncated, _ = e.step(action.item())
        reward_t = torch.tensor([reward], device=device)
        next_state = (None if terminated else
                      torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
        memory.push(state, action, next_state, reward_t)
        loss = optimize(net, target, opt, memory)
        tsd, psd = target.state_dict(), net.state_dict()
        for key in psd:
            tsd[key] = psd[key] * TAU + tsd[key] * (1 - TAU)
        target.load_state_dict(tsd)
        if terminated or truncated:
            o, _ = e.reset()
            next_state = torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
        return next_state, loss, steps_done

    policy, target, opt = build_agent()
    memory = ReplayMemory(10000)
    steps_done = 0
    state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    while len(memory) < BATCH_SIZE:
        state, _, steps_done = transition(env, policy, target, opt, memory, state, steps_done)
    state, _, steps_done = transition(env, policy, target, opt, memory, state, steps_done)

    record: dict[str, Any] = {
        "schema": "djinn-f12-dqn-rtt-probe-v1",
        "protocol": "experiments/djinn_f12_remaining_rtt_v1.md",
        "workload": "dqn_cartpole",
        "seed": ACCEPTANCE_SEED,
        "boundaries": N_BOUNDARIES,
    }

    # ---------------------------------------------------------------- T1
    def continuation_state(net, tgt, optimizer, mem, cur_state, steps, e):
        tensors: dict[str, torch.Tensor] = {}
        for name, p in net.named_parameters():
            tensors[f"policy.{name}"] = p.detach()
        for name, p in tgt.named_parameters():
            tensors[f"target.{name}"] = p.detach()
        # AdamW moments, keyed by the parameter they belong to.
        opt_meta = []
        for i, (group_p, st) in enumerate(
            (p, optimizer.state.get(p, {})) for g in optimizer.param_groups for p in g["params"]
        ):
            entry: dict[str, Any] = {"index": i}
            for key, value in st.items():
                if torch.is_tensor(value):
                    tensors[f"opt.{i}.{key}"] = value.detach()
                    entry[key] = TensorRef(f"opt.{i}.{key}")
                else:
                    entry[key] = float(value)
            opt_meta.append(entry)
        # Replay buffer. next_state is None on terminal transitions; the closed
        # metadata type system carries that as a null rather than inventing a
        # tensor. The aliasing (memory[i].next_state IS memory[i+1].state) is
        # preserved because the storages are recorded by identity.
        mem_meta = []
        for i, tr in enumerate(mem.memory):
            e_i: dict[str, Any] = {}
            for field in ("state", "action", "next_state", "reward"):
                v = getattr(tr, field)
                if v is None:
                    e_i[field] = None
                else:
                    tensors[f"mem.{i}.{field}"] = v.detach()
                    e_i[field] = TensorRef(f"mem.{i}.{field}")
            mem_meta.append(e_i)
        tensors["cur_state"] = cur_state.detach()
        snap = env_snapshot(e)
        metadata = {
            "steps_done": int(steps),
            "cur_state": TensorRef("cur_state"),
            "optimizer": opt_meta,
            "memory": mem_meta,
            "env_state": [float(x) for x in snap["state"]],
            "env_steps_beyond_terminated": (
                None if snap["steps_beyond_terminated"] is None
                else int(snap["steps_beyond_terminated"])
            ),
            # The env's generator is OBJECT-LOCAL, so it is ordinary state and
            # is carried here. Only the process-global generators are refused.
            "env_np_random": json.dumps(snap["np_random"], default=str),
            "env_action_np_random": json.dumps(snap["action_space_np_random"], default=str),
        }
        return tensors, metadata

    t1: dict[str, Any] = {}
    try:
        tensors, metadata = continuation_state(
            policy, target, opt, memory, state, steps_done, env
        )
        bundle = build_continuation(
            session_id="dqn", continuation_id="c", tensors=tensors, metadata=metadata
        )
        validate_continuation(bundle)
        groups = {}
        for entry in bundle.tensors:
            groups.setdefault(entry["storage_id"], []).append(entry["name"])
        shared = [v for v in groups.values() if len(v) > 1]
        t1 = {
            "status": "expressible",
            "charged_bytes": bundle.charged_bytes,
            "tensor_count": len(bundle.tensors),
            "storage_count": len(bundle.storages),
            "shared_storage_groups": len(shared),
            "aliased_pairs_preserved": sum(len(v) - 1 for v in shared),
        }
    except (InvalidContinuationBundle, UnsupportedContinuationState) as exc:
        t1 = {"status": "REFUSED", "exception": type(exc).__name__, "detail": str(exc)[:400]}
    except Exception as exc:  # noqa: BLE001 - any failure is a finding
        t1 = {"status": "ERROR", "exception": type(exc).__name__, "detail": str(exc)[:400]}
    record["T1_expressibility"] = t1

    # ---------------------------------------------------------------- T2
    t2: dict[str, Any] = {}
    declared = build_continuation(
        session_id="dqn", continuation_id="c",
        tensors={"x": torch.zeros(4, device=device)},
        metadata={"k": 1},
        generators_consumed=["python_random", "torch_cpu"],
    )
    # Note where the refusal actually lives: `build_continuation` RECORDS the
    # declaration and `validate_continuation` refuses it. So a declaring bundle
    # can be constructed in-process but can never be validated, which is every
    # path that accepts one from outside.
    t2["build_records_declaration"] = list(declared.generators_consumed)
    try:
        validate_continuation(declared)
        t2["bundle_site"] = "NOT REFUSED"
    except UnsupportedContinuationState as exc:
        t2["bundle_site"] = f"refused: {exc}"
    from djinn.core.transition_registry import (
        TransitionRegistry, UnsupportedTransition, admit_transition,
    )

    registry = TransitionRegistry()
    spec = registry.register(name="noop", implementation=_noop_transition,
                             input_schema={}, output_schema={})
    try:
        admit_transition(registry, {
            "transition_id": "t", "transition_digest": spec.digest,
            "schema_version": spec.schema_version, "inputs": {},
            "generators_consumed": ["python_random"],
        })
        t2["request_site"] = "NOT REFUSED"
    except UnsupportedTransition as exc:
        t2["request_site"] = f"refused: {exc}"
    record["T2_refusal"] = t2

    # ---------------------------------------------------------------- T3
    # Snapshot everything, then replay twice from it: once with RNG restored
    # (the control -- must reproduce) and once without (the test).
    snapshot = {
        "policy": {k: v.clone() for k, v in policy.state_dict().items()},
        "target": {k: v.clone() for k, v in target.state_dict().items()},
        # deepcopy, NOT state_dict() directly: AdamW's state_dict returns its
        # moment tensors BY REFERENCE, so the native arm's opt.step() mutates
        # them in place and the "snapshot" silently tracks the live optimizer.
        "optimizer": copy.deepcopy(opt.state_dict()),
        "memory": list(memory.memory),
        "state": state.detach().clone(),
        "steps_done": steps_done,
        "env": env_snapshot(env),
        "rng": rng_snapshot(),
    }
    native_losses = []
    for _ in range(N_BOUNDARIES):
        state, loss, steps_done = transition(
            env, policy, target, opt, memory, state, steps_done
        )
        native_losses.append(loss)

    def replay(restore_rng: bool):
        r_env, _ = build_env()
        r_policy, r_target, r_opt = build_agent()
        r_policy.load_state_dict(snapshot["policy"])
        r_target.load_state_dict(snapshot["target"])
        r_opt.load_state_dict(snapshot["optimizer"])
        r_mem = ReplayMemory(10000)
        r_mem.memory = deque(list(snapshot["memory"]), maxlen=10000)
        r_state = snapshot["state"].clone()
        r_steps = snapshot["steps_done"]
        env_restore(r_env, snapshot["env"])
        if restore_rng:
            rng_restore(snapshot["rng"])
        out = []
        for _ in range(N_BOUNDARIES):
            r_state, loss, r_steps = transition(
                r_env, r_policy, r_target, r_opt, r_mem, r_state, r_steps
            )
            out.append(loss)
        r_env.close()
        return out

    with_rng = replay(True)
    without_rng = replay(False)
    record["T3_rng_load_bearing"] = {
        "native_losses": native_losses,
        "restore_with_rng": with_rng,
        "restore_without_rng": without_rng,
        "control_reproduces": with_rng == native_losses,
        "diverges_without_rng": without_rng != native_losses,
        "first_divergence_index": next(
            (i for i, (a, b) in enumerate(zip(native_losses, without_rng)) if a != b), None
        ),
    }

    t3 = record["T3_rng_load_bearing"]
    if t1.get("status") != "expressible":
        verdict = f"refused: {t1.get('detail', 'unknown')[:80]}"
    elif not t3["control_reproduces"]:
        verdict = "inconclusive: the RNG-restored control did not reproduce"
    elif t3["diverges_without_rng"]:
        verdict = "refused: rng_not_carried"
    else:
        verdict = "refused: rng_not_carried (OVER-STRICT)"
    record["verdict"] = verdict

    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    print(f"T1 expressibility : {t1.get('status')}")
    if t1.get("status") == "expressible":
        print(f"   {t1['charged_bytes']/1024**2:.2f} MiB, {t1['tensor_count']} tensors, "
              f"{t1['storage_count']} storages, {t1['aliased_pairs_preserved']} aliased pairs")
    else:
        print(f"   {t1.get('detail','')[:200]}")
    print(f"T2 bundle refusal : {t2['bundle_site'][:90]}")
    print(f"T2 request refusal: {t2['request_site'][:90]}")
    print(f"T3 control reproduces : {t3['control_reproduces']}")
    print(f"T3 diverges w/o RNG   : {t3['diverges_without_rng']} "
          f"(first at index {t3['first_divergence_index']})")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
