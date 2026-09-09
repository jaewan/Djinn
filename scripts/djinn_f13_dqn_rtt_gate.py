"""F13: DQN executed on the registered-transition path. Phase A-2.

Implements `experiments/djinn_f13_dqn_rtt_execution_v1.md`.

F12 tested whether DQN's state could be *represented* as a continuation. This
tests whether the contract can *execute* it, which is what Phase A asked for and
F12 substituted a probe for.

Three runs from one captured continuation:

* **B1** RTT path with the global RNG restored alongside the continuation.
  Must match all six axes. This is the control, and it is the point: without it a
  B2 mismatch is indistinguishable from a bug in this adapter.
* **B2** RTT path with the continuation alone. Must mismatch on outputs.
* **A**  declare `generators_consumed`. Must be refused on the real path.

The hard part is that the transition has to reconstruct a *live* gym environment
from carried metadata -- its internal floats and both object-local `np_random`
bit-generator states -- because a CartPole simulator is not a tensor.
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
    TensorRef,
    UnsupportedContinuationState,
    build_continuation,
    restore_continuation,
)
from djinn.core.transition_registry import (  # noqa: E402
    TransitionRegistry,
    UnsupportedTransition,
)
from djinn.server.persistent_state_store import PersistentStateStore  # noqa: E402
from djinn.server.registered_transition import (  # noqa: E402
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)
from djinn_emformer_rtt_gate import alias_signature, compare_states  # noqa: E402
from djinn_f12_dqn_rtt_probe import _load_dqn  # noqa: E402

ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
BATCH_SIZE, GAMMA = 128, 0.99
EPS_START, EPS_END, EPS_DECAY = 0.9, 0.01, 2500
TAU, LR = 0.005, 3e-4

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))

# Registered content: bound, never carried. Set by main().
_ENV = None
_POLICY = None
_TARGET = None
_OPT = None
_DEVICE = None


def _bound():
    if _ENV is None:  # pragma: no cover - set by main()
        raise RuntimeError("registered content was not initialised")
    return _ENV, _POLICY, _TARGET, _OPT, _DEVICE


IN_SCHEMA: dict[str, Any] = {}
OUT_SCHEMA = {"loss": "float", "steps_done": "int"}


def _restore_env(env, meta):
    """Rebuild a live CartPole from carried metadata.

    This is the executability risk F12 named and did not test: a simulator is not
    a tensor, so its internals travel as metadata and have to be pushed back into
    a bound object. Both `np_random` generators are *object-local* state and are
    therefore ordinary carried state -- unlike the process-global generators the
    contract refuses.
    """
    unwrapped = env.unwrapped
    unwrapped.state = np.array(meta["env_state"], dtype=np.float64)
    sbt = meta["env_steps_beyond_terminated"]
    unwrapped.steps_beyond_terminated = None if sbt is None else int(sbt)
    unwrapped.np_random.bit_generator.state = json.loads(meta["env_np_random"])
    env.action_space.np_random.bit_generator.state = json.loads(
        meta["env_action_np_random"]
    )


def _env_metadata(env):
    unwrapped = env.unwrapped
    return {
        "env_state": [float(x) for x in unwrapped.state],
        "env_steps_beyond_terminated": (
            None if unwrapped.steps_beyond_terminated is None
            else int(unwrapped.steps_beyond_terminated)
        ),
        "env_np_random": json.dumps(unwrapped.np_random.bit_generator.state,
                                    default=lambda o: o.tolist()),
        "env_action_np_random": json.dumps(
            env.action_space.np_random.bit_generator.state,
            default=lambda o: o.tolist()),
    }


def dqn_train_step(*, tensors, metadata, inputs):
    """One DQN boundary on the RTT path: act, step the simulator, learn."""
    env, policy, target, opt, device = _bound()

    with torch.no_grad():
        for name, parameter in policy.named_parameters():
            parameter.copy_(tensors[f"policy.{name}"])
        for name, parameter in target.named_parameters():
            parameter.copy_(tensors[f"target.{name}"])

    # AdamW moments travel as tensors and are reinstated through the optimizer's
    # own state_dict, so the reload path is the library's rather than ours.
    sd = opt.state_dict()
    for entry in metadata["optimizer"]:
        index = int(entry["index"])
        slot = sd["state"].setdefault(index, {})
        for key, value in entry.items():
            if key == "index":
                continue
            # On the decode side a TensorRef has already been resolved into the
            # tensor it names -- that is what the closed metadata type system
            # does -- so what arrives here is a tensor, never a ref.
            slot[key] = value if torch.is_tensor(value) else torch.tensor(float(value))
    opt.load_state_dict(sd)

    memory = deque(maxlen=10000)
    for entry in metadata["memory"]:
        # Already resolved to tensors by the decode side. Note a torch.Tensor
        # *has* a `.name` attribute (None), so reading `.name` here silently
        # produced `tensors[None]` rather than failing loudly.
        memory.append(Transition(*(
            entry[field] for field in ("state", "action", "next_state", "reward")
        )))
    state = tensors["cur_state"]
    steps_done = int(metadata["steps_done"])
    _restore_env(env, metadata)

    # ---- the transition proper, identical to the native one ----
    sample = random.random()
    eps = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps:
        with torch.no_grad():
            action = policy(state).max(1).indices.view(1, 1)
    else:
        action = torch.tensor([[env.action_space.sample()]], device=device,
                              dtype=torch.long)
    obs, reward, terminated, truncated, _ = env.step(action.item())
    reward_t = torch.tensor([reward], device=device)
    next_state = (None if terminated else
                  torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
    memory.append(Transition(state, action, next_state, reward_t))

    loss_value = None
    if len(memory) >= BATCH_SIZE:
        batch = Transition(*zip(*random.sample(list(memory), BATCH_SIZE)))
        mask = torch.tensor(tuple(s is not None for s in batch.next_state),
                            device=device, dtype=torch.bool)
        non_final = torch.cat([s for s in batch.next_state if s is not None])
        values = policy(torch.cat(batch.state)).gather(1, torch.cat(batch.action))
        next_values = torch.zeros(BATCH_SIZE, device=device)
        with torch.no_grad():
            next_values[mask] = target(non_final).max(1).values
        expected = (next_values * GAMMA) + torch.cat(batch.reward)
        loss = torch.nn.SmoothL1Loss()(values, expected.unsqueeze(1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(policy.parameters(), 100)
        opt.step()
        loss_value = float(loss.detach())

    tsd, psd = target.state_dict(), policy.state_dict()
    for key in psd:
        tsd[key] = psd[key] * TAU + tsd[key] * (1 - TAU)
    target.load_state_dict(tsd)
    if terminated or truncated:
        o, _ = env.reset()
        next_state = torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)

    next_tensors, next_meta = _capture(policy, target, opt, memory, next_state,
                                       steps_done, env)
    return {
        "tensors": next_tensors,
        "metadata": next_meta,
        "outputs": {"loss": float("nan") if loss_value is None else loss_value,
                    "steps_done": steps_done},
    }


def _capture(policy, target, opt, memory, cur_state, steps_done, env):
    """The whole inter-boundary state, as tensors plus closed-type metadata.

    No `.clone()` anywhere: `build_continuation` copies the bytes out, and
    cloning here would give each replay tensor its own storage and destroy the
    `memory[i].next_state is memory[i+1].state` sharing. Two earlier adapters in
    this project were bitten by exactly that.
    """
    tensors: dict[str, torch.Tensor] = {}
    for name, p in policy.named_parameters():
        tensors[f"policy.{name}"] = p.detach()
    for name, p in target.named_parameters():
        tensors[f"target.{name}"] = p.detach()

    sd = opt.state_dict()
    opt_meta = []
    for index, slot in sd["state"].items():
        entry: dict[str, Any] = {"index": int(index)}
        for key, value in slot.items():
            # AdamW keeps `step` as a 0-dim tensor on the CPU while its moments
            # live on the GPU. Carrying it as a tensor makes the continuation
            # span device classes, which the contract refuses by default rather
            # than silently flattening -- correctly, since flattening would
            # change placement semantics. Scalars therefore travel as metadata
            # floats and are rebuilt as tensors on reload.
            if torch.is_tensor(value) and value.dim() > 0:
                tensors[f"opt.{index}.{key}"] = value.detach()
                entry[key] = TensorRef(f"opt.{index}.{key}")
            else:
                entry[key] = float(value)
        opt_meta.append(entry)

    mem_meta = []
    for i, tr in enumerate(memory):
        item: dict[str, Any] = {}
        for field in ("state", "action", "next_state", "reward"):
            value = getattr(tr, field)
            if value is None:
                item[field] = None
            else:
                tensors[f"mem.{i}.{field}"] = value.detach()
                item[field] = TensorRef(f"mem.{i}.{field}")
        mem_meta.append(item)

    tensors["cur_state"] = cur_state.detach()
    metadata: dict[str, Any] = {
        "steps_done": int(steps_done),
        "cur_state": TensorRef("cur_state"),
        "optimizer": opt_meta,
        "memory": mem_meta,
    }
    metadata.update(_env_metadata(env))
    return tensors, metadata


def main() -> int:
    global _ENV, _POLICY, _TARGET, _OPT, _DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path,
        default=Path("/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/six_natural_sources_v2_40e42b9"),
    )
    args = parser.parse_args()

    import gymnasium as gym

    DQN, ReplayMemory = _load_dqn(
        args.source_root / "tutorials" / "intermediate_source" / "reinforcement_q_learning.py"
    )
    device = _DEVICE = torch.device("cuda:0")

    def seed_all(seed):
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    def rng_snapshot():
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}

    def rng_restore(s):
        random.setstate(s["python"]); np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"]); torch.cuda.set_rng_state_all(s["cuda"])

    seed_all(ACCEPTANCE_SEED)

    def build_env():
        e = gym.make("CartPole-v1")
        e.action_space.seed(ACCEPTANCE_SEED)
        obs, _ = e.reset(seed=ACCEPTANCE_SEED)
        return e, obs

    env, observation = build_env()
    n_actions, n_obs = env.action_space.n, len(observation)

    def build_agent():
        policy = DQN(n_obs, n_actions).to(device)
        target = DQN(n_obs, n_actions).to(device)
        target.load_state_dict(policy.state_dict())
        return policy, target, torch.optim.AdamW(policy.parameters(), lr=LR, amsgrad=True)

    def native_step(e, policy, target, opt, memory, state, steps_done):
        sample = random.random()
        eps = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
        steps_done += 1
        if sample > eps:
            with torch.no_grad():
                action = policy(state).max(1).indices.view(1, 1)
        else:
            action = torch.tensor([[e.action_space.sample()]], device=device,
                                  dtype=torch.long)
        obs, reward, terminated, truncated, _ = e.step(action.item())
        reward_t = torch.tensor([reward], device=device)
        next_state = (None if terminated else
                      torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
        memory.append(Transition(state, action, next_state, reward_t))
        loss_value = None
        if len(memory) >= BATCH_SIZE:
            batch = Transition(*zip(*random.sample(list(memory), BATCH_SIZE)))
            mask = torch.tensor(tuple(s is not None for s in batch.next_state),
                                device=device, dtype=torch.bool)
            non_final = torch.cat([s for s in batch.next_state if s is not None])
            values = policy(torch.cat(batch.state)).gather(1, torch.cat(batch.action))
            next_values = torch.zeros(BATCH_SIZE, device=device)
            with torch.no_grad():
                next_values[mask] = target(non_final).max(1).values
            expected = (next_values * GAMMA) + torch.cat(batch.reward)
            loss = torch.nn.SmoothL1Loss()(values, expected.unsqueeze(1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_value_(policy.parameters(), 100)
            opt.step()
            loss_value = float(loss.detach())
        tsd, psd = target.state_dict(), policy.state_dict()
        for key in psd:
            tsd[key] = psd[key] * TAU + tsd[key] * (1 - TAU)
        target.load_state_dict(tsd)
        if terminated or truncated:
            o, _ = e.reset()
            next_state = torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
        return next_state, loss_value, steps_done

    policy, target, opt = build_agent()
    memory = deque(maxlen=10000)
    steps_done = 0
    state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    while len(memory) < BATCH_SIZE:
        state, _, steps_done = native_step(env, policy, target, opt, memory, state, steps_done)
    state, _, steps_done = native_step(env, policy, target, opt, memory, state, steps_done)

    # ---- capture the continuation at the boundary both arms start from ----
    seed_tensors, seed_meta = _capture(policy, target, opt, memory, state, steps_done, env)
    seed_bundle = build_continuation(session_id="dqn-f13", continuation_id="c",
                                     tensors=seed_tensors, metadata=seed_meta)
    seed_rng = rng_snapshot()

    record: dict[str, Any] = {
        "schema": "djinn-f13-dqn-rtt-gate-v1",
        "falsifier": "F13",
        "protocol": "experiments/djinn_f13_dqn_rtt_execution_v1.md",
        "workload": "dqn_cartpole", "seed": ACCEPTANCE_SEED,
        "boundaries": N_BOUNDARIES,
        "seed_continuation": {
            "charged_bytes": seed_bundle.charged_bytes,
            "tensor_count": len(seed_bundle.tensors),
            "storage_count": len(seed_bundle.storages),
        },
    }

    # ---- native arm ----
    native_losses = []
    for _ in range(N_BOUNDARIES):
        state, loss, steps_done = native_step(env, policy, target, opt, memory,
                                              state, steps_done)
        native_losses.append(loss)
    native_tensors, _ = _capture(policy, target, opt, memory, state, steps_done, env)

    # ---- run A: declare generators, on the real path ----
    run_a: dict[str, Any] = {}
    registry = TransitionRegistry()
    spec = registry.register(name="dqn_train_step", implementation=dqn_train_step,
                             input_schema=IN_SCHEMA, output_schema=OUT_SCHEMA,
                             dependencies=["torch"], binds={"env": "CartPole-v1"})
    store_a = PersistentStateStore(device=device)
    try:
        declared = build_continuation(
            session_id="dqn-f13", continuation_id="c", tensors=seed_tensors,
            metadata=seed_meta, generators_consumed=["python_random"])
        seed_continuation(store_a, session_id="dqn-f13", bundle=declared)
        run_a["seed_site"] = "NOT REFUSED"
    except UnsupportedContinuationState as exc:
        run_a["seed_site"] = f"refused: {str(exc)[:150]}"
    ids_a, vers_a = seed_continuation(store_a, session_id="dqn-f13", bundle=seed_bundle)
    try:
        execute_registered_transition(store=store_a, registry=registry, request={
            "session_id": "dqn-f13", "continuation_id": "c", "transition_id": "b1",
            "transition_digest": spec.digest, "schema_version": spec.schema_version,
            "continuation_states": ids_a, "expected_versions": vers_a,
            "inputs": {}, "generators_consumed": ["python_random"]})
        run_a["request_site"] = "NOT REFUSED"
    except UnsupportedTransition as exc:
        run_a["request_site"] = f"refused: {str(exc)[:150]}"
    record["run_A_declared_rng"] = run_a

    # ---- runs B1 / B2 on the RTT path ----
    def rtt_arm(restore_rng: bool, tag: str):
        global _ENV, _POLICY, _TARGET, _OPT
        _ENV, _ = build_env()
        _POLICY, _TARGET, _OPT = build_agent()
        if restore_rng:
            rng_restore(seed_rng)
        store = PersistentStateStore(device=device)
        reg = TransitionRegistry()
        sp = reg.register(name="dqn_train_step", implementation=dqn_train_step,
                          input_schema=IN_SCHEMA, output_schema=OUT_SCHEMA,
                          dependencies=["torch"], binds={"env": "CartPole-v1"})
        ids, vers = seed_continuation(store, session_id="dqn-f13", bundle=seed_bundle)
        losses = []
        for b in range(N_BOUNDARIES):
            receipt = execute_registered_transition(store=store, registry=reg, request={
                "session_id": "dqn-f13", "continuation_id": "c",
                "transition_id": f"{tag}-{b}", "transition_digest": sp.digest,
                "schema_version": sp.schema_version, "continuation_states": ids,
                "expected_versions": vers, "inputs": {}})
            vers = {s: receipt["versions"][s] for s in ids.values()}
            loss = receipt["outputs"]["loss"]
            losses.append(None if isinstance(loss, float) and math.isnan(loss) else loss)
        final = read_continuation(store, session_id="dqn-f13", state_ids=ids)
        tensors, _ = restore_continuation(final, device=device)
        _ENV.close()
        return losses, tensors

    b1_losses, b1_tensors = rtt_arm(True, "b1")
    b2_losses, _ = rtt_arm(False, "b2")

    b1_alias_n = alias_signature(native_tensors)
    b1_alias_r = alias_signature(b1_tensors)
    comparison = {
        "outputs": "match" if b1_losses == native_losses else "MISMATCH",
        "final_state": compare_states(native_tensors, b1_tensors),
        "alias_native": b1_alias_n, "alias_rtt": b1_alias_r,
        "alias": "match" if b1_alias_n["digest"] == b1_alias_r["digest"] else "MISMATCH",
        "no_gradient_state": "match" if not [n for n in b1_tensors if "grad" in n.lower()]
                             else "MISMATCH",
    }
    b1_passed = (comparison["outputs"] == "match"
                 and comparison["final_state"]["status"] == "match"
                 and comparison["alias"] == "match"
                 and comparison["no_gradient_state"] == "match")
    record["run_B1_rng_restored"] = {"losses": b1_losses, "comparison": comparison,
                                     "passed": b1_passed}
    record["run_B2_continuation_alone"] = {
        "losses": b2_losses,
        "diverges": b2_losses != native_losses,
        "first_divergence_index": next(
            (i for i, (a, b) in enumerate(zip(native_losses, b2_losses)) if a != b), None),
    }
    record["native_losses"] = native_losses

    b2 = record["run_B2_continuation_alone"]
    if not b1_passed:
        verdict = "refused: RTT path cannot execute DQN (B1 failed)"
    elif b2["diverges"]:
        verdict = "executable; refused as shipped: rng_not_carried"
    else:
        verdict = "executable; rng exclusion OVER-STRICT (B2 matched)"
    record["verdict"] = verdict

    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    print(f"seed continuation: {seed_bundle.charged_bytes/1024**2:.2f} MiB, "
          f"{len(seed_bundle.tensors)} tensors, {len(seed_bundle.storages)} storages")
    print(f"run A seed site   : {run_a['seed_site'][:80]}")
    print(f"run A request site: {run_a['request_site'][:80]}")
    print(f"run B1 (control)  : passed={b1_passed}")
    for key in ("outputs", "alias", "no_gradient_state"):
        print(f"    {key:18} {comparison[key]}")
    print(f"    {'final_state':18} {comparison['final_state']['status']}")
    if comparison["final_state"]["status"] != "match":
        print(f"      detail: {comparison['final_state']['detail'][:200]}")
    print(f"run B2 diverges   : {b2['diverges']} (first at {b2['first_divergence_index']})")
    print(f"VERDICT: {verdict}")
    return 0 if b1_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
