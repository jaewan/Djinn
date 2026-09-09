#!/usr/bin/env python3
"""Run the prospectively frozen six-workload native acceptance gate.

This runner intentionally stops at native reproduction/state census.  It emits
an explicit current-contract decision; comparative Djinn execution is legal
only for a workload whose decision is ``admitted``.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import torch


STUDY_SEED = 2026081501
SOURCE_COMMITS = {
    "rnn_word_lm": ("pytorch_examples", "acc295dc7b90714f1bf47f06004fc19a7fe235c4"),
    "emformer_online_asr": ("pytorch_audio", "eaa9e4e4dd413dca1084116581dc84fad403db3b"),
    "sd15_ddim": ("diffusers", "7685bffe89041496c2c0ae07ea933df1c80d1f43"),
    "dqn_cartpole": ("pytorch_tutorials", "4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531"),
    "pyg_tgn": ("pytorch_geometric", "cc678a392255a1467872f54582724b8dce434603"),
    "botorch_closed_loop": ("botorch", "db15bbc49e347bdf226a3f47db8c6d3a8506934d"),
}


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _walk_tensors(value: Any, seen_objects: set[int] | None = None) -> Iterable[torch.Tensor]:
    if seen_objects is None:
        seen_objects = set()
    if isinstance(value, torch.Tensor):
        yield value
        return
    identity = id(value)
    if identity in seen_objects:
        return
    seen_objects.add(identity)
    if isinstance(value, torch.nn.Module):
        yield from value.parameters()
        yield from value.buffers()
    elif isinstance(value, torch.optim.Optimizer):
        yield from _walk_tensors(value.state_dict(), seen_objects)
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _walk_tensors(value[key], seen_objects)
    elif isinstance(value, (list, tuple, deque)):
        for item in value:
            yield from _walk_tensors(item, seen_objects)


def _inventory(named_roots: dict[str, Any]) -> dict[str, Any]:
    logical = 0
    device_logical = 0
    storages: dict[tuple[str, int], int] = {}
    tensors = 0
    for tensor in _walk_tensors(named_roots):
        tensors += 1
        nbytes = tensor.numel() * tensor.element_size()
        logical += nbytes
        if tensor.device.type == "cuda":
            device_logical += nbytes
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        storages[key] = max(storages.get(key, 0), storage.nbytes())
    return {
        "tensor_count": tensors,
        "logical_tensor_bytes": logical,
        "device_logical_tensor_bytes": device_logical,
        "unique_storage_bytes": sum(storages.values()),
        "unique_storage_count": len(storages),
        "device_unique_storage_bytes": sum(
            size for (device, _pointer), size in storages.items() if device.startswith("cuda")
        ),
    }


def _tensor_digest(named_roots: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for index, tensor in enumerate(_walk_tensors(named_roots)):
        value = tensor.detach().contiguous().cpu()
        digest.update(str(index).encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _assert_roots_close(left: dict[str, Any], right: dict[str, Any]) -> None:
    a = list(_walk_tensors(left))
    b = list(_walk_tensors(right))
    if len(a) != len(b):
        raise AssertionError(f"tensor count differs: {len(a)} != {len(b)}")
    for index, (x, y) in enumerate(zip(a, b)):
        if x.dtype.is_floating_point or x.dtype.is_complex:
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6, msg=lambda m: f"tensor {index}: {m}")
        elif not torch.equal(x, y):
            raise AssertionError(f"tensor {index} differs")


def _import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _timed_cuda(call):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = call()
    torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


def run_rnn(source: Path, _assets: Path) -> dict[str, Any]:
    root = source / "word_language_model"
    sys.path.insert(0, str(root))
    try:
        model_source = _import_file("upstream_word_lm_model", root / "model.py")
        data_source = _import_file("upstream_word_lm_data", root / "data.py")
    finally:
        sys.path.pop(0)
    device = torch.device("cuda:0")
    _seed_all(STUDY_SEED)
    corpus = data_source.Corpus(str(root / "data" / "wikitext-2"))
    batch_size, bptt = 20, 35
    raw = corpus.train
    count = raw.size(0) // batch_size
    train_data = raw.narrow(0, 0, count * batch_size).view(batch_size, -1).t().contiguous().to(device)
    model = model_source.RNNModel("LSTM", len(corpus.dictionary), 200, 200, 2, 0.0, False).to(device)
    criterion = torch.nn.NLLLoss()
    lr, clip = 20.0, 0.25
    hidden = model.init_hidden(batch_size)

    def transition(model_: torch.nn.Module, hidden_: Any, step: int):
        i = step * bptt
        seq = min(bptt, len(train_data) - 1 - i)
        data = train_data[i : i + seq]
        target = train_data[i + 1 : i + 1 + seq].reshape(-1)
        model_.zero_grad()
        hidden_ = tuple(item.detach() for item in hidden_)
        output, hidden_ = model_(data, hidden_)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_.parameters(), clip)
        with torch.no_grad():
            for parameter in model_.parameters():
                parameter.add_(parameter.grad, alpha=-lr)
        return hidden_, float(loss.detach())

    hidden, _warm_ms = _timed_cuda(lambda: transition(model, hidden, 0))[0]
    checkpoint = {
        "model": copy.deepcopy(model.state_dict()),
        "hidden": tuple(item.detach().clone() for item in hidden),
        "cpu_rng": torch.get_rng_state().clone(),
        "cuda_rng": torch.cuda.get_rng_state().clone(),
    }

    def branch() -> tuple[list[float], dict[str, Any], list[float]]:
        replica = model_source.RNNModel("LSTM", len(corpus.dictionary), 200, 200, 2, 0.0, False).to(device)
        replica.load_state_dict(checkpoint["model"])
        branch_hidden = tuple(item.clone() for item in checkpoint["hidden"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        losses, times = [], []
        for step in range(1, 11):
            (branch_hidden, loss), elapsed = _timed_cuda(
                lambda step=step, hidden=branch_hidden: transition(replica, hidden, step)
            )
            losses.append(loss)
            times.append(elapsed)
        return losses, {"model": replica, "hidden": branch_hidden}, times

    losses_a, roots_a, times = branch()
    losses_b, roots_b, _ = branch()
    torch.testing.assert_close(torch.tensor(losses_a), torch.tensor(losses_b), rtol=1e-5, atol=1e-6)
    _assert_roots_close(roots_a, roots_b)
    inventory = _inventory(roots_a)
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "passed_pause_serialize_restore",
        "boundaries": 10,
        "outputs": {"losses": losses_a},
        "transition_ms": times,
        "inventory": inventory,
        "state_digest": _tensor_digest(roots_a),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "current StateProgram has no backward, gradient clipping, or SGD parameter-update transition",
    }


def run_emformer(_source: Path, assets: Path) -> dict[str, Any]:
    import torchaudio

    device = torch.device("cuda:0")
    _seed_all(STUDY_SEED)
    assets.mkdir(parents=True, exist_ok=True)
    bundle = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    dataset = torchaudio.datasets.LIBRISPEECH(str(assets), url="test-clean", download=True)
    waveform = dataset[0][0].squeeze()
    segment_samples = bundle.segment_length * bundle.hop_length
    context_samples = (bundle.segment_length + bundle.right_context_length) * bundle.hop_length
    if waveform.numel() < 11 * segment_samples:
        raise RuntimeError("pinned speech sample does not contain eleven streaming segments")

    def branch():
        decoder = bundle.get_decoder().to(device)
        feature = bundle.get_streaming_feature_extractor().to(device)
        state, hypothesis = None, None
        tokens, times = [], []
        for step in range(11):
            offset = step * segment_samples
            segment = waveform[offset : offset + context_samples]
            segment = torch.nn.functional.pad(segment, (0, context_samples - segment.numel())).to(device)

            def invoke():
                nonlocal state, hypothesis
                with torch.no_grad():
                    features, length = feature(segment)
                    hypotheses, state = decoder.infer(
                        features, length.to(device), 10, state=state, hypothesis=hypothesis
                    )
                hypothesis = hypotheses
                return tuple(int(item) for item in hypotheses[0][0])

            value, elapsed = _timed_cuda(invoke)
            if step:
                tokens.append(value)
                times.append(elapsed)
        roots = {"decoder": decoder, "streaming_state": state, "hypothesis": hypothesis}
        mutable_roots = {"streaming_state": state, "hypothesis": hypothesis}
        return tokens, roots, mutable_roots, times

    tokens_a, roots_a, mutable_a, times = branch()
    tokens_b, roots_b, _mutable_b, _ = branch()
    if tokens_a != tokens_b:
        raise AssertionError("streaming token hypotheses differ across deterministic replay")
    _assert_roots_close(roots_a, roots_b)
    inventory = _inventory(mutable_a)
    text_inventory = _inventory({"decoder": roots_a["decoder"]})
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "passed_deterministic_replay_only",
        "boundaries": 10,
        "outputs": {"top_hypothesis_tokens": [list(x) for x in tokens_a]},
        "transition_ms": times,
        "inventory": inventory,
        "immutable_text_inventory": text_inventory,
        "state_digest": _tensor_digest(mutable_a),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "beam hypotheses contain dynamic Python token/score structures and RNNT streaming operators are outside StateProgram",
    }


def _load_dqn_definitions(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted_classes = {"ReplayMemory", "DQN"}
    wanted_functions = {"optimize_model"}
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported_roots = {
                alias.name.split(".", 1)[0] for alias in node.names
            } if isinstance(node, ast.Import) else {(node.module or "").split(".", 1)[0]}
            if not imported_roots.intersection({"matplotlib", "gymnasium"}):
                nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in wanted_classes:
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "Transition" for target in node.targets
        ):
            nodes.append(node)
    namespace: dict[str, Any] = {"__name__": "pinned_dqn_definitions"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def run_dqn(source: Path, _assets: Path) -> dict[str, Any]:
    import gymnasium as gym

    device = torch.device("cuda:0")
    _seed_all(STUDY_SEED)
    upstream = _load_dqn_definitions(source / "intermediate_source" / "reinforcement_q_learning.py")
    DQN, ReplayMemory = upstream["DQN"], upstream["ReplayMemory"]
    env = gym.make("CartPole-v1")
    env.action_space.seed(STUDY_SEED)
    observation, _ = env.reset(seed=STUDY_SEED)
    policy = DQN(4, 2).to(device)
    target = DQN(4, 2).to(device)
    target.load_state_dict(policy.state_dict())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4, amsgrad=True)
    memory = ReplayMemory(10000)
    upstream.update(
        {
            "device": device,
            "BATCH_SIZE": 128,
            "GAMMA": 0.99,
            "TAU": 0.005,
            "policy_net": policy,
            "target_net": target,
            "optimizer": optimizer,
            "memory": memory,
        }
    )
    optimize = upstream["optimize_model"]
    state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

    def transition(state_: torch.Tensor | None):
        if state_ is None:
            obs, _ = env.reset()
            state_ = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action = policy(state_).max(1).indices.view(1, 1)
        obs, reward_value, terminated, truncated, _ = env.step(action.item())
        reward = torch.tensor([reward_value], device=device)
        next_state = None if terminated else torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        memory.push(state_, action, next_state, reward)
        optimize()
        target_values = target.state_dict()
        policy_values = policy.state_dict()
        for key in policy_values:
            target_values[key] = policy_values[key] * 0.005 + target_values[key] * 0.995
        target.load_state_dict(target_values)
        return next_state, bool(terminated or truncated), float(reward_value)

    while len(memory) < 128:
        state, _done, _reward = transition(state)
    rewards, times = [], []
    for _ in range(11):
        (state, done, reward), elapsed = _timed_cuda(lambda state=state: transition(state))
        if len(rewards) < 10:
            rewards.append(reward)
            times.append(elapsed)
    roots = {"policy": policy, "target": target, "optimizer": optimizer, "replay": memory.memory, "state": state}
    inventory = _inventory(roots)
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "incomplete_opaque_environment_state",
        "boundaries": 10,
        "outputs": {"rewards": rewards},
        "transition_ms": times,
        "inventory": inventory,
        "state_digest": _tensor_digest(roots),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "CartPole environment dynamics are opaque Python/native state and current StateProgram lacks AdamW/replay sampling",
        "oracle_note": "upstream transition executed, but a complete pause/restore oracle is unavailable for the opaque environment; this cannot count as passed_native_oracle",
    }


def _load_tgn_classes(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported_root = (
                node.names[0].name.split(".", 1)[0]
                if isinstance(node, ast.Import)
                else (node.module or "").split(".", 1)[0]
            )
            if imported_root != "sklearn":
                nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in {"GraphAttentionEmbedding", "LinkPredictor"}:
            nodes.append(node)
    namespace: dict[str, Any] = {"__name__": "pinned_tgn_definitions"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def run_tgn(source: Path, assets: Path) -> dict[str, Any]:
    from torch_geometric.datasets import JODIEDataset
    from torch_geometric.loader import TemporalDataLoader
    from torch_geometric.nn import TGNMemory
    from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader

    upstream = _load_tgn_classes(source / "examples" / "tgn.py")
    GraphAttentionEmbedding = upstream["GraphAttentionEmbedding"]
    LinkPredictor = upstream["LinkPredictor"]
    device = torch.device("cuda:0")
    dataset = JODIEDataset(str(assets / "JODIE"), name="wikipedia")
    full_data = dataset[0]
    train_data, _val, _test = full_data.train_val_test_split(val_ratio=0.15, test_ratio=0.15)

    def branch():
        _seed_all(STUDY_SEED)
        data = full_data.to(device)
        loader = TemporalDataLoader(train_data, batch_size=200, neg_sampling_ratio=1.0)
        memory = TGNMemory(
            data.num_nodes,
            data.msg.size(-1),
            100,
            100,
            message_module=IdentityMessage(data.msg.size(-1), 100, 100),
            aggregator_module=LastAggregator(),
        ).to(device)
        neighbor = LastNeighborLoader(data.num_nodes, size=10, device=device)
        gnn = GraphAttentionEmbedding(100, 100, data.msg.size(-1), memory.time_enc).to(device)
        predictor = LinkPredictor(100).to(device)
        optimizer = torch.optim.Adam(
            set(memory.parameters()) | set(gnn.parameters()) | set(predictor.parameters()), lr=0.0001
        )
        criterion = torch.nn.BCEWithLogitsLoss()
        assoc = torch.empty(data.num_nodes, dtype=torch.long, device=device)
        memory.train()
        gnn.train()
        predictor.train()
        memory.reset_state()
        neighbor.reset_state()
        losses, times = [], []
        iterator = iter(loader)
        for step in range(11):
            batch = next(iterator).to(device)

            def invoke():
                optimizer.zero_grad()
                n_id, edge_index, e_id = neighbor(batch.n_id)
                assoc[n_id] = torch.arange(n_id.size(0), device=device)
                z, last_update = memory(n_id)
                z = gnn(z, last_update, edge_index, data.t[e_id], data.msg[e_id])
                pos = predictor(z[assoc[batch.src]], z[assoc[batch.dst]])
                neg = predictor(z[assoc[batch.src]], z[assoc[batch.neg_dst]])
                loss = criterion(pos, torch.ones_like(pos)) + criterion(neg, torch.zeros_like(neg))
                memory.update_state(batch.src, batch.dst, batch.t, batch.msg)
                neighbor.insert(batch.src, batch.dst)
                loss.backward()
                optimizer.step()
                memory.detach()
                return float(loss.detach())

            loss, elapsed = _timed_cuda(invoke)
            if step:
                losses.append(loss)
                times.append(elapsed)
        roots = {
            "memory": memory,
            "memory_source_messages": memory._msg_s_store,
            "memory_destination_messages": memory._msg_d_store,
            "neighbor": vars(neighbor),
            "gnn": gnn,
            "predictor": predictor,
            "optimizer": optimizer,
            "assoc": assoc,
        }
        return losses, roots, times

    losses_a, roots_a, times = branch()
    losses_b, roots_b, _ = branch()
    torch.testing.assert_close(torch.tensor(losses_a), torch.tensor(losses_b), rtol=1e-5, atol=1e-6)
    _assert_roots_close(roots_a, roots_b)
    inventory = _inventory(roots_a)
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "passed_deterministic_replay_only",
        "boundaries": 10,
        "outputs": {"losses": losses_a},
        "transition_ms": times,
        "inventory": inventory,
        "state_digest": _tensor_digest(roots_a),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "mutable Python message stores and dynamic neighbor-loader updates are outside current StateProgram",
    }


def run_botorch(_source: Path, _assets: Path) -> dict[str, Any]:
    from botorch import fit_gpytorch_mll
    from botorch.acquisition import qLogExpectedImprovement, qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.input import Normalize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.test_functions import Hartmann
    from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

    device, dtype = torch.device("cuda:0"), torch.double

    def branch():
        _seed_all(STUDY_SEED)
        objective_function = Hartmann(negate=True).to(device=device)
        noise_se = 0.25
        train_yvar = torch.tensor(noise_se**2, device=device, dtype=dtype)

        def constraint(x):
            return x.sum(dim=-1) - 3

        train_x = torch.rand(10, 6, device=device, dtype=dtype)
        train_obj = objective_function(train_x).unsqueeze(-1) + noise_se * torch.randn(10, 1, device=device, dtype=dtype)
        train_con = constraint(train_x).unsqueeze(-1) + noise_se * torch.randn(10, 1, device=device, dtype=dtype)

        def initialize(x, obj, con, state=None):
            model_obj = SingleTaskGP(x, obj, train_yvar.expand_as(obj), input_transform=Normalize(d=6)).to(x)
            model_con = SingleTaskGP(x, con, train_yvar.expand_as(con), input_transform=Normalize(d=6)).to(x)
            model = ModelListGP(model_obj, model_con)
            if state is not None:
                model.load_state_dict(state)
            return SumMarginalLogLikelihood(model.likelihood, model), model

        mll_ei, model_ei = initialize(train_x, train_obj, train_con)
        mll_nei, model_nei = initialize(train_x, train_obj, train_con)
        bounds = torch.tensor([[0.0] * 6, [1.0] * 6], device=device, dtype=dtype)
        def objective_callable(z, X=None):
            del X
            return z[..., 0]

        mc_objective = GenericMCObjective(objective_callable)
        best_values, times = [], []
        for step in range(11):
            def invoke():
                nonlocal train_x, train_obj, train_con, mll_ei, model_ei, mll_nei, model_nei
                fit_gpytorch_mll(mll_ei)
                fit_gpytorch_mll(mll_nei)
                sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
                qei = qLogExpectedImprovement(
                    model=model_ei,
                    best_f=(train_obj * (train_con <= 0).to(train_obj)).max(),
                    sampler=sampler,
                    objective=mc_objective,
                    constraints=[lambda z: z[..., 1]],
                )
                qnei = qLogNoisyExpectedImprovement(
                    model=model_nei,
                    X_baseline=train_x,
                    sampler=sampler,
                    objective=mc_objective,
                    constraints=[lambda z: z[..., 1]],
                )
                new_points = []
                for acquisition in (qei, qnei):
                    candidates, _ = optimize_acqf(
                        acquisition, bounds, q=3, num_restarts=10, raw_samples=512,
                        options={"batch_limit": 5, "maxiter": 200},
                    )
                    new_points.append(candidates.detach())
                new_x = torch.cat(new_points)
                new_obj = objective_function(new_x).unsqueeze(-1) + noise_se * torch.randn_like(new_x[:, :1])
                new_con = constraint(new_x).unsqueeze(-1) + noise_se * torch.randn_like(new_x[:, :1])
                train_x = torch.cat([train_x, new_x])
                train_obj = torch.cat([train_obj, new_obj])
                train_con = torch.cat([train_con, new_con])
                state_ei, state_nei = model_ei.state_dict(), model_nei.state_dict()
                mll_ei, model_ei = initialize(train_x, train_obj, train_con, state_ei)
                mll_nei, model_nei = initialize(train_x, train_obj, train_con, state_nei)
                feasible = train_obj.squeeze(-1) * (train_con.squeeze(-1) <= 0).to(train_obj)
                return float(feasible.max())

            best, elapsed = _timed_cuda(invoke)
            if step:
                best_values.append(best)
                times.append(elapsed)
        roots = {
            "train_x": train_x,
            "train_obj": train_obj,
            "train_con": train_con,
            "model_ei": model_ei,
            "model_nei": model_nei,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        }
        return best_values, roots, times

    values_a, roots_a, times = branch()
    values_b, roots_b, _ = branch()
    torch.testing.assert_close(torch.tensor(values_a), torch.tensor(values_b), rtol=1e-5, atol=1e-6)
    _assert_roots_close(roots_a, roots_b)
    inventory = _inventory(roots_a)
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "passed_deterministic_replay_only",
        "boundaries": 10,
        "outputs": {"best_feasible_objective": values_a},
        "transition_ms": times,
        "inventory": inventory,
        "state_digest": _tensor_digest(roots_a),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "SciPy-backed acquisition optimization, dynamic GP reconstruction, and QMC state are outside current StateProgram",
    }


def run_diffusion(_source: Path, _assets: Path) -> dict[str, Any]:
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = torch.device("cuda:0")
    revision = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

    def branch():
        _seed_all(STUDY_SEED)
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            revision=revision,
            torch_dtype=torch.float16,
        )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        latents: list[torch.Tensor] = []
        times: list[float] = []
        previous = time.perf_counter_ns()

        def callback(_pipe, _step, _timestep, kwargs):
            nonlocal previous
            torch.cuda.synchronize()
            now = time.perf_counter_ns()
            latents.append(kwargs["latents"].detach().clone())
            times.append((now - previous) / 1e6)
            previous = time.perf_counter_ns()
            return kwargs

        generator = torch.Generator(device=device).manual_seed(STUDY_SEED)
        previous = time.perf_counter_ns()
        with torch.no_grad():
            output = pipe(
                "a photograph of an astronaut riding a horse",
                num_inference_steps=10,
                guidance_scale=7.5,
                generator=generator,
                callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=["latents"],
                output_type="pt",
            ).images
        roots = {"final_latent": latents[-1], "scheduler_timesteps": pipe.scheduler.timesteps}
        image_digest = hashlib.sha256(output.detach().cpu().numpy().tobytes()).hexdigest()
        return latents, roots, times, image_digest

    latents_a, roots_a, times, image_a = branch()
    latents_b, roots_b, _times_b, image_b = branch()
    if len(latents_a) != 10 or image_a != image_b:
        raise AssertionError("DDIM deterministic replay differs")
    for left, right in zip(latents_a, latents_b):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
    inventory = _inventory(roots_a)
    return {
        "status": "unsupported_contract",
        "native_oracle_status": "passed_deterministic_replay_only",
        "boundaries": 10,
        "outputs": {"decoded_image_sha256": image_a},
        "transition_ms": times,
        "inventory": inventory,
        "state_digest": _tensor_digest(roots_a),
        "structural_opportunity": inventory["device_unique_storage_bytes"] >= 1024 * 1024,
        "contract_status": "unsupported_contract",
        "contract_reason": "UNet/text-encoder/VAE execution and scheduler control flow are outside current StateProgram",
        "text_note": "pipeline parameters are immutable Text and intentionally excluded from mutable continuation bytes",
    }


RUNNERS = {
    "rnn_word_lm": run_rnn,
    "emformer_online_asr": run_emformer,
    "sd15_ddim": run_diffusion,
    "dqn_cartpole": run_dqn,
    "pyg_tgn": run_tgn,
    "botorch_closed_loop": run_botorch,
}


def _source_receipt(workload: str, source_root: Path) -> dict[str, Any]:
    directory, expected = SOURCE_COMMITS[workload]
    checkout = source_root / directory
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise RuntimeError(f"source commit mismatch: {actual} != {expected}")
    status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    if status:
        raise RuntimeError(f"source checkout is dirty: {checkout}")
    tree = subprocess.check_output(["git", "-C", str(checkout), "ls-tree", "-r", "--full-tree", "HEAD"])
    return {
        "directory": directory,
        "commit": actual,
        "git_tree_listing_sha256": hashlib.sha256(tree).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True, choices=tuple(RUNNERS))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    receipt: dict[str, Any] = {
        "schema": "djinn-six-natural-gate-v1",
        "workload": args.workload,
        "protocol_commit": "2d0a544823732b96cef323f71f43b7969677c51d",
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command_argv": sys.argv,
        "study_seed": STUDY_SEED,
        "source": _source_receipt(args.workload, args.source_root),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started_unix_s": started,
    }
    try:
        directory = SOURCE_COMMITS[args.workload][0]
        result = RUNNERS[args.workload](args.source_root / directory, args.asset_root)
        receipt.update(result)
    except Exception as error:
        import traceback

        receipt.update(
            {
                "status": "reproduction_failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
    receipt["elapsed_s"] = time.time() - started
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] in {"passed_native_oracle", "unsupported_contract"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
