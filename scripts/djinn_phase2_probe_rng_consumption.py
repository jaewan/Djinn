"""Which of the four oracle-passing transitions actually CONSUME RNG?

The v2 oracle compared RNG digests and they matched, which proves determinism,
not consumption. A transition that never draws does not need RNG in the
continuation contract. Measure it directly: snapshot every generator, run one
transition, snapshot again, report which generators advanced.
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path("/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/six_natural_sources_v2_40e42b9")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos/scripts")

from djinn_six_natural_workloads_v2 import (  # noqa: E402
    ACCEPTANCE_SEED, import_file, seed_all, _load_dqn_definitions, Transition,
)

DEV = torch.device("cuda:0")


def gens():
    return {
        "python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        "numpy": hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest(),
        "torch_cpu": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        "torch_cuda": hashlib.sha256(
            b"".join(s.numpy().tobytes() for s in torch.cuda.get_rng_state_all())
        ).hexdigest(),
    }


def diff(before, after):
    return sorted(k for k in before if before[k] != after[k])


OUT = {}


def probe_rnn():
    root = SRC / "examples" / "word_language_model"
    sys.path.insert(0, str(root))
    try:
        ms = import_file("wlm_model", root / "model.py")
        ds = import_file("wlm_data", root / "data.py")
    finally:
        sys.path.pop(0)
    seed_all(ACCEPTANCE_SEED)
    corpus = ds.Corpus(str(root / "data" / "wikitext-2"))
    raw = corpus.train
    bsz, bptt = 20, 35
    n = raw.size(0) // bsz
    data_all = raw.narrow(0, 0, n * bsz).view(bsz, -1).t().contiguous().to(DEV)
    model = ms.RNNModel("LSTM", len(corpus.dictionary), 200, 200, 2, 0.0, False).to(DEV)
    crit = torch.nn.NLLLoss()
    hidden = model.init_hidden(bsz)

    def step(h, i):
        d = data_all[i * bptt: i * bptt + bptt]
        t = data_all[i * bptt + 1: i * bptt + 1 + bptt].reshape(-1)
        model.zero_grad()
        h = tuple(x.detach() for x in h)
        out, h = model(d, h)
        loss = crit(out, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-20.0)
        return h

    hidden = step(hidden, 0)
    before = gens()
    hidden = step(hidden, 1)
    return {"advanced": diff(before, gens()), "note": "dropout=0.0 per frozen config"}


def probe_emformer():
    import torchaudio
    from torchaudio.utils import download_asset
    seed_all(ACCEPTANCE_SEED)
    b = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    fe = b.get_streaming_feature_extractor()
    dec = b.get_decoder().to(DEV).eval()
    wav = download_asset("tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav")
    w, sr = torchaudio.load(wav)
    if sr != b.sample_rate:
        w = torchaudio.functional.resample(w, sr, b.sample_rate)
    w = w.squeeze()
    seg = b.segment_length * b.hop_length
    ctx = b.right_context_length * b.hop_length
    state = hyp = None

    def step(i, state, hyp):
        f, l = fe(w[i * seg: i * seg + seg + ctx])
        hypos, state = dec.infer(f.to(DEV), l.to(DEV), 10, state=state, hypothesis=hyp)
        return state, hypos

    state, hyp = step(0, state, hyp)
    before = gens()
    state, hyp = step(1, state, hyp)
    return {"advanced": diff(before, gens()), "note": "beam search is top-k, not sampled"}


def probe_dqn():
    import gymnasium as gym
    tut = SRC / "tutorials" / "intermediate_source" / "reinforcement_q_learning.py"
    defs = _load_dqn_definitions(tut)
    DQN, ReplayMemory = defs["DQN"], defs["ReplayMemory"]
    seed_all(ACCEPTANCE_SEED)
    env = gym.make("CartPole-v1")
    env.action_space.seed(ACCEPTANCE_SEED)
    obs, _ = env.reset(seed=ACCEPTANCE_SEED)
    net = DQN(len(obs), env.action_space.n).to(DEV)
    steps = 0

    def select(state):
        nonlocal steps
        s = random.random()
        eps = 0.01 + (0.9 - 0.01) * math.exp(-1.0 * steps / 2500)
        steps += 1
        if s > eps:
            with torch.no_grad():
                return net(state).max(1).indices.view(1, 1)
        return torch.tensor([[env.action_space.sample()]], device=DEV, dtype=torch.long)

    state = torch.tensor(obs, dtype=torch.float32, device=DEV).unsqueeze(0)
    select(state)
    before = gens()
    select(state)
    env.step(0)
    return {"advanced": diff(before, gens()), "note": "epsilon-greedy draw + action_space.sample"}


for name, fn in [("rnn_word_lm", probe_rnn), ("emformer_online_asr", probe_emformer),
                 ("dqn_cartpole", probe_dqn)]:
    try:
        OUT[name] = fn()
    except Exception as exc:
        OUT[name] = {"error": f"{type(exc).__name__}: {exc}"}

json.dump(OUT, sys.stdout, indent=2)
print()
