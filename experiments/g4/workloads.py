"""Native workload construction, shared by both G4 arms.

**Not counted in either arm.** G4 v2 §3 excludes "the native workload" from both
numerators, and this file is exactly that: it loads the pinned upstream
`word_language_model` sources and the pinned torchaudio Emformer bundle and hands
back live objects. Both arms build their state from the same code so the
comparison isolates the continuation mechanism, not the model.

The word-LM hyperparameters and seed are copied from
`scripts/djinn_word_lm_rtt_gate.py` so Arm D's imported transition sees exactly
the constants it was written against.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

SOURCE_ROOT = Path(
    "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/six_natural_sources_v2_40e42b9"
)
WORD_LM_ROOT = SOURCE_ROOT / "examples" / "word_language_model"

ACCEPTANCE_SEED = 2026081521
BPTT = 35
LR = 20.0
CLIP = 0.25
BATCH_SIZE = 20
BEAM_WIDTH = 10


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class WordLM:
    model: torch.nn.Module
    train_data: torch.Tensor
    criterion: torch.nn.Module
    hidden: tuple
    ntokens: int
    build_model: object
    binds: dict


def build_word_lm(device: torch.device, *, warm_up: bool = True) -> WordLM:
    sys.path.insert(0, str(WORD_LM_ROOT))
    try:
        model_source = _load("upstream_word_lm_model", WORD_LM_ROOT / "model.py")
        data_source = _load("upstream_word_lm_data", WORD_LM_ROOT / "data.py")
    finally:
        sys.path.pop(0)

    torch.manual_seed(ACCEPTANCE_SEED)
    torch.cuda.manual_seed_all(ACCEPTANCE_SEED)

    corpus = data_source.Corpus(str(WORD_LM_ROOT / "data" / "wikitext-2"))
    raw = corpus.train
    count = raw.size(0) // BATCH_SIZE
    train_data = (
        raw.narrow(0, 0, count * BATCH_SIZE)
        .view(BATCH_SIZE, -1)
        .t()
        .contiguous()
        .to(device)
    )
    ntokens = len(corpus.dictionary)
    criterion = torch.nn.NLLLoss()

    def build_model():
        return model_source.RNNModel(
            "LSTM", ntokens, 200, 200, 2, 0.0, False
        ).to(device)

    model = build_model()
    hidden = model.init_hidden(BATCH_SIZE)
    binds = {
        "model_module_sha256": hashlib.sha256(
            (WORD_LM_ROOT / "model.py").read_bytes()
        ).hexdigest(),
        "corpus_sha256": hashlib.sha256(
            (WORD_LM_ROOT / "data" / "wikitext-2" / "train.txt").read_bytes()
        ).hexdigest(),
        "bptt": str(BPTT),
        "lr": str(LR),
        "clip": str(CLIP),
    }
    lm = WordLM(model, train_data, criterion, hidden, ntokens, build_model, binds)
    if warm_up:
        # One transition, excluded from the measured boundaries, exactly as the
        # F11 gate does: both arms start from the same post-warm-up state.
        native_word_lm_step(lm, 0)
    return lm


def native_word_lm_step(lm: WordLM, step: int) -> float:
    """The upstream training step, verbatim from the F11 gate's native arm."""
    index = step * BPTT
    length = min(BPTT, len(lm.train_data) - 1 - index)
    data = lm.train_data[index : index + length]
    target = lm.train_data[index + 1 : index + 1 + length].reshape(-1)
    lm.model.zero_grad()
    hidden = tuple(item.detach() for item in lm.hidden)
    output, hidden = lm.model(data, hidden)
    loss = lm.criterion(output, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lm.model.parameters(), CLIP)
    with torch.no_grad():
        for parameter in lm.model.parameters():
            parameter.add_(parameter.grad, alpha=-LR)
    lm.hidden = hidden
    return float(loss.detach())


@dataclass
class Emformer:
    decoder: object
    features: list
    state: object
    hypos: object
    token_processor: object
    binds: dict


def build_emformer(device: torch.device, *, n_chunks: int = 14) -> Emformer:
    import torchaudio
    from torchaudio.utils import download_asset

    torch.manual_seed(ACCEPTANCE_SEED)
    spec = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    fe = spec.get_streaming_feature_extractor()
    decoder = spec.get_decoder().to(device).eval()
    token_processor = spec.get_token_processor()

    wav = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    waveform, sample_rate = torchaudio.load(wav)
    if sample_rate != spec.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, spec.sample_rate)
    waveform = waveform.squeeze()
    seg = spec.segment_length * spec.hop_length
    ctx = spec.right_context_length * spec.hop_length

    features = []
    for index in range(n_chunks):
        piece = waveform[index * seg : index * seg + seg + ctx]
        if piece.numel() < seg + ctx:
            piece = torch.nn.functional.pad(piece, (0, seg + ctx - piece.numel()))
        f, l = fe(piece)
        features.append((f.to(device), l.to(device)))

    with torch.no_grad():
        hypos, state = decoder.infer(features[0][0], features[0][1], BEAM_WIDTH)
    return Emformer(
        decoder, features[1:], state, hypos, token_processor,
        {"model": "EMFORMER_RNNT_BASE_LIBRISPEECH"},
    )
