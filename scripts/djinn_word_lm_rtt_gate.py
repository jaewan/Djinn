"""F11: `rnn_word_lm` training through the registered-transition path.

Implements `experiments/djinn_f11_word_lm_rtt_v1.md`.

F10 admitted Emformer, whose model is immutable registered content and whose
continuation carries 4.5 MiB of streaming state. This is the harder case: the
transition **trains**, so every parameter is mutable state and the continuation
carries the model itself (~53 MiB). It exercises three things F10 never did — a
payload dominated by parameters, LSTM flat weights where several parameters may
share one storage, and gradients, which are recomputed each step and must
therefore *not* be carried.

Both arms run from one shared post-warm-up state, and the RTT arm builds its own
model rather than copying the native one, so the comparison cannot be satisfied
by two arms sharing an object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import (  # noqa: E402
    TensorRef,
    build_continuation,
    restore_continuation,
)
from djinn.core.transition_registry import TransitionRegistry  # noqa: E402
from djinn.server.persistent_state_store import PersistentStateStore  # noqa: E402
from djinn.server.registered_transition import (  # noqa: E402
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)
from djinn_emformer_rtt_gate import (  # noqa: E402
    alias_signature,
    compare_states,
    state_digest,
)

ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
SESSION = "wordlm-f11"

# Registered content: bound, never carried. Set by main().
_MODEL = None          # module skeleton the transition loads parameters into
_TRAIN_DATA = None
_CRITERION = None
_BPTT = 35
_LR = 20.0
_CLIP = 0.25


def _bound():
    if _MODEL is None:  # pragma: no cover - set by main()
        raise RuntimeError("registered content was not initialised")
    return _MODEL, _TRAIN_DATA, _CRITERION


IN_SCHEMA: dict[str, Any] = {}
OUT_SCHEMA = {"loss": "float"}


def word_lm_train_step(*, tensors, metadata, inputs):
    """One training boundary: forward, backward, clip, in-place SGD.

    The carried parameters are loaded into the bound skeleton under `no_grad`,
    which is what lets a plain tensor graph stand in for an `nn.Module`. What
    comes back out is the updated parameters and the detached hidden pair.
    Gradients are deliberately absent from the return: they are recomputed every
    step and are not state, so carrying them would inflate the continuation and
    make the identity depend on a derivative.
    """
    model, train_data, criterion = _bound()
    step = int(metadata["step"])

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(tensors[f"param.{name}"])
    hidden = (tensors["hidden.h"], tensors["hidden.c"])

    index = step * _BPTT
    length = min(_BPTT, len(train_data) - 1 - index)
    data = train_data[index : index + length]
    target = train_data[index + 1 : index + 1 + length].reshape(-1)

    model.zero_grad()
    hidden = tuple(item.detach() for item in hidden)
    output, hidden = model(data, hidden)
    loss = criterion(output, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), _CLIP)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(parameter.grad, alpha=-_LR)

    # NOT `.clone()`. An nn.LSTM holds its eight parameters in one cuDNN flat
    # weight buffer, and cloning gives each its own storage -- destroying the
    # alias partition while leaving every value identical, so outputs and state
    # still compare equal and only the topology axis catches it. This project
    # has already been bitten by exactly this once, in the DQN adapter (v3 memo
    # O1). Caller isolation is the bundle's job: `build_continuation` copies the
    # bytes out, so returning views here is safe and is what preserves sharing.
    next_tensors = {
        f"param.{name}": parameter.detach()
        for name, parameter in model.named_parameters()
    }
    next_tensors["hidden.h"] = hidden[0].detach()
    next_tensors["hidden.c"] = hidden[1].detach()
    return {
        "tensors": next_tensors,
        "metadata": {
            "step": step + 1,
            "params": sorted(name for name, _ in model.named_parameters()),
            "hidden": [TensorRef("hidden.h"), TensorRef("hidden.c")],
        },
        "outputs": {"loss": float(loss.detach())},
    }


def _state_tensors(model, hidden) -> dict[str, torch.Tensor]:
    tensors = {
        f"param.{name}": parameter.detach()
        for name, parameter in model.named_parameters()
    }
    tensors["hidden.h"] = hidden[0].detach()
    tensors["hidden.c"] = hidden[1].detach()
    return tensors


def main() -> int:
    global _MODEL, _TRAIN_DATA, _CRITERION
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/six_natural_sources_v2_40e42b9"),
    )
    args = parser.parse_args()

    root = args.source_root / "examples" / "word_language_model"
    sys.path.insert(0, str(root))
    try:
        import importlib.util

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        model_source = load("upstream_word_lm_model", root / "model.py")
        data_source = load("upstream_word_lm_data", root / "data.py")
    finally:
        sys.path.pop(0)

    device = torch.device("cuda:0")
    torch.manual_seed(ACCEPTANCE_SEED)
    torch.cuda.manual_seed_all(ACCEPTANCE_SEED)

    corpus = data_source.Corpus(str(root / "data" / "wikitext-2"))
    batch_size = 20
    raw = corpus.train
    count = raw.size(0) // batch_size
    train_data = (
        raw.narrow(0, 0, count * batch_size).view(batch_size, -1).t().contiguous().to(device)
    )
    ntokens = len(corpus.dictionary)
    criterion = torch.nn.NLLLoss()

    def build_model():
        return model_source.RNNModel("LSTM", ntokens, 200, 200, 2, 0.0, False).to(device)

    def native_transition(model, hidden, step):
        index = step * _BPTT
        length = min(_BPTT, len(train_data) - 1 - index)
        data = train_data[index : index + length]
        target = train_data[index + 1 : index + 1 + length].reshape(-1)
        model.zero_grad()
        hidden = tuple(item.detach() for item in hidden)
        output, hidden = model(data, hidden)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), _CLIP)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(parameter.grad, alpha=-_LR)
        return hidden, float(loss.detach())

    record: dict[str, Any] = {
        "schema": "djinn-wordlm-rtt-gate-v1",
        "falsifier": "F11",
        "protocol": "experiments/djinn_f11_word_lm_rtt_v1.md",
        "seed": ACCEPTANCE_SEED,
        "boundaries": N_BOUNDARIES,
        "workload": "rnn_word_lm",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "ntokens": ntokens,
        "hyperparameters": {"bptt": _BPTT, "lr": _LR, "clip": _CLIP,
                            "batch_size": batch_size},
    }

    # ---- one shared warm-up transition, excluded from the ten ----
    native_model = build_model()
    hidden = native_model.init_hidden(batch_size)
    hidden, _ = native_transition(native_model, hidden, 0)

    # Snapshot NOW: the transition mutates parameters in place, so a bundle built
    # later would capture state the native arm had already advanced.
    seed_tensors = _state_tensors(native_model, hidden)
    seed_meta = {
        "step": 1,
        "params": sorted(name for name, _ in native_model.named_parameters()),
        "hidden": [TensorRef("hidden.h"), TensorRef("hidden.c")],
    }
    seed_bundle = build_continuation(
        session_id=SESSION, continuation_id="wordlm",
        tensors=seed_tensors, metadata=seed_meta,
    )
    record["seed_continuation"] = {
        "charged_bytes": seed_bundle.charged_bytes,
        "unique_storage_count": len(seed_bundle.storages),
        "tensor_count": len(seed_bundle.tensors),
    }

    # ---- native arm ----
    native_losses = []
    for boundary in range(1, N_BOUNDARIES + 1):
        hidden, loss = native_transition(native_model, hidden, boundary)
        native_losses.append(loss)
    native_tensors = _state_tensors(native_model, hidden)

    # ---- RTT arm: independently constructed model (protocol §3) ----
    _MODEL = build_model()
    _TRAIN_DATA = train_data
    _CRITERION = criterion
    record["independent_models"] = _MODEL is not native_model

    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    spec = registry.register(
        name="word_lm_train_step",
        implementation=word_lm_train_step,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
        dependencies=["torch"],
        binds={
            "model_module_sha256": hashlib.sha256((root / "model.py").read_bytes()).hexdigest(),
            "corpus_sha256": hashlib.sha256(
                (root / "data" / "wikitext-2" / "train.txt").read_bytes()
            ).hexdigest(),
            "bptt": str(_BPTT), "lr": str(_LR), "clip": str(_CLIP),
        },
    )
    state_ids, versions = seed_continuation(store, session_id=SESSION, bundle=seed_bundle)
    record["transition_identity"] = {
        "digest": spec.digest,
        "code_sha256": spec.code_sha256,
        "binds": dict(spec.binds),
    }

    rtt_losses, receipts = [], []
    for boundary in range(1, N_BOUNDARIES + 1):
        receipt = execute_registered_transition(
            store=store, registry=registry,
            request={
                "session_id": SESSION, "continuation_id": "wordlm",
                "transition_id": f"boundary-{boundary}",
                "transition_digest": spec.digest,
                "schema_version": spec.schema_version,
                "continuation_states": state_ids,
                "expected_versions": versions,
                "inputs": {},
            },
        )
        versions = {sid: receipt["versions"][sid] for sid in state_ids.values()}
        rtt_losses.append(receipt["outputs"]["loss"])
        receipts.append({
            "boundary": boundary,
            "charged_bytes": receipt["server_resource_receipt"]["charged_continuation_bytes"],
            "unique_storage_count": receipt["server_resource_receipt"]["unique_storage_count"],
        })

    final_bundle = read_continuation(store, session_id=SESSION, state_ids=state_ids)
    rtt_tensors, rtt_meta = restore_continuation(final_bundle, device=device)

    # ---- comparison, six axes ----
    gradient_leak = sorted(n for n in rtt_tensors if "grad" in n.lower())
    comparison = {
        "outputs": "match" if native_losses == rtt_losses else "MISMATCH",
        "final_state": compare_states(native_tensors, rtt_tensors),
        "metadata_step": "match" if rtt_meta["step"] == N_BOUNDARIES + 1 else "MISMATCH",
        "alias_native": alias_signature(native_tensors),
        "alias_rtt": alias_signature(rtt_tensors),
        "no_gradient_state": "match" if not gradient_leak else f"MISMATCH: {gradient_leak}",
        "state_digest_native": state_digest(native_tensors),
        "state_digest_rtt": state_digest(rtt_tensors),
    }
    comparison["alias"] = (
        "match" if comparison["alias_native"]["digest"] == comparison["alias_rtt"]["digest"]
        else "MISMATCH"
    )
    passed = (
        comparison["outputs"] == "match"
        and comparison["final_state"]["status"] == "match"
        and comparison["metadata_step"] == "match"
        and comparison["alias"] == "match"
        and comparison["no_gradient_state"] == "match"
    )

    record.update({
        "native_losses": native_losses,
        "rtt_losses": rtt_losses,
        "receipts": receipts,
        "comparison": comparison,
        "f11_passed": passed,
        "terminal_status": "admitted" if passed else "unsupported_contract",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    print(f"F11 passed: {passed}")
    for key in ("outputs", "metadata_step", "alias", "no_gradient_state"):
        print(f"  {key:18} {comparison[key]}")
    print(f"  {'final_state':18} {comparison['final_state']['status']}")
    if comparison["final_state"]["status"] != "match":
        print(f"    detail: {comparison['final_state']['detail'][:300]}")
    print(f"  continuation: {seed_bundle.charged_bytes/1024**2:.2f} MiB over "
          f"{len(seed_bundle.storages)} storages, {len(seed_bundle.tensors)} tensors")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
