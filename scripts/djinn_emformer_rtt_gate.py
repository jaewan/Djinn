"""F10: Emformer streaming ASR through the registered-transition path.

DDR-1 step 4. This is the admission test. It runs the pinned Emformer RNN-T
streaming path twice from one post-warm-up state:

* the **native arm** — ten consecutive chunks decoded exactly as the upstream
  streaming API does, which is the arm the v2 gate already showed passes a
  complete pause/serialize/restore oracle;
* the **RTT arm** — the same ten chunks, where the entire continuation lives in
  a `PersistentStateStore` as a `djinn.continuation/v2` bundle and each boundary
  is a registered typed transition published through `compare_and_swap_many`.

Both arms consume byte-identical features, recorded from the native arm, so the
comparison isolates the continuation mechanism rather than the feature pipeline.

Admission requires the §6 comparison to pass on outputs, final state, metadata,
and alias signature. Until it does, `emformer_online_asr` stays
`unsupported_contract` and no comparative measurement is authorized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from djinn.core.continuation_bundle import TensorRef, build_continuation  # noqa: E402
from djinn.core.transition_registry import TransitionRegistry  # noqa: E402
from djinn.server.persistent_state_store import PersistentStateStore  # noqa: E402
from djinn.server.registered_transition import (  # noqa: E402
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)

ACCEPTANCE_SEED = 2026081521
N_BOUNDARIES = 10
BEAM_WIDTH = 10
SESSION = "emformer-f10"

# The registered transition closes over the pinned bundle's decoder. The model is
# immutable registered content, not continuation state -- that separation is why
# the movable continuation is ~5 MiB against ~298 MiB resident. A production
# registration would fold the model fingerprint into the transition identity;
# this gate pins the decoder by the bundle name recorded in the receipt.
_DECODER = None


def _decoder():
    if _DECODER is None:  # pragma: no cover - set by main()
        raise RuntimeError("decoder was not initialised")
    return _DECODER


# ---------------------------------------------------------------- structure


def to_refs(value: Any, tensors: dict[str, torch.Tensor], path: str) -> Any:
    """Replace tensors with TensorRefs, collecting them into `tensors`."""
    if isinstance(value, torch.Tensor):
        name = path
        tensors[name] = value
        return TensorRef(name)
    if isinstance(value, (list, tuple)):
        return [to_refs(item, tensors, f"{path}.{i}") for i, item in enumerate(value)]
    if isinstance(value, dict):
        return {k: to_refs(v, tensors, f"{path}.{k}") for k, v in value.items()}
    return value


def encode_continuation_state(state, hypos) -> tuple[dict, dict]:
    """Split the streaming state and beam into a tensor graph plus metadata."""
    tensors: dict[str, torch.Tensor] = {}
    meta = {
        "state": to_refs(state, tensors, "state"),
        "beam": [
            {
                "tokens": [int(t) for t in hypo[0]],
                "predictor_out": to_refs(hypo[1], tensors, f"beam.{i}.pred"),
                "pred_state": to_refs(hypo[2], tensors, f"beam.{i}.state"),
                "score": float(hypo[3]),
            }
            for i, hypo in enumerate(hypos)
        ],
    }
    return tensors, meta


def decode_continuation_state(metadata):
    """Rebuild the decoder's `state` and `hypothesis` arguments."""
    state = metadata["state"]
    hypos = [
        (entry["tokens"], entry["predictor_out"], entry["pred_state"], entry["score"])
        for entry in metadata["beam"]
    ]
    return state, hypos


# ---------------------------------------------------------------- transition


def emformer_stream_step(*, tensors, metadata, inputs):
    """One decoded audio chunk: the pinned upstream streaming transition."""
    state, hypos = decode_continuation_state(metadata)
    features = inputs["features"]
    length = inputs["length"]
    # Inference only: without this the decoder retains an autograd graph that
    # grows ~6.6 MiB per boundary without bound, against a true persistent state
    # of 5.2 MiB, and costs ~11% per boundary. `.eval()` does not disable graph
    # construction. See experiments/djinn_no_grad_fix_v1.md.
    with torch.no_grad():
        new_hypos, new_state = _decoder().infer(
            features, length, BEAM_WIDTH, state=state, hypothesis=hypos
        )
    next_tensors, next_meta = encode_continuation_state(new_state, new_hypos)
    return {
        "tensors": next_tensors,
        "metadata": next_meta,
        "outputs": {"tokens": [int(t) for t in new_hypos[0][0]]},
    }


IN_SCHEMA = {"features": "tensor", "length": "tensor"}
OUT_SCHEMA = {"tokens": {"kind": "list", "of": "int"}}


# ---------------------------------------------------------------- comparison


def alias_signature(tensors: dict[str, torch.Tensor]) -> dict:
    groups: dict[tuple[str, int], list[str]] = {}
    layouts: dict[str, list] = {}
    empty: list[str] = []
    for name in sorted(tensors):
        tensor = tensors[name]
        storage = tensor.untyped_storage()
        layouts[name] = [
            str(tensor.dtype), list(tensor.shape),
            list(tensor.stride()), tensor.storage_offset(),
        ]
        if storage.nbytes() == 0:
            empty.append(name)
            continue
        groups.setdefault((str(tensor.device), storage.data_ptr()), []).append(name)
    partition = sorted(tuple(sorted(v)) for v in groups.values())
    canonical = json.dumps(
        {"partition": [list(g) for g in partition], "layouts": layouts,
         "empty": sorted(empty)},
        sort_keys=True, separators=(",", ":"),
    )
    return {
        "storage_group_count": len(partition),
        "shared_storage_groups": [list(g) for g in partition if len(g) > 1],
        "zero_sized_tensor_count": len(empty),
        "digest": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def state_digest(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def compare_states(native: dict, rtt: dict) -> dict:
    if set(native) != set(rtt):
        return {
            "status": "MISMATCH",
            "detail": f"tensor sets differ: {sorted(set(native) ^ set(rtt))[:8]}",
        }
    for name in sorted(native):
        a, b = native[name], rtt[name]
        if a.dtype != b.dtype or a.shape != b.shape:
            return {"status": "MISMATCH", "detail": f"{name}: dtype/shape differ"}
        if a.dtype.is_floating_point:
            try:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            except AssertionError as exc:
                return {"status": "MISMATCH", "detail": f"{name}: {exc}"}
        elif not torch.equal(a, b):
            return {"status": "MISMATCH", "detail": f"{name}: values differ"}
    return {"status": "match"}


# ---------------------------------------------------------------- main


def main() -> int:
    global _DECODER
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torchaudio
    from torchaudio.utils import download_asset

    device = torch.device("cuda:0")
    torch.manual_seed(ACCEPTANCE_SEED)

    bundle_spec = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    fe = bundle_spec.get_streaming_feature_extractor()
    _DECODER = bundle_spec.get_decoder().to(device).eval()
    token_processor = bundle_spec.get_token_processor()

    wav_path = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    waveform, sample_rate = torchaudio.load(wav_path)
    if sample_rate != bundle_spec.sample_rate:
        waveform = torchaudio.functional.resample(
            waveform, sample_rate, bundle_spec.sample_rate
        )
    waveform = waveform.squeeze()
    seg = bundle_spec.segment_length * bundle_spec.hop_length
    ctx = bundle_spec.right_context_length * bundle_spec.hop_length

    def chunk(index: int) -> torch.Tensor:
        piece = waveform[index * seg : index * seg + seg + ctx]
        if piece.numel() < seg + ctx:
            piece = torch.nn.functional.pad(piece, (0, seg + ctx - piece.numel()))
        return piece

    record: dict[str, Any] = {
        "schema": "djinn-emformer-rtt-gate-v1",
        "falsifier": "F10",
        "seed": ACCEPTANCE_SEED,
        "beam_width": BEAM_WIDTH,
        "boundaries": N_BOUNDARIES,
        "bundle": "EMFORMER_RNNT_BASE_LIBRISPEECH",
        "torchaudio": torchaudio.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "speech_asset": str(wav_path),
    }

    # ---- warm-up (one chunk, excluded from the ten) ----
    feats, length = fe(chunk(0))
    with torch.no_grad():
        hypos, state = _DECODER.infer(feats.to(device), length.to(device), BEAM_WIDTH)
    warm_state, warm_hypos = state, hypos

    # Snapshot the post-warm-up continuation NOW. `infer` mutates its streaming
    # state tensors in place, so reading `warm_state` after the native arm has
    # run would read state the native arm had already advanced. Building the
    # bundle here copies the bytes out, which is exactly the isolation the
    # continuation contract provides.
    seed_tensors, seed_meta = encode_continuation_state(warm_state, warm_hypos)
    seed_bundle = build_continuation(
        session_id=SESSION,
        continuation_id="emformer",
        tensors=seed_tensors,
        metadata=seed_meta,
    )

    # ---- native arm: ten uninterrupted boundaries, recording the features ----
    native_tokens: list[list[int]] = []
    native_text: list[str] = []
    recorded: list[tuple[torch.Tensor, torch.Tensor]] = []
    n_state, n_hypos = warm_state, warm_hypos
    native_ms: list[float] = []
    for index in range(1, N_BOUNDARIES + 1):
        f, l = fe(chunk(index))
        f, l = f.to(device), l.to(device)
        recorded.append((f.clone(), l.clone()))
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        with torch.no_grad():
            n_hypos, n_state = _DECODER.infer(
                f, l, BEAM_WIDTH, state=n_state, hypothesis=n_hypos
            )
        torch.cuda.synchronize()
        native_ms.append((time.perf_counter_ns() - started) / 1e6)
        native_tokens.append([int(t) for t in n_hypos[0][0]])
        native_text.append(token_processor(n_hypos[0][0], lstrip=False))
    native_tensors, native_meta = encode_continuation_state(n_state, n_hypos)

    # ---- RTT arm: the same ten boundaries through the Djinn path ----
    store = PersistentStateStore(device=device)
    registry = TransitionRegistry()
    # The transition reads the module-global decoder, so that dependency is
    # declared through `binds` and folded into the derived identity rather than
    # left as an invisible coupling. Declared dependencies pin the wheels whose
    # code the transition actually executes.
    spec = registry.register(
        name="emformer_stream_step",
        implementation=emformer_stream_step,
        input_schema=IN_SCHEMA,
        output_schema=OUT_SCHEMA,
        dependencies=["torch", "torchaudio"],
        binds={"model": "EMFORMER_RNNT_BASE_LIBRISPEECH"},
    )
    # Protocol v2 §5.3 requires the restored arm to run in an independently
    # constructed runtime. The v2 Emformer adapter shared one decoder between
    # arms, which an audit correctly faulted; do not repeat it here. Build a
    # second decoder from the pinned bundle and run the RTT arm on that, so the
    # comparison cannot be satisfied by two arms sharing one object.
    _DECODER = bundle_spec.get_decoder().to(device).eval()
    record["independent_decoders"] = True

    state_ids, versions = seed_continuation(
        store, session_id=SESSION, bundle=seed_bundle
    )
    record["transition_identity"] = {
        "digest": spec.digest,
        "code_sha256": spec.code_sha256,
        "module": dict(spec.module),
        "dependencies": {k: dict(v) for k, v in spec.dependencies.items()},
        "binds": dict(spec.binds),
    }
    record["seed_continuation"] = {
        "charged_bytes": seed_bundle.charged_bytes,
        "unique_storage_count": len(seed_bundle.storages),
        "tensor_count": len(seed_bundle.tensors),
    }

    rtt_tokens: list[list[int]] = []
    rtt_ms: list[float] = []
    receipts: list[dict] = []
    for index, (f, l) in enumerate(recorded, start=1):
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        receipt = execute_registered_transition(
            store=store,
            registry=registry,
            request={
                "session_id": SESSION,
                "continuation_id": "emformer",
                "transition_id": f"boundary-{index}",
                "transition_digest": spec.digest,
                "schema_version": spec.schema_version,
                "continuation_states": state_ids,
                "expected_versions": versions,
                "inputs": {"features": f, "length": l},
            },
        )
        torch.cuda.synchronize()
        rtt_ms.append((time.perf_counter_ns() - started) / 1e6)
        versions = {sid: receipt["versions"][sid] for sid in state_ids.values()}
        rtt_tokens.append(receipt["outputs"]["tokens"])
        receipts.append(
            {
                "boundary": index,
                "versions": receipt["versions"],
                "continuation_version": receipt["continuation_version"],
                "charged_bytes": receipt["server_resource_receipt"][
                    "charged_continuation_bytes"
                ],
                "unique_storage_count": receipt["server_resource_receipt"][
                    "unique_storage_count"
                ],
            }
        )

    final_bundle = read_continuation(store, session_id=SESSION, state_ids=state_ids)
    from djinn.core.continuation_bundle import restore_continuation

    rtt_tensors, rtt_meta = restore_continuation(final_bundle, device=device)

    # ---- §6 comparison ----
    rtt_text = [token_processor(t, lstrip=False) for t in rtt_tokens]
    comparison = {
        "outputs_tokens": "match" if native_tokens == rtt_tokens else "MISMATCH",
        "outputs_text": "match" if native_text == rtt_text else "MISMATCH",
        "final_state": compare_states(native_tensors, rtt_tensors),
        "metadata_tokens": (
            "match"
            if [e["tokens"] for e in native_meta["beam"]]
            == [e["tokens"] for e in rtt_meta["beam"]]
            else "MISMATCH"
        ),
        "metadata_scores": (
            "match"
            if all(
                abs(a["score"] - b["score"]) < 1e-6
                for a, b in zip(native_meta["beam"], rtt_meta["beam"])
            )
            else "MISMATCH"
        ),
        "alias_native": alias_signature(native_tensors),
        "alias_rtt": alias_signature(rtt_tensors),
        "state_digest_native": state_digest(native_tensors),
        "state_digest_rtt": state_digest(rtt_tensors),
    }
    comparison["alias"] = (
        "match"
        if comparison["alias_native"]["digest"] == comparison["alias_rtt"]["digest"]
        else "MISMATCH"
    )
    passed = (
        comparison["outputs_tokens"] == "match"
        and comparison["outputs_text"] == "match"
        and comparison["final_state"]["status"] == "match"
        and comparison["metadata_tokens"] == "match"
        and comparison["metadata_scores"] == "match"
        and comparison["alias"] == "match"
    )

    record.update(
        {
            "transition_digest": spec.digest,
            "native_transcript": native_text,
            "rtt_transcript": rtt_text,
            "native_ms": native_ms,
            "rtt_ms": rtt_ms,
            "receipts": receipts,
            "comparison": comparison,
            "f10_passed": passed,
            "terminal_status": "admitted" if passed else "unsupported_contract",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"F10 passed: {passed}")
    for key in ("outputs_tokens", "outputs_text", "metadata_tokens", "metadata_scores", "alias"):
        print(f"  {key:18} {comparison[key]}")
    print(f"  {'final_state':18} {comparison['final_state']['status']}")
    if comparison["final_state"]["status"] != "match":
        print(f"    detail: {comparison['final_state']['detail'][:300]}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
