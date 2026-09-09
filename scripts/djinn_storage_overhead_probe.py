"""Where does per-storage continuation overhead actually go?

Diagnostic only. It measures and attributes; it changes nothing and asserts no
verdict. It exists because the two previous transport experiments each froze an
allowed set against a *guessed* bottleneck and were wrong both times -- v1 blamed
copies (~2 ms of ~55), v2 blamed the hash primitive (blake2b turned out slower).
The qualified v3 endpoint puts ~20 of the remaining 34 ms in per-storage work
rather than in bulk data movement. This script finds out what that work is,
before anything is frozen.

Method, deliberately two-track because each track lies in a different direction:

* **cProfile** over a real boundary cycle ranks call sites, but its per-call
  overhead inflates exactly the many-small-calls pattern under investigation, so
  it is used for *ordering* only.
* **Micro-benchmarks** replay each suspected primitive at the real multiplicity
  and real sizes to get *magnitudes* that cProfile cannot be trusted for.

The subject is the real Emformer continuation (124 storage groups, 20 zero-sized
tensors, rich beam metadata), not a synthetic stand-in, because the synthetic
profiler's uniform shapes hide precisely the metadata and small-storage costs at
issue.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import statistics as stats
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import djinn_emformer_rtt_gate as gate  # noqa: E402
import djinn.core.continuation_bundle as cb  # noqa: E402
from djinn.server.registered_transition import (  # noqa: E402
    join_continuation,
    split_continuation,
)

WARMUP_BOUNDARIES = 5
REPEATS = 30


def build_real_continuation(device: torch.device):
    """The actual Emformer continuation after five boundaries."""
    import torchaudio
    from torchaudio.utils import download_asset

    spec = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    fe = spec.get_streaming_feature_extractor()
    decoder = spec.get_decoder().to(device).eval()

    wav = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    waveform, sample_rate = torchaudio.load(wav)
    if sample_rate != spec.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, spec.sample_rate)
    waveform = waveform.squeeze()
    seg = spec.segment_length * spec.hop_length
    ctx = spec.right_context_length * spec.hop_length

    state = hypos = None
    for index in range(WARMUP_BOUNDARIES):
        piece = waveform[index * seg : index * seg + seg + ctx]
        if piece.numel() < seg + ctx:
            piece = torch.nn.functional.pad(piece, (0, seg + ctx - piece.numel()))
        f, l = fe(piece)
        hypos, state = decoder.infer(
            f.to(device), l.to(device), gate.BEAM_WIDTH, state=state, hypothesis=hypos
        )
    return gate.encode_continuation_state(state, hypos)


def _median_ms(call, repeats=REPEATS, sync=False):
    for _ in range(3):
        call()
    samples = []
    for _ in range(repeats):
        if sync:
            torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        if sync:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return round(stats.median(samples), 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda:0")

    tensors, metadata = build_real_continuation(device)
    bundle = cb.build_continuation(
        session_id="probe", continuation_id="emformer",
        tensors=tensors, metadata=metadata,
    )
    manifest, payload = split_continuation(bundle)

    shape = {
        "tensor_count": len(tensors),
        "storage_count": len(bundle.storages),
        "payload_bytes": len(bundle.payload),
        "manifest_bytes": len(manifest),
        "zero_byte_storages": sum(1 for e in bundle.storages if e["nbytes"] == 0),
        "storage_nbytes_median": int(stats.median(e["nbytes"] for e in bundle.storages)),
        "storage_nbytes_max": max(e["nbytes"] for e in bundle.storages),
        "cuda_storages": sum(1 for e in bundle.storages if e["device_class"] == "cuda"),
    }

    # ---- stage magnitudes (no profiler attached) ----
    stages = {
        "build": _median_ms(lambda: cb.build_continuation(
            session_id="probe", continuation_id="emformer",
            tensors=tensors, metadata=metadata), sync=True),
        "split": _median_ms(lambda: split_continuation(bundle)),
        "join": _median_ms(lambda: join_continuation(manifest, payload)),
        "validate": _median_ms(lambda: cb.validate_continuation(bundle)),
        "restore": _median_ms(lambda: cb.restore_continuation(bundle, device=device), sync=True),
        "materialize": _median_ms(
            lambda: cb.materialize_continuation(bundle, device=device), sync=True),
    }

    # ---- component micro-benchmarks at the real multiplicity ----
    n_storages = len(bundle.storages)
    sizes = [int(e["nbytes"]) for e in bundle.storages]
    src_tensors = [cb._storage_view(tensors[t["name"]])
                   for t in bundle.tensors[:1]]  # touch to warm the path
    del src_tensors

    # canonical header serialisation, called once per build/validate/split/join
    header_once = _median_ms(lambda: cb._canonical_header(
        session_id=bundle.session_id, continuation_id=bundle.continuation_id,
        version=bundle.version, storages=bundle.storages, tensors=bundle.tensors,
        metadata=bundle.metadata, generators_consumed=bundle.generators_consumed,
        unknown=bundle.unknown))

    # metadata encode/decode over the real beam structure
    meta_encode = _median_ms(lambda: cb._encode_metadata(
        metadata, frozenset(tensors), "$"))

    # per-storage device->host copies at the real sizes
    assembled = torch.empty(len(bundle.payload), dtype=torch.uint8)
    views = []
    offset = 0
    for name in sorted(tensors):
        pass
    # Rebuild the same source views the builder uses, in bundle order.
    by_storage = {}
    for tspec in bundle.tensors:
        by_storage.setdefault(tspec["storage_id"], tspec["name"])
    order = [by_storage[e["storage_id"]] for e in bundle.storages]
    views = [cb._storage_view(tensors[n]) for n in order]

    def copy_all():
        pos = 0
        for view, size in zip(views, sizes):
            if size:
                assembled[pos:pos + size].copy_(view)
            pos += size

    def copy_bulk():
        # What one contiguous transfer of the same bytes would cost.
        total = sum(sizes)
        big = torch.empty(total, dtype=torch.uint8, device=device)
        assembled[:total].copy_(big)

    per_storage_copies = _median_ms(copy_all, sync=True)
    single_bulk_copy = _median_ms(copy_bulk, sync=True)

    # per-storage allocation on device (what restore does)
    def alloc_all():
        return [torch.empty(size, dtype=torch.uint8, device=device) for size in sizes]

    per_storage_alloc = _median_ms(alloc_all, sync=True)

    # per-tensor view reconstruction (set_ / as_strided), the other N-scaled cost
    protos = alloc_all()
    storage_index = {e["storage_id"]: i for i, e in enumerate(bundle.storages)}

    def rebuild_views():
        out = {}
        for tspec in bundle.tensors:
            base = protos[storage_index[tspec["storage_id"]]]
            t = torch.empty(0, dtype=cb.resolve_torch_dtype(tspec["dtype"]), device=device)
            t.set_(base.untyped_storage(), tspec["storage_offset"],
                   tuple(tspec["shape"]), tuple(tspec["stride"]))
            out[tspec["name"]] = t
        return out

    per_tensor_views = _median_ms(rebuild_views, sync=True)

    components = {
        "canonical_header_once_ms": header_once,
        "metadata_encode_ms": meta_encode,
        f"per_storage_d2h_copies_x{n_storages}_ms": per_storage_copies,
        "single_bulk_copy_same_bytes_ms": single_bulk_copy,
        f"per_storage_device_alloc_x{n_storages}_ms": per_storage_alloc,
        f"per_tensor_view_rebuild_x{len(bundle.tensors)}_ms": per_tensor_views,
    }

    # ---- cProfile for ordering only ----
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(10):
        b = cb.build_continuation(session_id="probe", continuation_id="emformer",
                                  tensors=tensors, metadata=metadata)
        m, p = split_continuation(b)
        j = join_continuation(m, p)
        cb.materialize_continuation(j, device=device)
    profiler.disable()
    buf = io.StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats("tottime").print_stats(22)
    profile_text = buf.getvalue()

    record = {
        "schema": "djinn-storage-overhead-probe-v1",
        "note": "diagnostic only; cProfile used for ordering, micro-benchmarks for magnitude",
        "shape": shape,
        "stage_ms": stages,
        "components_ms": components,
        "cprofile_tottime_top": profile_text,
    }
    print(json.dumps({k: record[k] for k in ("shape", "stage_ms", "components_ms")}, indent=2))
    print(profile_text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
