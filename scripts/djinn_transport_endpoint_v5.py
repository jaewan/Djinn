"""Qualified transport endpoint, frozen design v5.

Implements `experiments/djinn_transport_endpoint_v5.md` exactly. The v1/v2
endpoint subtracted two separately measured block medians, so machine drift
between the blocks entered the estimate at full weight and six repeats under
identical code spanned 13.6%-43.0% of the idle interval.

The fix is pairing. Both arms are alive at once with independent decoders and
independent state chains, a feature pre-pass removes the need for either arm to
run first in order to feed the other, and at each boundary the two arms run
back-to-back in a seeded random order. Drift then lands on both arms of a pair
and cancels in the difference.

Three modes, and the first two exist to validate the instrument before it is
allowed to decide anything:

* ``null``  -- arm B is a second *native* decoder. True difference 0 ms.
* ``spike`` -- arm B is a second native decoder plus a calibrated 20 ms delay.
* ``djinn`` -- arm B is the registered-transition path. The real measurement,
  authorised only once null and spike pass.

One process is one repeat. `--aggregate` bootstraps over run files.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as stats
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import djinn_emformer_rtt_gate as gate  # noqa: E402
from djinn.core.continuation_bundle import build_continuation, restore_continuation  # noqa: E402
from djinn.core.transition_registry import TransitionRegistry  # noqa: E402
from djinn.server.persistent_state_store import PersistentStateStore  # noqa: E402
from djinn.server.registered_transition import (  # noqa: E402
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)

# ----------------------------------------------------- frozen constants (§7)
WARMUP_BOUNDARIES = 5
MEASURED_BOUNDARIES = 16
REPEATS = 9
SPIKE_MS = 20.0
PRELOAD_SECONDS = 3.0
ORDER_SEED = 20260816
BOOTSTRAP_SEED = 20260816
BOOTSTRAP_RESAMPLES = 10000
SLOT_SEED = 20260816          # v4: which decoder occupies slot A, per run
DRIFT_TOLERANCE = 0.15        # v4: reject runs whose arm A departs >15%
IDLE_MS = 123.6
PROCEED_MS = 30.9
STOP_MS = 61.8
# v5: the null gate no longer demands zero bias -- it demands a bias small and
# stable enough to SUBTRACT. Requiring zero made v4's correction machinery dead
# code. Thresholds are set from the 30.9 ms decision resolution, not from the
# ~0.1 ms observed values (9x and 5x margins respectively).
NULL_MAX_ABS_MS = 1.0
NULL_MAX_HALFWIDTH_MS = 0.5
PRECISION_MAX_HALFWIDTH_MS = 5.0
SPIKE_BAND_MS = (18.0, 22.0)

SESSION = "emformer-endpoint-v3"


def _gpu_state() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip().split(",")
        return {"sm_mhz": float(out[0]), "mem_mhz": float(out[1]),
                "temp_c": float(out[2]), "power_w": float(out[3])}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"error": str(exc)}


def _try_lock_clocks() -> dict:
    """Attempt to pin SM clocks. Records the outcome either way (§E3)."""
    try:
        done = subprocess.run(["nvidia-smi", "-lgc", "1740,1740"],
                              capture_output=True, text=True, timeout=60)
        return {"attempted": True, "locked": done.returncode == 0,
                "detail": (done.stdout + done.stderr).strip()[:300]}
    except Exception as exc:
        return {"attempted": True, "locked": False, "detail": str(exc)[:300]}


def _release_clocks() -> str:
    """Undo a successful lock. Clock locks persist device-wide until reset, so
    leaving one set would silently alter every later job on this machine."""
    try:
        done = subprocess.run(["nvidia-smi", "-rgc"], capture_output=True,
                              text=True, timeout=60)
        return "released" if done.returncode == 0 else "release failed"
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"release error: {exc}"


def _preload(device: torch.device, seconds: float) -> None:
    """Bring clocks off idle before measuring. The A40 sits at 0 MHz at rest."""
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        # Deliberately NOT feeding the product back in: repeated scaled matmuls
        # decay toward denormals, which changes the arithmetic being timed.
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
    torch.cuda.synchronize()


def _infer_nograd(decoder, features, length, state, hypos):
    """Decode one chunk with graph construction off.

    Both arms use this, so the fix cannot bias the paired difference. Without
    it the decoder retains an autograd graph growing ~6.6 MiB per boundary,
    which made memory rise monotonically through every run this harness has
    ever produced.
    """
    with torch.no_grad():
        return decoder.infer(features, length, gate.BEAM_WIDTH,
                             state=state, hypothesis=hypos)


def _time_call(fn) -> tuple[float, Any]:
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - started) / 1e6, result


# ------------------------------------------------------------------ one run


def run_once(mode: str, output: Path, run_index: int = 0) -> int:
    import torchaudio
    from torchaudio.utils import download_asset

    device = torch.device("cuda:0")
    torch.manual_seed(gate.ACCEPTANCE_SEED)

    spec_bundle = torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH
    fe = spec_bundle.get_streaming_feature_extractor()
    token_processor = spec_bundle.get_token_processor()

    wav_path = download_asset(
        "tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
    )
    waveform, sample_rate = torchaudio.load(wav_path)
    if sample_rate != spec_bundle.sample_rate:
        waveform = torchaudio.functional.resample(
            waveform, sample_rate, spec_bundle.sample_rate
        )
    waveform = waveform.squeeze()
    seg = spec_bundle.segment_length * spec_bundle.hop_length
    ctx = spec_bundle.right_context_length * spec_bundle.hop_length
    total = WARMUP_BOUNDARIES + MEASURED_BOUNDARIES

    def chunk(index: int) -> torch.Tensor:
        piece = waveform[index * seg : index * seg + seg + ctx]
        if piece.numel() < seg + ctx:
            piece = torch.nn.functional.pad(piece, (0, seg + ctx - piece.numel()))
        return piece

    available = (waveform.numel() - ctx) // seg
    if total > available:
        raise SystemExit(f"need {total} chunks, asset provides {available}")

    # ---- E1: feature pre-pass. No decoding; both arms consume these bytes. ----
    features = []
    for index in range(total):
        f, l = fe(chunk(index))
        features.append((f.to(device), l.to(device)))

    record: dict[str, Any] = {
        "schema": "djinn-transport-endpoint-v5",
        "protocol": "experiments/djinn_transport_endpoint_v5.md",
        "mode": mode,
        "warmup_boundaries": WARMUP_BOUNDARIES,
        "measured_boundaries": MEASURED_BOUNDARIES,
        "beam_width": gate.BEAM_WIDTH,
        "spike_ms": SPIKE_MS if mode == "spike" else None,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "speech_asset": str(wav_path),
        "chunks_available": int(available),
        "run_index": run_index,
    }

    first = spec_bundle.get_decoder().to(device).eval()
    second = spec_bundle.get_decoder().to(device).eval()
    # v4 change 1: randomise which decoder occupies slot A. v3 randomised the
    # order within each pair but never the slot, so arm A was always the
    # first-constructed and first-warmed decoder -- which is where its -0.147 ms
    # systematic bias came from. Impossible in djinn mode, where arm B must be
    # the Djinn path; there the bias is subtracted instead (change 2).
    swap = random.Random(SLOT_SEED + run_index).random() < 0.5 and mode != "djinn"
    decoder_a, decoder_b = (second, first) if swap else (first, second)
    record["slot_swapped"] = swap

    # ---- E3: clock lock attempt, then preload ----
    record["clock_lock"] = _try_lock_clocks()
    _preload(device, PRELOAD_SECONDS)
    record["gpu_at_start"] = _gpu_state()

    # ---- warm-up: each arm advances its own chain (§E4, discarded not deleted)
    warm_a_ms, warm_b_ms = [], []
    state_a = hypos_a = None
    for index in range(WARMUP_BOUNDARIES):
        f, l = features[index]
        ms, out = _time_call(
            lambda: _infer_nograd(decoder_a, f, l, state_a, hypos_a)
        )
        hypos_a, state_a = out
        warm_a_ms.append(ms)

    # Snapshot immediately: `infer` mutates streaming state in place, so the
    # bundle must be built before arm A advances any further.
    seed_tensors, seed_meta = gate.encode_continuation_state(state_a, hypos_a)
    seed_bundle = build_continuation(
        session_id=SESSION, continuation_id="emformer",
        tensors=seed_tensors, metadata=seed_meta,
    )

    state_b = hypos_b = None
    store = registry = spec = None
    state_ids = versions = None
    if mode == "djinn":
        # Arm B restores from arm A's snapshot -- the comparison the gate makes.
        gate._DECODER = decoder_b
        store = PersistentStateStore(device=device)
        registry = TransitionRegistry()
        spec = registry.register(
            name="emformer_stream_step",
            implementation=gate.emformer_stream_step,
            input_schema=gate.IN_SCHEMA, output_schema=gate.OUT_SCHEMA,
            dependencies=["torch", "torchaudio"],
            binds={"model": "EMFORMER_RNNT_BASE_LIBRISPEECH"},
        )
        state_ids, versions = seed_continuation(
            store, session_id=SESSION, bundle=seed_bundle
        )
        record["transition_digest"] = spec.digest
    else:
        # Controls: arm B is a second native chain with its own warm-up.
        for index in range(WARMUP_BOUNDARIES):
            f, l = features[index]
            ms, out = _time_call(
                lambda: _infer_nograd(decoder_b, f, l, state_b, hypos_b)
            )
            hypos_b, state_b = out
            warm_b_ms.append(ms)

    record["warmup_discarded_ms"] = {"arm_a": warm_a_ms, "arm_b": warm_b_ms}

    # ---- E2: paired, interleaved, order-randomised measurement ----
    rng = random.Random(ORDER_SEED)
    a_ms, b_ms, diffs, orders = [], [], [], []
    tokens_a, tokens_b = [], []

    for step in range(MEASURED_BOUNDARIES):
        index = WARMUP_BOUNDARIES + step
        f, l = features[index]

        def do_a():
            nonlocal hypos_a, state_a
            hypos_a, state_a = _infer_nograd(decoder_a, f, l, state_a, hypos_a)
            return hypos_a

        def do_b():
            nonlocal hypos_b, state_b, versions
            if mode == "djinn":
                receipt = execute_registered_transition(
                    store=store, registry=registry,
                    request={
                        "session_id": SESSION, "continuation_id": "emformer",
                        "transition_id": f"boundary-{index}",
                        "transition_digest": spec.digest,
                        "schema_version": spec.schema_version,
                        "continuation_states": state_ids,
                        "expected_versions": versions,
                        "inputs": {"features": f, "length": l},
                    },
                )
                versions = {s: receipt["versions"][s] for s in state_ids.values()}
                return receipt["outputs"]["tokens"]
            hypos_b, state_b = _infer_nograd(decoder_b, f, l, state_b, hypos_b)
            if mode == "spike":
                time.sleep(SPIKE_MS / 1000.0)
            return hypos_b

        a_first = rng.random() < 0.5
        orders.append("AB" if a_first else "BA")
        if a_first:
            ta, ra = _time_call(do_a)
            tb, rb = _time_call(do_b)
        else:
            tb, rb = _time_call(do_b)
            ta, ra = _time_call(do_a)

        a_ms.append(ta)
        b_ms.append(tb)
        diffs.append(tb - ta)
        tokens_a.append([int(t) for t in ra[0][0]])
        tokens_b.append(rb if mode == "djinn" else [int(t) for t in rb[0][0]])

    record["gpu_at_end"] = _gpu_state()
    if record["clock_lock"].get("locked"):
        record["clock_lock"]["reset"] = _release_clocks()
    record["arm_a_ms"] = a_ms
    record["arm_b_ms"] = b_ms
    record["paired_diff_ms"] = diffs
    record["pair_order"] = orders
    record["run_median_diff_ms"] = stats.median(diffs)

    # ---- correctness ----
    if mode == "djinn":
        final_bundle = read_continuation(store, session_id=SESSION, state_ids=state_ids)
        b_tensors, b_meta = restore_continuation(final_bundle, device=device)
        a_tensors, a_meta = gate.encode_continuation_state(state_a, hypos_a)
        text_a = [token_processor(t, lstrip=False) for t in tokens_a]
        text_b = [token_processor(t, lstrip=False) for t in tokens_b]
        comparison = {
            "outputs_tokens": "match" if tokens_a == tokens_b else "MISMATCH",
            "outputs_text": "match" if text_a == text_b else "MISMATCH",
            "final_state": gate.compare_states(a_tensors, b_tensors),
            "metadata_tokens": (
                "match"
                if [e["tokens"] for e in a_meta["beam"]]
                == [e["tokens"] for e in b_meta["beam"]] else "MISMATCH"
            ),
            "metadata_scores": (
                "match"
                if all(abs(x["score"] - y["score"]) < 1e-6
                       for x, y in zip(a_meta["beam"], b_meta["beam"])) else "MISMATCH"
            ),
            "alias_a": gate.alias_signature(a_tensors),
            "alias_b": gate.alias_signature(b_tensors),
        }
        comparison["alias"] = (
            "match" if comparison["alias_a"]["digest"] == comparison["alias_b"]["digest"]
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
        record["comparison"] = comparison
        record["f10_passed"] = passed
    else:
        # The controls run identical code in both arms, so the two chains must
        # agree exactly. If they do not, the control is not a control.
        record["control_arms_agree"] = tokens_a == tokens_b
        record["f10_passed"] = None

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"mode={mode} run median paired diff = {record['run_median_diff_ms']:.2f} ms "
          f"(arm_a med {stats.median(a_ms):.2f}, arm_b med {stats.median(b_ms):.2f})")
    return 0


# ---------------------------------------------------------------- aggregate


def _bootstrap_ci(values: list[float]) -> tuple[float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    medians = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        medians.append(stats.median(rng.choices(values, k=n)))
    medians.sort()
    lo = medians[int(0.025 * BOOTSTRAP_RESAMPLES)]
    hi = medians[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    return lo, hi


def _drift_partition(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split runs on arm-A departure from the across-run median (v4 change 3).

    Pairing cancels additive drift but not multiplicative drift: a run whose
    machine was k times slower reports a difference k times larger, because
    subtracting two quantities both scaled by k leaves a difference scaled by k.
    The null control cannot see this -- its true difference is zero and zero
    scales to zero -- so it is rejected structurally instead.
    """
    arm_a = [stats.median(r["arm_a_ms"]) for r in runs]
    reference = stats.median(arm_a)
    kept, rejected = [], []
    for run, value in zip(runs, arm_a):
        ratio = value / reference if reference else 1.0
        run["_arm_a_median_ms"] = round(value, 3)
        run["_drift_ratio"] = round(ratio, 4)
        (rejected if abs(ratio - 1.0) > DRIFT_TOLERANCE else kept).append(run)
    return kept, rejected


def _analyse(values: list[float], bias: float, bias_half: float) -> dict:
    """Bootstrap, then apply the measured slot bias (v4 change 2).

    The bias is SUBTRACTED, not merely reported. Its sign is negative, so the
    correction makes T larger -- the conservative direction, which is the right
    one for a systematic error that was discovered rather than predicted.
    """
    point = stats.median(values) - bias
    lo, hi = _bootstrap_ci(values)
    lo, hi = lo - bias, hi - bias
    half = (hi - lo) / 2.0
    # The null's own uncertainty is independent of this run's spread.
    half = (half ** 2 + bias_half ** 2) ** 0.5
    mid = (lo + hi) / 2.0
    return {
        "point_estimate_ms": round(point, 3),
        "ci95_ms": [round(mid - half, 3), round(mid + half, 3)],
        "ci_halfwidth_ms": round(half, 3),
        "spread_ms": round(max(values) - min(values), 3),
        "pct_of_idle": round(point / IDLE_MS * 100, 2),
    }


def _verdict(analysis: dict) -> str:
    lo, hi = analysis["ci95_ms"]
    if hi <= PROCEED_MS:
        return "PROCEED"
    if lo > STOP_MS:
        return "STOP"
    if lo > PROCEED_MS and hi <= STOP_MS:
        return "AMBIGUOUS"
    return "INDETERMINATE"


def aggregate(run_files: list[Path], output: Path,
              null_summary: Path | None = None) -> int:
    runs = [json.loads(p.read_text()) for p in sorted(run_files)]
    if not runs:
        raise SystemExit("no run files")
    mode = runs[0]["mode"]
    values = [r["run_median_diff_ms"] for r in runs]
    point = stats.median(values)
    lo, hi = _bootstrap_ci(values)
    half = (hi - lo) / 2.0

    summary = {
        "schema": "djinn-transport-endpoint-v3-summary",
        "protocol": "experiments/djinn_transport_endpoint_v3.md",
        "mode": mode,
        "repeats": len(runs),
        "run_medians_ms": [round(v, 3) for v in values],
        "point_estimate_ms": round(point, 3),
        "ci95_ms": [round(lo, 3), round(hi, 3)],
        "ci_halfwidth_ms": round(half, 3),
        "spread_ms": round(max(values) - min(values), 3),
        "pct_of_idle": round(point / IDLE_MS * 100, 2),
    }

    if mode == "null":
        checks = {
            # v5: bias must be SMALL and STABLE, not zero. "CI covers zero" was
            # the right detector and the wrong gate -- see the protocol for the
            # five mechanism hypotheses tested and excluded.
            "bias_within_1ms": abs(point) <= NULL_MAX_ABS_MS,
            "bias_stable_halfwidth_within_0p5ms": half <= NULL_MAX_HALFWIDTH_MS,
            "precision_halfwidth_within_5ms": half <= PRECISION_MAX_HALFWIDTH_MS,
        }
        summary["qualification"] = checks
        summary["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    elif mode == "spike":
        checks = {
            "recovers_spike_in_band": SPIKE_BAND_MS[0] <= point <= SPIKE_BAND_MS[1],
        }
        summary["expected_ms"] = SPIKE_MS
        summary["recovery_error_ms"] = round(point - SPIKE_MS, 3)
        summary["qualification"] = checks
        summary["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    else:
        bias = bias_half = 0.0
        if null_summary is not None:
            null = json.loads(null_summary.read_text())
            if null.get("mode") != "null":
                raise SystemExit("--null-summary is not a null control summary")
            if null.get("verdict") != "PASS":
                raise SystemExit("null control did not PASS; no decision run counts")
            bias = null["point_estimate_ms"]
            bias_half = null["ci_halfwidth_ms"]
        summary["bias_correction_ms"] = bias
        summary["bias_halfwidth_ms"] = bias_half

        kept, rejected = _drift_partition(runs)
        summary["drift_rejected"] = [
            {"run_index": r.get("run_index"), "arm_a_median_ms": r["_arm_a_median_ms"],
             "drift_ratio": r["_drift_ratio"], "diff_ms": r["run_median_diff_ms"]}
            for r in rejected
        ]
        summary["drift_tolerance"] = DRIFT_TOLERANCE

        all_runs = _analyse(values, bias, bias_half)
        summary["analysis_all_runs"] = all_runs | {"verdict": _verdict(all_runs)}
        if kept and len(kept) != len(runs):
            kept_a = _analyse([r["run_median_diff_ms"] for r in kept], bias, bias_half)
            summary["analysis_drift_rejected"] = kept_a | {"verdict": _verdict(kept_a)}
        else:
            summary["analysis_drift_rejected"] = summary["analysis_all_runs"]

        # v5: the correction must not be what decides the band. Report the
        # uncorrected verdict too; if subtracting a ~0.1 ms bias moves the
        # answer across a 30.9 ms threshold, the correction is doing too much
        # work and the honest output is a non-answer.
        uncorrected = _analyse(values, 0.0, 0.0)
        summary["analysis_uncorrected"] = uncorrected | {"verdict": _verdict(uncorrected)}

        summary.update(all_runs)
        summary["all_f10_passed"] = all(r.get("f10_passed") for r in runs)
        v1 = summary["analysis_all_runs"]["verdict"]
        v2 = summary["analysis_drift_rejected"]["verdict"]
        v3 = summary["analysis_uncorrected"]["verdict"]
        if v1 != v3:
            v2 = "INDETERMINATE"
        # A verdict is returned only if both analyses agree. That removes all
        # discretion from the drift threshold, which was chosen after a 34%
        # outlier had already been observed.
        verdict = v1 if v1 == v2 else "INDETERMINATE"
        summary["verdict"] = verdict if summary["all_f10_passed"] else "STOP"

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("null", "spike", "djinn"))
    parser.add_argument("--run-index", type=int, default=0,
                        help="v4: seeds slot assignment so the slot bias averages out")
    parser.add_argument("--null-summary", type=Path,
                        help="v4: null control summary whose median is subtracted")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate", nargs="*", type=Path)
    args = parser.parse_args()
    if args.aggregate:
        return aggregate(args.aggregate, args.output, args.null_summary)
    if not args.mode:
        parser.error("--mode is required unless --aggregate is given")
    return run_once(args.mode, args.output, args.run_index)


if __name__ == "__main__":
    raise SystemExit(main())
