# Native SAM 2 lifecycle harness

`sam2_native.py` measures the official predictor lifecycle: model load, session
initialization, an initial point annotation, bounded propagation, an explicit
correction, bounded propagation again, reset, and close. Video frames are always
offloaded to CPU. `--offload-state` selects the official state-offload baseline.

Run latency and diagnostic modes as separate fresh processes. Diagnostic mode
walks session containers recursively, deduplicates tensor storage (including
views), separates model weights/buffers from private session state, and records
CUDA allocator counters. That walk is deliberately absent from latency mode.

```bash
python OSDI_Evaluation/application_lifecycle/sam2_native.py \
  --sam2-repo /path/to/sam2 \
  --model-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --checkpoint /path/to/sam2.1_hiera_large.pt \
  --video /path/to/jpeg_frames \
  --initial-frame 0 --initial-point 210 350 1 \
  --correction-frame 0 --correction-point 210 350 1 \
  --correction-point 250 220 1 --frame-count 16 \
  --mode latency --output results/sam2_latency.json

python OSDI_Evaluation/application_lifecycle/sam2_native.py \
  --sam2-repo /path/to/sam2 \
  --model-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --checkpoint /path/to/sam2.1_hiera_large.pt \
  --video /path/to/jpeg_frames \
  --initial-frame 0 --initial-point 210 350 1 \
  --correction-frame 0 --correction-point 210 350 1 \
  --correction-point 250 220 1 \
  --frame-count 16 --mode diagnostic \
  --output results/sam2_diagnostic.json
```

Repeat either command with `--offload-state` for the official CPU-state variant.
Points use original-video pixel coordinates; labels are SAM labels (1 positive,
0 negative). The supplied annotations are explicit experiment inputs and are not
represented as a human interaction trace.

This frame-0 refinement is the fixed documented notebook interaction, applied
after the first bounded propagation; it is not selected from live results. For
the later official example, use `--correction-frame 150 --correction-point 82
410 0` and a frame count that reaches it.

The JSON stores full binary-mask SHA-256 hashes and small statistics, not masks. Phase times include CUDA
synchronization and requested statistic extraction, so work is complete at each
boundary. Unique-storage totals describe live tensors reachable from the model or
session containers; CUDA allocator reservation can exceed them because of cached
or transient allocations. The harness does not measure process RSS, non-tensor
Python objects, data-loader/native allocations, transfer bytes, energy, or a
multi-session capacity/queueing workload.

## Recorded A40 screen

Results and the go/no-go decision are in
`artifacts/application_lifecycle_20260921/REVIEW.md`. This is a native feasibility
screen, not a Djinn adapter or transparent framework execution qualification.

`run_native_screen.py` creates a new output directory, freezes harness sources,
records commands/logs, and reverses arm order on alternating repetitions. Use the
existing asset directory containing `sam2/`, `checkpoints/` and `videos/`:

```bash
python OSDI_Evaluation/application_lifecycle/run_native_screen.py \
  --assets /path/to/sam2_assets --out /path/to/new_capture \
  --mode latency --arms resident offload phase offload_phase offload_drop_cache \
  --repeat 2 --synchronize-offload-consolidation
```

The default screen uses all 200 bedroom frames, then the official frame150
negative correction and 50 further frames. `--scenario same_frame_refinement`
instead uses one propagation frame and the official frame0 two-positive-click
refinement; it tests the cost of discarding a cache that would otherwise hit.

`--phase-park` is a native experimental graph mover, not Djinn. It preserves
storage/view geometry and existing CPU placement. `--drop-idle-cache` instead
discards the recomputable last-frame cache. Its cost depends on the next frame.

The pinned upstream CPU-offload path returned a stale immediate correction mask
in the recorded acquisition. `--synchronize-offload-consolidation` enables an
explicit harness-only producer-stream fence before CPU consolidation. It does
not edit the installed SAM2 source. Failed unfenced controls are preserved.

The model inventory includes ordinary module tensor attributes because SAM2
stores substantial positional caches outside registered parameters/buffers.
Session close retains the shared model. Final model/allocator cleanup is separate.

`analyze.py` checks exact requested frame sets and every annotation/propagation
binary mask against a reference. It supports these fixed 200-frame bedroom
interactions; it is not a general video-quality evaluator. Descriptive ranges
from a few episodes are not tail percentiles or an application SLO.

The auditor now requires the expected matrix explicitly: supply `--arms resident
offload phase offload_phase offload_drop_cache --repeat 2` for the original main
campaign, or `--arms offload offload_drop_cache --repeat 3` for same-frame runs.
It checks workload configuration, exact output sets, arm policies and successful
command records. See `artifacts/application_lifecycle_audit_20260921/REVIEW.md`
for the subsequent accounting investigation and stricter re-audit.

New harness acquisitions include state handoff and reference release inside park
and restore timings. Old frozen acquisitions timed copy/reconstruction only;
their timings must not be silently relabeled. The new endpoint does not force
cyclic GC and is not a whole-process memory reclamation guarantee.
