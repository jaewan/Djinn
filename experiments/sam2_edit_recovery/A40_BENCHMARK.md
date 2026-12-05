# SAM 2 recovery on the NVIDIA A40

**Native PyTorch provided recovery at a median of 27–28 ms per shirt correction on the A40.** Djinn passed the same recovery tests and took 684 ms with GPU-resident state and 896 ms with CPU offload. Its continuation restores and republishes the full SAM state for each successful edit.

| SAM placement | Worker | Alice correction, median ms (min–max) | Bob two-frame track, median ms | Alice reply replay, median ms | Peak GPU allocation, GiB |
|---|---|---:|---:|---:|---:|
| GPU-resident | Direct SAM | 24.6 (18.7–28.8) | 87.9 | — | 0.819 |
| GPU-resident | Native recovery | 27.2 (24.6–30.3) | 93.6 | 14.4 | 0.819 |
| GPU-resident | Djinn recovery | 684.3 (522.2–797.1) | 906.7 | 20.7 | 1.003 |
| CPU-offloaded | Direct SAM | 26.7 (23.7–28.4) | 91.6 | — | 0.806 |
| CPU-offloaded | Native recovery | 27.6 (23.3–33.5) | 95.8 | 12.2 | 0.806 |
| CPU-offloaded | Djinn recovery | 895.8 (698.3–920.8) | 972.6 | 20.9 | 1.048 |

Each cell summarizes 12 measured episodes across three fresh processes per worker and placement. The peak is the maximum PyTorch allocation seen anywhere in those measured episodes. All 696 measured requests succeeded, with every mask-bearing response checked against its placement’s isolated GPU reference. Raw client samples and per-offer allocation snapshots are stored alongside the summaries. [GPU-resident results](results/timing_resident/summary.json) · [CPU-offloaded results](results/timing_offloaded/summary.json)

Djinn took 25.2× the native median for a resident correction and 32.4× for an offloaded correction. The correctness traces recorded 497.5 MiB and 521.3 MiB, respectively, across the instrumented host-to-device and device-to-host copies for that edit. The persistent Djinn store remains on the GPU in both placements. These are counted transfer stages. Runtime also includes hashing, marshaling, and mask transport. A replay reads the stored response and avoids another decoder call. [Resident Djinn events](results/qualified_resident/comparison/djinn-1/events.jsonl) · [Offloaded Djinn events](results/qualified_offloaded/comparison/djinn-1/events.jsonl)

Breaking staging reference cycles reduced the resident peak from 1.360 to 0.819 GiB for native and from 1.668 to 1.003 GiB for Djinn. Under offload, native fell from 1.356 to 0.806 GiB and Djinn from 1.619 to 1.048 GiB. Every final measured episode returned to 311,256,576 allocated bytes after both sessions closed, matching direct SAM. The variation in Djinn’s correction times is visible in the ranges above. These measurements cover two single-object, two-frame sessions on one A40. They support the native implementation for this workload. Parking and recovery after worker death require different experiments.

## Qualification

The final source was `6c5b8a72f865211f752817b73522e7d388887618`. Each GPU placement passed 2,388 checks per native process and 2,394 per Djinn process, with two fresh processes per arm. The audits compare exact mask bytes and full-resolution logit hashes for both annotators and verify the decoder, commit, fault, transfer and replay events for the individual physical offers. [Resident audit](results/qualified_resident/audit.json) · [Offloaded audit](results/qualified_offloaded/audit.json)

The CPU reproduction on the final source matched the original probe and frozen oracle byte-for-byte. Both native processes passed 2,360 audit checks each and both Djinn processes passed 2,366 each. All 27 focused lifecycle, wire and auditor tests and 43 shared-runtime regressions passed. [Final CPU audit](results/qualified_cpu/audit.json) · [Run manifest](results/qualified_cpu/run_manifest.json)

## Reproduction

Run from the root of this worktree using the handoff Python and local model assets described in the [original CPU study](README.md). Each output directory must be new. The example assumes an idle physical GPU 0.

```bash
(
  set -e
  exec 8>/tmp/djinn-resource-locks/host-performance.lock
  flock -x 8
  exec 9>/tmp/djinn-resource-locks/gpu0.lock
  flock -x 9
  export CUDA_VISIBLE_DEVICES=0
  exp=experiments/sam2_edit_recovery
  out=$(mktemp -d)
  echo "$out"
  python -B "$exp/reproduce.py" --out "$out/cpu"
  for placement in resident offloaded; do
    flags=()
    if [[ $placement == offloaded ]]; then
      flags+=(--offload-video-to-cpu --offload-state-to-cpu)
    fi
    python -B "$exp/reproduce.py" --device cuda:0 --require-device A40 \
      --out "$out/$placement" "${flags[@]}"
    python -B "$exp/benchmark.py" --qualification "$out/$placement" \
      --out "$out/bench_$placement"
  done
)
```

## What changed

- A failed first Djinn open releases its private seed entries and unpublished lease before the same identity retries. A dispatch timeout returns `outcome_unknown`, allowing the caller to reconcile a later commit with the original attempt. Open sessions retain replies until explicit close within the life of the worker.
- Native revocation checks the named staged attempt. A delayed revoke cannot fence a different attempt or invalidate the close receipt.
- The client constructs mask receipts from bytes decoded from each successful mask response. The auditor joins worker activity to individual client offers, checks commit-before-drop order, counts decoder calls and commits for original and replay deliveries, and checks Bob’s device and per-offer allocation samples. The run manifest identifies the measured source files by SHA-256.
- The pinned upstream CPU-offload path launches a nonblocking device-to-host copy of the predicted masks, then consumes them on the CPU during preview resizing. In the first unsynchronized A40 oracle, three identical initial Alice edits returned foreground areas of 17,435, 17,426, and 8,659 pixels. A synchronized upstream oracle returned 17,435 each time. The independent offload oracle sets `CUDA_LAUNCH_BLOCKING=1`. All timed workers instead synchronize the producer stream at the two predictor methods that return offloaded state. The GPU-resident runs use the original predictor methods. The oracle also checks equality of repeated edit prefixes. [Original diagnostic](results/offload_diagnostic/unsynchronized_oracle.json) · [Synchronized diagnostic](results/offload_diagnostic/synchronized_oracle.json)

The first GPU campaign used source `0b29da1`. Its CPU trials and resident GPU trials passed. Both offloaded native trials failed one allocator consistency check on Bob’s tracking replay. The start sample read 664,635,904 bytes before the peak reset, while the subsequent measured peak was 547,192,832 bytes. All masks, logits and decoder counts passed. The measurement fix in `4958d41` resets the peak before sampling the start and reads the final current and peak counters from one allocator snapshot. The two GPU placements were rerun. The earlier resident timing is kept as a diagnostic. [Initial offload audit](results/review_offloaded/audit.json) · [Initial resident timing](results/benchmark_resident/summary.json)

A subsequent run exposed delayed tensor reclamation. Both the native container cloner and the Djinn tensor-table builder retained their own recursive function closures. A weak-reference test with cyclic GC disabled reproduced the retention after the caller dropped its snapshot. Source `6c5b8a7` breaks both closures at function exit, including on exceptions. The timed results below use that source. The matched earlier runs on `4958d41` provide the before measurements. [Earlier resident timing](results/a40_timing_resident/summary.json) · [Earlier offloaded timing](results/a40_timing_offloaded/summary.json)

## Measurement

The machine was an Intel Xeon Gold 6354 with one NVIDIA A40 (46,068 MiB visible, 300 W power limit, driver 560.35.03). The local environment used PyTorch 2.8.0 with CUDA 12.8, Python 3.13.12 and the pinned SAM 2.1 Hiera Tiny checkpoint. The optional SAM CUDA hole-filling extension was unavailable across all arms and oracles. The harness held the host-performance and GPU-0 locks.

The direct baseline invokes the pinned upstream predictor on mutable state and returns masks over the same TCP adapter. It measures successful edits and tracking. Native and Djinn also implement rollback, replay, and fencing. Each episode opens Alice and Bob, applies Alice’s initial point and shirt correction, edits and tracks Bob, retries Alice’s correction on the two recovery workers, tracks Alice, and closes both sessions. Each placement uses the same model weights, inputs, FP32 settings, reply format and oracle across all three arms.

Within each placement, three process blocks rotate the order of direct, native and Djinn. Every worker process runs two warm-up episodes followed by four measured episodes. The client times each serial offer from request serialization through parsing the reply on a fresh loopback connection. The server synchronizes CUDA and records PyTorch peak allocated memory per offer. The benchmark disables correctness-event logging, logit hashing, and injected failures. It verifies every delivered mask against the qualified GPU oracle after stopping the timer. GPU memory includes the shared model and live sessions. The measured peak excludes free blocks cached by the PyTorch allocator and allocations outside PyTorch.
