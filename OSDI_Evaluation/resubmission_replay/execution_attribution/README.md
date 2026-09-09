# R9-AC: bounded execution attribution

This diagnoses the resident-GPT2 execution gap. It is not a replacement for the
switching campaign, a publication timing campaign, or a runtime optimization.

The prospective protocol is `protocol.py`. One public worker owns one pinned
GPT2 model, one ring allocation, and its ordinary compute stream throughout.
Every call uses the same 23 input IDs, greedy G50, disabled EOS stopping, eager
FP16 attention, `no_grad`, and unchanged parameter `requires_grad` flags.

The only selected factor is the synchronous decode body:

- P: the real production `run_generation_loop`.
- B: the independent baseline's `ordinary_greedy.__wrapped__`, stripping its
  inference-mode decorator only. No `HostImage` is constructed. Its returned
  IDs/logits/KV are adapted to the same production response contract.

The exact order is warm P, warm B, timed P/B/B/P, profiled P, profiled B. All
eight calls traverse the real GPU-free client and worker and close their session
before the next selector command. Copy observers remain physically disabled;
copy counts are UNEVALUATED, not zero. The common top-level forward observer
records the actual 50 calls, shapes, contexts and stream handle, without a
per-forward device synchronization or retained tensor references.

The two final calls use Torch CPU/CUDA profiling plus cProfile. Their timings
are explicitly excluded from all timing vectors. Raw Chrome traces, complete
operator aggregates, CUDA device events and Python call statistics are retained.
Missing CUDA data fails profile qualification; it is never reduced to zero
kernel work. Inclusive operator times overlap and must not be summed as latency.
Body and return-adapter intervals are separate: production already performs its
accounting inside its body, so compare common public endpoints as well.

No R9-AB helper or runtime file is edited. New process-scoped adapters reuse the
old acquisition/client paths: source-snapshot augmentation, canonical result
grouping (the helper's raw result is preserved), and a replacement control class
through the existing explicitly enabled harness seam. Every substitution is
restored in `finally`; no Torch mode context spans `await`.

CPU verification:

```
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -B -m pytest \
  OSDI_Evaluation/resubmission_replay/execution_attribution/test_r9ac_attribution.py -q
```

Main alone schedules GPU acquisition, under the existing external process guard:

```
python -B OSDI_Evaluation/resubmission_replay/execution_attribution/probe.py run \
  --reference artifacts/resubmission/20260909_r9ab_native_v1 \
  --out artifacts/resubmission/<fresh-r9ac-capture> --i-have-gpu-approval
```

Run requires a fresh directory, free fixed diagnostic ports and a verified native
capture. Both outputs and failures are preserved; source and reference manifests
are sealed. Do not edit source or run competing GPU jobs during acquisition.
