# Five-cut white-box replay preparation

**Later execution:** R9-AF's separate actual-role package now qualifies the
selected13B five-cut functional matrix on A40; see
[the R9-AF record](../RESULTS_R9AF_20260909.md). This CPU package and its launch
restrictions remain unchanged. The remaining-work list below records the CPU
preparation handoff; master§14.49 contains the current next dependency.

This package implements the CPU preparation selected in the
[work order](../model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md).
It does **not** qualify Llama-2-13B, GPU placement, a real client/worker, or a
performance comparison. The actual profile intentionally refuses launch until
its checkpoint, input and resource prerequisites are resolved; even a successful
preparation check is not permission or evidence to launch it.

## Run the bounded CPU gate

From the repository root, use the pinned environment and a fresh output path:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
  -m OSDI_Evaluation.resubmission_replay.whitebox_13b.run_cpu \
  --out artifacts/resubmission/<fresh-capture> --tests
```

`--dry-run` imports no Torch, constructs no model, creates no output and reports
the unresolved actual profile. `prepare --help` exposes local-only checkpoint
and input preparation. No helper downloads weights or upgrades dependencies.
An optional `--context-capture <sealed-R9AE-context-directory>` re-reduces the
earlier diagnostic on CPU with the current stricter checker; it preserves the
original capture and records both identities. It is not a new timing run.

## What the integrated gate exercises

One seeded random 40-layer Llama, width 32, vocabulary 128, seven tokens, FP32:
completed-layer cuts 1/10/20/30/39; identity, final-token donor replacement and
identity again. All 75 complete outputs are saved. The production continuation
executor and an independent retained-state implementation are compared with
independent full-forward hooks. Actual module visits, immutable current and
separate authoritative host images, ownership refusals, cleanup, and the new
public algorithm through modeled transport are checked. The standalone reducer
imports neither acquisition nor Djinn execution helpers.

Current capture semantics finish the initial full forward before publishing a
checkpoint. This is not early-stop execution. Diagnostic content hashes are
outside individual stage clocks. Lifecycle statistics describe current state
and explicitly exclude separate retained host images; they are not complete
host-memory accounting. CPU copies, modeled phase calls and weak-reference
cleanup are not measurements of physical GPU offload or reclamation.

## Remaining actual-model work, in order

1. Materialize an authorized immutable Llama-2-13B snapshot and tokenizer;
   submitted revision remains unknown. Freeze exactly 2048 recipient/donor IDs,
   masks, positions and their construction before observing outcomes.
2. Validate complete parameter/input identity and resource limits. The selected
   matrix alone saves 75 × 250 MiB = 18.31 GiB of FP32 output payloads, before
   file overhead, sources, state and public captures. Nominal weight fit does
   not qualify full-forward peak memory or shared-machine fit.
3. Finish actual-model native/retained GPU role launchers and observations, then
   the real public worker/client driver and independent worker observations.
   The current executable acquisition deliberately accepts only the tiny CPU
   fixture; `run_public_case` plus `DjinnTransport` is a tested seam, not a
   qualified actual-model service launcher. Extend the independent reduction
   for actual observations, never relabel CPU evidence as physical evidence.
4. Start with one-cut correctness and memory qualification, then all five cuts,
   common complete CPU-output endpoints, capable retained-state service and
   bounded timing. Keep the two native repetitions as correctness controls;
   large repeated campaigns are not needed for the first decision.

Use `na1` only for bounded functional GPU work after checking its environment,
checkpoint and actual peer headroom. Do not disturb peers. Performance belongs
on the idle local A40 under the existing exclusive guard. No transparency
redesign, speculative runtime optimization or new application search is a
prerequisite for this original-evaluation replay.
