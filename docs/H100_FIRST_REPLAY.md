# Bounded first H100 replay

This procedure retains the actual13B functional and timing contracts. A CPU
profile or successful installation does not qualify H100 numerics or performance.
Historical A40 receipts stay unchanged. Work on a short-lived topic branch and
freeze source before acquiring any references or qualification captures.

Install the isolated Python 3.11/cu128 environment and run the focused checks in
`REPRODUCING.md`. The additional portability checks are
`tests/test_exclusive_replay_guard.py` and
`OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/test_prepare_h100.py`.
The actual and timing packages contain the focused producer, reducer and
admission tests; run these before acquisition, not the full repository suite.

Use the existing `whitebox_13b_actual.materialize_13b` entry point with a local
credential JSON containing `HUGGINGFACE_API_KEY`, an explicit cache directory,
and a fresh output directory. Credentials must never enter source, logs or chat.
It selects only the ten required files of `meta-llama/Llama-2-13b-hf` revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` (26,034,162,834 bytes).
Existing cache bytes still require pinned inventory and payload verification.

Before preparation, create a JSON hardware profile using
`whitebox_13b_actual.prepare_actual.observe_h100(UUID, STORAGE_PATH)` and
`support.write_json(FRESH_PATH, profile)` in a CPU-only `python -B` process.
Then use `prepare_actual --download-receipt ... --hardware-profile ... --out ...`.
All artifact paths must be absolute and below the profiled storage. Preparation
requires at least 72 GiB available RAM and 96 GiB free evidence storage after
materialization. Check disk again before subsequent acquisitions; those floors
are not reservations. Keep mutable caches outside sealed capture directories.

The selected envelope keeps Text at 26 GiB, Data at most 3 GiB and Stack at most
2 GiB, no ring, a 38 GiB observed GPU limit, 4 GiB free GPU headroom, 64/4 GiB
worker/client host limits, and a 32 GiB evidence limit per capture. Data/Stack
ratios derive from the H100's maximum safe capacity, including the driver's
integer-MiB reporting uncertainty; they do not reuse A40 ratios. Both live
preparation and the workers validate their respective resource inequalities.
Actual placement, peaks, full outputs and cleanup remain acquisition gates.

The exclusive wrapper requires absolute `--log`, `--lock-dir`, `--hf-hub-cache`,
the full physical `--gpu-uuid`, and a finite `--timeout`. Use one common lock
directory on the host, including with older launchers. The lock is cooperative;
the wrapper also samples foreign compute processes and refuses a nonempty final
census. It never terminates peers or changes MIG/driver configuration.
Use `--exclusive-host` for the complete selected replay. Pass the absolute
environment Python directly after `--`, followed by `-B -m` and the role module.
Do not insert a shell or `env` between the guard and Python: reducers bind the
exact invocation. The actual/timing scopes retain their 900-second deadline;
use a matching external timeout, not a larger timeout to bypass admission.

The acquisition order is fixed:

1. Actual native and public cut10 controls, sequentially, followed by
   `whitebox_13b_actual.audit` with both captures, both guard status files and a
   fresh `--out`. This seals the existing independent reducer's result.
2. If the control passes, create a fresh copy of its scope with
   `launch.selected_cuts=[1,10,20,30,39]` and `expected_saved_output_count=75`.
   Run actual native, public and the independent audit again. This saves all
   75 full outputs and checks native repeats, intervention, restored identity,
   physical lifecycle and cleanup. Never relax exact tolerances after failure.
3. Only after that audit passes, use `whitebox_13b_timing.prepare` with the
   all-cut scope, native capture and sealed audit. It creates the existing
   prospective qualification/pilot specifications. Qualify recompute, retained
   and Djinn sequentially; independently audit each with `timing.audit single`.
4. Only if all three admissions pass with unchanged source/configuration, run
   one pilot block in recompute → retained → Djinn order. Each arm uses its
   complete cut10 warmup followed by cuts 1/10/20/30/39. Audit each capture and
   reduce all three with the existing `timing.audit compare` entry point.

All arms deliver complete `[1,2048,32000]` FP32 CPU-client logits over their
declared socket endpoint. Preserve the existing deterministic 2048-token recipe,
same-prefix/final-token donor, uncached semantics and capable retained baseline.
Downloads, bulk hashes and unrelated CPU jobs must finish before timing episodes.
Keep failed captures; no score-based retries. Report the single block as
exploratory, never as a statistically established speedup. A publication campaign
requires a later decision; no publication campaign is launched by this procedure.
