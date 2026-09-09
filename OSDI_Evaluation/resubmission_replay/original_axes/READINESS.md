# R9-AA original evaluation replay readiness — 2026-09-09

Authority: master plan §14.41, not historical cloud-handoff stopping rules. The
owner selected improved resubmission of the original contribution, confirmed
ASPLOS eligibility, and authorized bounded parallel local/idle-na1 work. A new
C2/C3 application win is not a prerequisite. This packet changes no runtime,
submitted manuscript, old raw result or old scientific verdict.

**Current addendum, R9-AB (2026-09-09):** the table below preserves the R9-AA
preparation assessment, not the latest execution state. R9-AA subsequently
qualified real public A→B→A turnover and 18 tiny common-endpoint cases on A40.
R9-AB has now acquired the three-model G50/equal-logical-budget comparison:
both arms' 12 requests match all native IDs and full final logits, actual
placement/cleanup qualifies, and 42 saved-record mutations are detected by the
independent reducer. These use cached GPT-2-family stand-ins, not the original
7B/H100 roster or 200-request Zipf experiment. Resident hits expose an unresolved
roughly twofold worker execution gap; a within-worker observer on/off probe
explains only a small part. The execution-mode control also qualifies outputs,
but strong no-grad order variation prevents a causal timing conclusion.
Next is a bounded same-worker plain/production-loop comparison with profiling,
not a blanket mode change or transfer optimization. See master plan §14.43
and the R9-AB review; do not interpret the
older "first qualify A→B→A" row as remaining work, or the new acquisition as
qualification of the original model/hardware cells.
Final focused integration passes 382 primary tests and 26 separately counted
subtests; the two failed runner-collection captures are preserved. All 287
runtime sources remain unchanged in R9-AB. See the
[R9-AB record](../RESULTS_R9AB_20260909.md) for evidence and custody.

## What is executable now

`common_endpoint.py` runs the **current production** `ContinuationExecutor` and
`PersistentStateStore`, the independent R9 `RetainedWorker`, and the independently
implemented full-forward intervention oracle. It does not copy a suffix loop
into the harness. It visits every cut of three-layer GPT-2/Llama/OPT fixtures at
two seeds, with seven real input token IDs, nonzero position offset where
supported, and both unchanged and donor-modified hidden state. The common output
is all final logits, not a hidden activation, layer-boundary ACK or copy timer.

The independent reducer reloads full raw tensors, checks fixed shape/dtype and
finite values, repeats the native oracle exactly, applies the existing fixed
FP32 criterion (`atol=1e-6, rtol=1e-5`), checks intervention sensitivity, and
checks actual block/final-norm/projection/head visits. A final-layer cut must
still execute the tail and head. It verifies reuse of the immutable recipient
after a patch and close cleanup. An implementation mutation removes final Llama
normalization only inside Djinn's suffix; native and retained-worker controls
remain intact and the gate rejects the result.

This is **component correctness**, not a public client/worker, physical
reclamation qualification, timing result, large-model qualification, or result
for the original 13B/H100 configuration. Tiny models are not application-quality
evidence. No runtime patch is made by this packet. There are no timing ratios.

From the repository root, use the pinned interpreter (do not resolve its venv
symlink to the base interpreter):

```bash
CUDA_VISIBLE_DEVICES='' /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -m pytest -q OSDI_Evaluation/resubmission_replay/original_axes/test_common_endpoint.py
```

For acquisition, replace the output path with a **new nonexistent** directory;
reuse refuses rather than overwriting. Every capture copies sources (including
untracked helper files), records HEAD and the dirty diff, saves all final output
tensors and raw stage visits, records failures, seals hashes and verifies them.

```bash
CUDA_VISIBLE_DEVICES='' /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_replay/original_axes/common_endpoint.py --out artifacts/resubmission/NEW-original-endpoint-cpu
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_replay/original_axes/endpoint_reduce.py artifacts/resubmission/NEW-original-endpoint-cpu
```

Optional `--device cuda --scheduled-gpu-qualification` uses the same tiny FP32
cases. The flag is **not a GPU reservation or process monitor**: main must
schedule an idle GPU and supervise it under the existing guard. No automatic
na1 execution, process termination, remote copy, installation, download or cloud
purchase is performed. CUDA tiny qualification still does not qualify 13B/70B.

## Original-to-current readiness matrix

| Axis | Submitted configuration and endpoint | Existing current implementation/evidence | Smallest remaining replay work |
|---|---|---|---|
| Multi-model switching, owned by other R9-AA agents | H100, declared 25-GB ring; Llama-2-7B/Mistral-7B/Phi-2; 200 sequential Zipf requests, 50 generated tokens | Default fractional registration is exclusive; the new known-model retire/reactivate packet is a readiness gate, not yet the original locality experiment | First qualify A→B→A public correctness and safe retirement. Then run a driver-controlled fixed LRU/equal-cache trace with pinned backing, account all retire/load/restore costs, and retain reload-only arms as explanatory controls |
| Capacity | Llama-2-70B FP16 on L4; common TTFT requested, 50-token E2E reported only for Djinn; exact submitted checkpoint revision/prompt IDs not supplied in the evaluation prose | `capacity_rebase/djinn_public_arm.py` is the real GPU-free public generation arm; `output_oracle.py` supplies independent offloaded last-position full-vocabulary logit/token reference; N-CAP is an OPT-30B/A40 capture on its named source, not the old 70B result | Freeze actual Llama checkpoint revision, tokenizer/IDs, dtype, output/EOS contract, ring/host placement and setup budgets. Qualify **70B itself**. Then measure same actual work for Accelerate and supported offload specialists, recording timeouts rather than inferred decode speed |
| White-box | Llama-2-13B/H100, declared 2048-token sequence, depth labels 1/10/20/30/39; original arms did different work | `continuation_executor.py` has named GPT2/Llama/OPT adapters and actual downstream kwargs; `reference.py`, `baseline.py`, `public.py`, `offloaded_reference.py` already implement complete-output checks and capable retention. R9-3/4 qualified real GPT-2/OPT service paths; this packet checks common tiny endpoints | Select one consistent **completed-block count** convention (cut index = count−1), record actual 2048 IDs, qualify actual 13B before timing, and run native full recompute, capable retained worker, and Djinn to the same final output. Keep H2D-only as a labeled component measurement. Original depth labels need remapping, not blind reuse |
| Overhead | H100 GPT2/Phi2/Llama-2-7B; declared batch1/seq128, 100 warmup/1000 measured forwards; original 2–3ms claims | Public arm has `forward_logits(input_ids)` and a cold/warm registration separation; existing continuation comparison runners provide process/log/evidence discipline | Add a small matched **forward-only** acquisition on explicit 128 token IDs using the public arm and native forward, no generation masquerading as forward. Separate setup, device forward time, host output materialization, and client-complete response. One smoke first; no immediate 1000-trial campaign |
| Plan cache and semantic information | Draft attributes safe exact placement to meta-simulation and performance to cached plans | `MetaSimulator.get_plan()` tracks hits/misses; `HybridExecutor` currently treats its plan as observability only, not admission. Real guard and allocation preflight are separate paths | Observe actual hit/miss and estimator invocations plus their consumers. Show lifecycle declaration/adapter producers and actual retention/region actions. Scope any cache result to **estimator overhead**; do not turn it into evidence of plan-driven allocation/no-OOM or broad automatic SRG inference |

Paths in the table are relative to `OSDI_Evaluation/` unless runtime filenames
are given. Original checkpoint IDs/revisions must come from preserved artifacts
or new declared choices, not recollection. Choosing a newly pinned revision is
current-build revalidation, not recovery of an unknown old revision.

## Three corrections needed before replay, verified against source

1. **Depth labels do not map consistently.**
   `exp3_whitebox_debugging/scripts/benchmark_recompute.py:86` and
   `benchmark_manual_offload.py:86` stop after `(idx + 1) >= target_layer`.
   `benchmark_djinn_resume.py:54` sends that label directly as
   `breakpoint_layer_index`. Thus count 1 and zero-based index 1 mean different
   cut points. Save both count and index for every arm in the new raw records.
2. **The inspected overhead harness does not implement the prose's input shape.**
   `ablation/scripts/ablation_os_tax.py:167,259` tokenizes `"Hi"`, not a fixed
   128-token prompt. Its unrelated 128-dimensional GEMM/MLP does not establish
   a 128-token LLM sequence. This finding applies to this inspected script; it
   does not prove which unpublished cloud invocation produced the old figure.
3. **Plan-cache interpretation must follow the live consumer.**
   `djinn/server/hybrid_executor.py:428–441` states and implements observability-
   only planning, not admission. `meta_simulator.py:176–199` records actual cache
   hits/misses, and `:366` exposes statistics. A warmed plan can save estimator
   work; that is not a demonstration of exact plan-driven memory allocation.
   Likewise `benchmark_framework_overhead.py`'s subtraction of a capabilities
   RPC from resume latency is not an identified scheduling-cost decomposition.

## Reuse existing acquisition families; do not copy their loops

- Capacity: instantiate `DjinnPublicPathArm` with the pinned model/revision and
  ghost client; use `forward_logits()` for the independent numerical gate and
  `run_inference()` for actual generated work. Its CLI `--smoke` is plumbing,
  **not** a correct-output oracle. `output_oracle.py reference|djinn|compare`
  accepts explicit model/revision/prompt/generation/resource arguments. Existing
  calls should be wrapped by the main-owned guard and fresh evidence capture;
  do not silently run its old default ports on a shared worker.
- White-box: refreeze model/cut/token protocols, then reuse `public.py run`,
  `offloaded_reference.py`, `comparison_run.py`, and their reducers. Those
  existing scripts accept **sealed scope directories**, not arbitrary fresh
  CLI model strings. Changing a checkpoint needs a new scope and numerical
  qualification, not mutation of an old capture to make it look portable.
- Overhead: use `DjinnPublicPathArm.forward_logits` as the existing public
  adapter seam, not as a finished overhead recorder. The client receives the
  full logits tensor before stopping its timer, but the current harness reply
  preserves only `logits_last`, its shape and the elapsed time. Extend capture
  to retain the agreed numerical output and necessary metrics before treating
  this as the full replay. Record the same full-logit endpoint for the native control or
  separately report its GPU-resident compute endpoint; do not label the two
  costs identical. Registration, model loading and source/oracle serialization
  are not steady-state per-forward time. The dedicated 128-token matched
  overhead acquisition is still **to implement**, not delivered by this gate.

## Before H100/L4 or an idle na1 qualification

1. Name the question/cell and finish its small current-code readiness gate;
   preserve original artifacts separately. No new application discovery gate.
2. Freeze actual source bytes, including dirty runtime and untracked harnesses,
   exact Python/torch/transformers/Accelerate and other used dependencies,
   checkpoint/config/tokenizer/template identities, inputs and tolerances.
3. Read actual GPU memory/link geometry. Controlled ring oversubscription on
   H100 is not physical oversubscription. Do not copy A40 ring/host ceilings to
   L4. Account unique tied weights, slots, aliases, KV/activation state, outputs,
   setup transients, pinned buffers, worker/client RSS and host file-backed data.
4. Reserve an idle device without disturbing colleagues, separate ports and
   logs, and supervise all GPU processes throughout acquisition. na1 and local
   machine can do independent gates concurrently only when each has a safe
   slot; do not form cross-machine timing ratios.
5. Qualify actual selected-model full outputs and required state/copy work,
   including negative controls. Timing starts only after that gate passes.
6. Save each arm's full response endpoint, actual generated counts, stop reason,
   cold registration/setup and warm costs. Prefer one bounded smoke now; choose
   trials/ordering/timeout policy prospectively for the publication campaign.
7. Source manifests are identity, not by themselves backup. Preserve raw data
   and executed sources outside every worktree under the approved backup policy.
   Owner-confirmed eligibility is resolved; cloud spending remains separate.

The standalone older `resubmission_continuation/CLOUD_HANDOFF.md` still preserves
the earlier R9 scientific stopping rules. §14.41 supersedes those rules; this
packet does not edit that historical file or claim its launch templates are an
already portable original-model campaign.
