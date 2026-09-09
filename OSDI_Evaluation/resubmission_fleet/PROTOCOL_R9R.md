# R9-R: connect real continuation correctness to the original fleet scenario

Authorized by the owner's 2026-09-08 "go ahead", following the repository
search/reassessment of the 80-image result. This is a newly selected, bounded
**descriptive** objective, not reversal of R9-Q or restoration of 80-versus-48.
No runtime rewrite, dependency installation, cloud use, commit or manuscript
work is selected. Existing dirty/untracked work is preserved.

## Proposition and prospective expectations

Can the current public worker preserve and resume an overlapping population of
real model KV sessions under pressure? Does parking improve completed work over
the same shared-model resident policy, and what remains against an actual
capable offloader? A resident-only control explains a mechanism; it is not the
primary SOTA comparison. vLLM/LMCache may cache, evict, recompute and batch.

The selected checkpoint is the already cached Qwen/Qwen2.5-7B-Instruct revision
`a09a35458c702b33eeacc393d103063234e8bc28`. FP16 is explicit in every arm;
Djinn/native use pinned Transformers 4.44.2 with SDPA. The incumbent uses its
existing isolated environment; kernel/version differences are recorded.
No Qwen task-quality claim follows from synthetic token continuations.

Qwen's 28 layers, 4 KV heads, head dimension 128 and 2-byte elements imply
57,344 B/token. At N=80, 512-token contexts require 2.1875 GiB of initial KV;
8,192-token contexts require 35 GiB. The former is a resident-fit control; the
latter plus actual weights/workspaces is a plausible A40 pressure point.
These are predictions, not allocation or serving measurements. Report actual
weights, cache sizes, VMU reservations and peak memory; do not force a win with
fake allocations or unequal memory limits.

## Frozen work and scope

- Synthetic, unpadded, equal-length, distinct-prefix token transcripts;
  construction is deterministic and saved in full. Two generated tokens/visit,
  two visits initially, eight fixed tool-result tokens appended once. Greedy,
  EOS observed but stopping disabled for this fixed-work microbenchmark.
- The first round creates real KV. State remains live until the second round
  completes for that session. In the pilot each session closes immediately
  after its final response, not after every other session has finished. The
  N=2 qualification may retain both until its final observation; that is not
  the capacity schedule. Djinn parks after first-round responses. All participating
  sessions cross the round barrier: this is an explicitly constructed finite
  cohort, **not** measured tool latency, an open-loop trace or steady-state load.
- GPU-free public client (CUDA hidden, runtime checked; not a claim about its
  installed PyTorch wheel); logical sessions are explicit IDs. A single client
  process may drive concurrent session tasks. Never call this 80 client OS
  processes or concurrent GPU kernels. Execution remains the normal worker path.
- Pending generated token is client-owned and heads the next suffix. Baselines
  may submit the complete transcript and reuse it internally. Record bytes and
  endpoints instead of requiring the same wire representation.
- Explicit finite lifetimes/close; manager idle timeout and host-image expiry
  are set to 7,200 s in the experiment worker before sessions exist. Session
  lease is 7,200 s. This excludes expiry/cancellation correctness claims.
- Same single A40; host KV/cache allowance 48 GiB, whole-host-process safety
  ceiling 96 GiB. GPU allocations include framework/VMU overhead. No competing
  jobs; existing exclusive GPU/host locks and continuous PID observation.
- Djinn Text is capped before construction at 15 GiB: the next whole GiB above
  the checkpoint index's declared FP16 weight bytes (verified before any run).
  Other VMU ratios/arenas remain default and are charged. This uses an existing
  supported knob; no empty model-sized allocation is added to a comparator.
- Worker registration/model loading is separate from warm cohort timing. No
  timed GPU-cache resets. Deliberate reset is allowed only in named incumbent
  qualification controls. A complete cached prefix still occupies host space.

### R3 acquisition details frozen before pilot execution

Djinn's public API accepts batch 1, so its driver submits the ready requests
serially. The incumbent receives the whole ready round in one batch-adapter
request and may batch/reorder/evict/recompute. This is intentionally a capable
policy comparison, not an equal-kernel-schedule ablation. The adapter returns a
round's outputs together; its measured latency is a batch response time, not
individual streaming-token latency. Both use the same disjoint 32-token warmup
`[23,42,87,99] * 8`, which cannot seed the fixture's prefix.

Report cohort wall time including the declared observation calls at round
barriers, as well as round times without those post-round calls. Public result
tensor file writes and all oracle comparisons occur outside cohort timing;
the real public response transfer is included. The incumbent may retain cache
after a logical session ends; worker shutdown releases its allocator. This is
not a secure cache-deletion or identical-lifecycle-API claim.

R3 uses `run_bounded.py`: same exclusive locks/GPU census, plus ~1 Hz
simultaneous process-group RSS sum and host MemAvailable. Shared pages can be
double-counted, so the 96 GiB RSS fuse is conservative, not a unique-physical-RAM
measurement. An 8 GiB MemAvailable floor is an operational safety fuse, not an
application resource requirement. Owned descendants are terminated on failure;
foreign GPU processes are never stopped. Sampled peaks can miss transients.

## Gates and execution order

1. **R0 acquisition/reduction CPU gate:** deterministic fixture/boundary checks,
   reject missing/duplicate/wrong-session outputs, failed close, changed inputs,
   missing worker observations and invented reclamation. Capture all sources.
2. **R1 current-build qualification:** N=2 at 512 and 8,192 tokens, independent
   native full-prefix greedy reference plus separately written native cached
   control, real public park/restore/close. Compare every generated token and
   the worker's actual cache coverage. Inspect complete decoded responses for
   KV. Observe before/after parking and both sessions' final absence. Restore
   missing-backing refusal and pending-boundary controls remain required before
   an end-to-end lifecycle claim. No pressure campaign if correctness unresolved.
3. **R2 capable incumbent qualification:** actual vLLM/LMCache, identical pinned
   inputs/FP16/output count; cold/native output gate, normal retained-prefix
   reuse and named external-restore control. Counter differences must establish
   external hits; a successful request alone is not an offload observation.
   Baseline launch/connector failure is a blocker, not a Djinn win.
4. **R3 bounded pilot, conditional on R1/R2:** N={8,80}, context={512,8192},
   shared resident Djinn / parked Djinn / capable incumbent, three fresh-process
   matched blocks. Order rotates across blocks. Every output has a native
   reference; all offered sessions, failures and unfinished work remain in the
   denominator. No replacement of unsuccessful seeds. A 1,800-s arm timeout
   is an operational bound, not an application SLO. Refusals do not become
   correctness passes or disappear from successful-latency summaries.

`service_objective`, `delta_min`, `tau_max` remain null. Report completed correct
sessions, round/visit/cycle latency with counts, resource peaks, actual live
occupancy and transfer observations. No SLO-goodput, significance from effect /
replicate spread, useful-agent quality, or top-tier acceptance claim. Batch
boundaries and the cohort barrier are disclosed. A further confirmation or a
different precision/fixture needs a recorded prospective revision.

## Decision rule and stopping

If R1 fails, localize with the unchanged independent reference and preserve the
failure; repair only an in-scope defect before requalification. If native cached
and full-prefix controls disagree, do not attribute that to Djinn or fit an
epsilon. If R2 fails, preserve the baseline failure and do not quote comparative
ratios. If both offloaders preserve the same population, the result may support
architecture coverage but not unique density advantage. No automatic search for
larger KV, slower tools or a weaker incumbent after a negative result.

Every attempt owns a fresh directory, executed sources, raw events/outputs,
source and input identity, full logs and manifest. Failed attempts are retained.
Use the existing copy-only approved backup location; same disk is not independent
storage. Update master-plan §14.30 with outcomes, not promises.
