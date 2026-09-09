# R8 comparison-plausibility screen

Execution specification under master plan section 13.7, not a new roadmap.
Frozen 2026-09-06 before the new GPU controls. Existing R7 captures are read-only.

Question: after giving the incumbent shared weights, reusable CPU KV, normal
prefix caching and supported batching, is there a concrete remaining difference
worth funding further task-quality/precision qualification? No SLO, useful
goodput threshold, workload prevalence or paper acceptance is selected here.

1. Re-reduce all 42 saved bf16 calibration turns (first 12 conversations).
   Verify dataset identity and complete selected IDs/turns. Compute KV geometry
   from the pinned Qwen configuration and fp16/bf16 element size, not a hand
   entered per-token constant. These are potential KV sizes, not observed live
   tensors: R7 reprocessed each transcript. Check exact prefix compatibility
   of previous prompt + generated tokens except the pending last token.
2. Follow current Djinn park/restore and installed vLLM/LMCache store/retrieve/
   free paths. Execute the installed metadata and block-pool methods on CPU
   fixtures; this qualifies policy arithmetic, not DMA or engine scheduling.
   Evaluate chunks 256 and 16, the latter only as source-permitted until GPU
   qualification. Separate bytes, token recomputation and unmeasured latency.
3. One fixed GPU control per chunk size, 256 then 16: replay all five turns of
   the FIRST source-order conversation, using its saved full token prompts and
   independent bf16 native outputs. No selection based on answer correctness.
   Start a fresh external MP server and vLLM engine for each variant. Reset GPU
   prefix state between requests without clearing external state, with bounded
   asynchronous-save draining (30 seconds). This deliberately induced eviction
   is a connector control, NOT natural memory pressure or a service benchmark.
   Require every complete generated-token sequence to match the saved native
   output and observe actual external hits at the predicted available prefix.
   Retain failures. Eager is allowed for correctness only; do not claim this
   configuration is the optimized service baseline.
4. Reuse R7's meaningful C3 task and actor results, not another 16-case run.
   Record actual common and specialized code, what a minimal-state actor can
   do, and whether a new useful distinction is evidenced. No artificial state
   inflation, no forced analyst pause, and no automatic suffix/turnover repair.

Resources: pinned Djinn environment unchanged; existing isolated incumbent
environment; Qwen pinned revision; same A40, eight-GiB external CPU cache and
ports 15995–15997. Use the existing exclusive GPU/host launcher and preserve
all sources/configuration/logs. No parallel GPU jobs, downloads or installs.
The two GPU controls have a fixed 1200-second per-process-group timeout; startup
errors may be repaired with a separately preserved attempt, never rerolled for
a favorable number. No relative-speed or density verdict follows from them.

Output: one source-linked result matrix, raw numerical/control records,
discriminating tests, and a decision in the master plan: select a plausible
remaining difference, identify one unresolved decision-changing premise, or
stop this candidate's dependent tuning. Absence of a selected difference is
not a universal impossibility result. Quality tuning is not started merely
because the source controls pass.

Execution correction, after chunk-256 attempt 1: the fifth restored turn
differs from the saved native output; the first four match. The original
qualification remains FAIL. Complete the predeclared chunk-16 control, then
run the SAME five supplied prompts with vLLM and no external connector,
resetting its GPU prefix cache before every continuation. This localizes
whether a discrepancy also exists without restoration; it does not weaken
the native oracle or establish identical task behavior between engines.

Source-driven retention check: default KV cleanup compares last access with
60 seconds and closes idle sessions; it does not exempt parked images. Check
the actual manager and host-pool cleanup bodies with a virtual clock on CPU,
including the exact threshold and a refreshed last-access control. This is
not a real 60-second wire test or permission to change lease requirements.
