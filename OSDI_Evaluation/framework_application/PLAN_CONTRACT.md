# Reusable-plan follow-up to the frozen projection contract

2026-09-21. Freeze before measured acquisitions. Preserve CONTRACT.md's fixture,
arithmetic, client decisions, outputs, tolerances and provisional budgets.

Compare native local, capable centralized service, existing Djinn groups and
Djinn reusable functional plans. Use the existing fixture unchanged and the same
program.py. Two independent CUDA-hidden clients per remote arrangement. Execute
two warmups plus twelve measured episodes per client, twice per arrangement.
Order: native1, group1, plan1, plan2, group2, native2. Native acquisitions include
central and local. Report source/fixture hashes and the actual acquisition order.

Plan mode captures diagnosis during onboarding and records that time separately.
It captures each selected-head apply program lazily after observing scores; its
first capture is included in that episode and warmup rows are retained. No
reference-selected head is used to construct plans in advance. Subsequent calls
use the frozen program keyed by the actual selection. Changes in Python program
configuration require recapture, not implicit cache reuse.

Return only the score or projection from each plan. Continue to materialize and
release these results explicitly. Both paths therefore still perform six RPCs
per measured episode; verify rather than infer counts. Plan mode avoids publishing
and explicitly releasing internal temporaries, but does not fuse observations.

Primary latency endpoint: diagnosis through projection observation plus final
explicit cleanup, including client decisions, correctness checks and intervening
release. Capture/onboarding are separately reported; no hidden measured recapture
may be excluded. Preserve <=100 ms median interaction and <=20 ms added median
cost versus the paired centralized run. These remain provisional engineering
targets. Report failed gates and every failed acquisition.

Verify complete scores/projections, immutable shared identity, private inputs,
alias survival, owner-close survival, stable handles and zero final managed bytes.
The original alias park/restore setup remains identical in both Djinn modes.
This is not a pressure/density test or whole-transformer execution. Per-episode
physical GPU peak remains unqualified by this latency campaign.

After primary unprofiled runs, acquire one separate profiled run per Djinn mode
to attribute worker/queue/client spans. Those overlapping spans are not additive
and profiled timings must not enter primary performance gates. Do not use the
tiny-chain mechanism result as a prediction that this episode passes.

## Follow-up variants

`--variant observe` uses generic execute/observe/retire with worker metadata reuse
disabled. `--variant cached` uses the same observation contract with bounded
worker static metadata reuse enabled. Both expect exactly two application RPCs
per episode, with snapshots and temporary retirement included in execution-stage
timing. The six-RPC group baseline and all arithmetic, outputs, ownership, cold
capture records, acquisition order, sample counts and cost targets remain fixed.
Each variant receives its own immutable source snapshot and complete campaign.
This descriptive addendum was written after the observation-only acquisition
and before the cached acquisition. The observation harness and reducer already
required two RPCs before that acquisition; the original cost targets did not change.
