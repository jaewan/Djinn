# Fresh merged-source three-arm comparison

Selected by the owner after the 2026-09-10 big-picture review. Finish the retained
white-box evaluation rather than extending the idle-state diagnostic campaign.

Use the existing timing/1 protocol unchanged: actual Llama-2-13B, deterministic
2048 inputs, five completed-layer cuts, complete independently owned FP32 socket
outputs, one full cut10 warmup in pilot mode. Reference the accepted merged A40
native5/audit5 capture under artifacts/integration_a40_20260910. Retained and
recompute use the merged fresh pinned CPU materialization with completion fences;
do not compare against historical pageable baseline timings.

Sequence: focused timing-package CPU gate; prepare qualify/pilot scopes; fresh
qualification in recompute, retained, Djinn order, independently audited after
each; only all-pass admits one pilot in the same prospective order. Independently
audit each pilot before the next launch, then use the existing three-arm reader.
No score-dependent retries, cut omission, output projection, new optimization,
resource-limit relaxation or publication repetitions. Preserve failures.

Use the exclusive local A40 UUID guard, existing 900-second per-role deadline,
64-GiB worker / 4-GiB client limits and existing per-role evidence limits. No
remote hardware, installations, downloads or simultaneous CPU work during GPU
episodes. Source remains frozen from qualification through comparison. Later
documentation is separate from captured source identity.

Report episode and individual request endpoints, setup separately, complete
output correctness, actual pinning metadata, cleanup and resource observations.
One ordered block cannot establish significance or equivalence. The fixture
legally permits donor-input recomputation and excludes output memoization equally;
this is an uncached execution-policy microbenchmark, not an application-value
claim. A loss completes the selected comparison just as a win does.
