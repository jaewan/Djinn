# ASPLOS A40 stop/go memo

Date: 2026-08-13 UTC.

> **Scope amendment, 2026-08-18:** The decision below remains the historical go
> decision for the narrowed GPU-free-client outline and the sealed A40 evidence it
> evaluated. It is **not** the submission decision for the now-active OSDI-faithful
> ASPLOS plan in `ASPLOS_PAPER_SKELETON.md`. That plan requires additional real-
> application breadth, cache-equivalent baselines, an explicit concurrency/failure
> model, measured-path review closure, and one causal value result. Until those gates
> pass, the current expanded candidate is `WORK_REQUIRED`, not `GO`.

## Historical decision at the 2026-08-13 narrow scope

**GO for assembling and submitting the narrowed paper; NO-GO for the broader
mechanism/performance paper.**

The narrow submission has a coherent, reproducible evidence chain: an enforced
CPU-only client boundary, two consequential below-serving-API applications, an
honest fail-closed application cell, a causal explicit-state parking result, and
a crash-inclusive supported A40 point with typed overload. The evidence is
enough to state the thesis in `ASPLOS_PAPER_SKELETON.md` without relying on an
invalid mechanism or splicing platforms.

This is not evidence for weight streaming, resident fraction, reactive paging,
general transparency, maximum density, or economics. Adding any of those claims
changes the decision to NO-GO until new prospective evidence exists.

## Reviewer objections addressed by each asset

| asset | objection answered | answer |
|---|---|---|
| revised stack figure + interface-category table | “What is actually different about the boundary?” | The seam carries declared model/tensor operations and explicit state intent while the measured client remains CPU-only; the paper does not claim universal coverage. |
| client boundary table + cold-start figure | “Is GPU-free merely a label, and what does a new client pay?” | Actual restored environments are 0.975 vs 6.582 GiB; every fresh client sees zero CUDA devices/imports and completes a warm-fleet forward; 20/20 values and uncertainty are reported. |
| application matrix | “Is this only another completion endpoint?” | Activation intervention and worker-side explicit tensor state are supported; CLIP makes the fail-closed boundary visible. |
| explicit-state table + figure | “Does the semantic signal cause anything measurable, and is client offload equivalent?” | The phase toggle changes idle state residency 64 MiB→0; Djinn restores in 12.739 ms and avoids repeated client transfer, while client offload restores in 684.536 ms and moves 704 MiB. |
| fleet table + figure | “Does it remain correct under concurrency and fail safely under pressure?” | N=34 passes 20 independent fresh-worker trials with every checkpoint and cleanup condition; N=55 returns typed bounded overload without worker loss. |
| claim ledger and negative ring audit | “Were mechanisms inferred from matching outputs?” | Every affirmative mechanism names an on-path proof; the inactive ring result is retained as a decisive negative and receives no performance bar. |

## Remaining weaknesses to disclose

- Only two supported applications are value demonstrations, and each Job 5 cell
  has one frozen application trial. A broader application matrix would improve
  external validity but is not manufactured from the failed CLIP cell.
- The explicit-state comparison proves residency, restore cost, and bytes, not
  end-to-end throughput or GPU-hours.
- N=34 is intentionally conservative and not maximal. N=55 has one overload
  repetition, and N=38 is schedule-sensitive.
- There is no same-application reactive-paging baseline and no matched
  application-RPC latency where the RPC cannot express the operation.
- Named-system positioning and citations still require primary-source review.

## Work allowed under the historical narrow decision

Paper editing, citation verification, artifact packaging, and non-GPU tests are
in scope. A new supported encoder/decoder or multimodal application could
strengthen the paper if prospectively frozen, but it is optional expansion.
Weight-streaming repair, resident-fraction sweeps, reactive paging, or economic
campaigns were separate gated projects under that decision. The 2026-08-18 active
work program is authoritative for the current submission.
