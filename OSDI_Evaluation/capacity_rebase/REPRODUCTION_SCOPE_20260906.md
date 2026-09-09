# Capacity / weight-streaming reproduction — scope and blocking defects

Date 2026-09-06. **Audit only.** No capacity run was performed. This records what
must be repaired before a reproduction can produce a valid comparison, so the
next packet does not spend a long OPT-30B campaign generating uninterpretable
numbers.

## Why this is the next experiment

The document-analysis candidate is closed as the primary performance candidate
(`resubmission_document_analysis/feasibility/FEASIBILITY_FINDINGS.md`). The
capacity/weight-streaming result is an **original** contribution claim rather
than a replacement application, and it is the remaining one worth testing.

## Hardware note that invalidates direct comparison

`RESULTS_SUMMARY.md` measured OPT-30B on an **A100-40GB**. This machine is an
**A40 (44.45 GiB)**. Those numbers are therefore a **hypothesis to reproduce on
different hardware**, never a baseline to reuse. Oversubscription still holds:
OPT-30B fp16 is 55.8 GB against 44.45 GiB of device memory.

Locally available and pinned: `facebook/opt-30b` @ `ceea0a90ac0f6fae7c2c34bcb40477438c152546`,
`facebook/opt-66b` @ `7259969061237fe940036d22bea0fd349e4485e9`.

## Blocking defects in the existing arms

**1. The "Djinn" arm never used the public path.**
`djinn_capacity.py:340` calls `self.model.generate(...)` in process. There is no
`djinn.init`, no `execute_remote_model`, no server. The historical Djinn numbers
were therefore measured on a *local* model object, not through the client,
serialization, allowlists, admission or session binding. The requirement is a
real GPU-free client and a real worker; this arm does not meet it and must be
rebuilt before it can be labelled "Djinn".

**2. Per-token latency divides by REQUESTED tokens.**
`measurement_protocol.py:298`:

    latency_per_token_ms = elapsed_ms / self.config.generated_tokens

`config.generated_tokens` is the *request*, not what was produced. Any arm that
stops early on EOS has its per-token latency understated, and arms that stop at
different points are silently compared on different work. Section 8.1 of the
plan already forbids this: "requested tokens are not completed work". Actual
generated counts must be recorded per run and used as the denominator.

**3. No arm pins `min_new_tokens`.**
Nothing forces the arms to generate the same number of tokens, so "matched work"
is assumed rather than enforced. Either pin the length on every arm, or record
actual counts and compare rates rather than totals -- not neither.

## What the reproduction must satisfy

| requirement | status |
|---|---|
| real public client + real worker | **must rebuild** (defect 1) |
| genuinely oversubscribed model | OPT-30B fp16 55.8 GB vs 44.45 GiB -- satisfied |
| matched precision | to pin per arm; record actual dtype |
| matched inputs | prompt 512, greedy, per the historical record |
| actual generated-token accounting | **must rebuild** (defects 2, 3) |
| explicit latency definitions | TTFT origin and decode interval to be stated per arm |
| competent offloading specialist | FlexGen arm exists; needs bring-up verification, and it is OPT-only with offline weight conversion |
| correctness on the executed streaming path | **absent** -- no arm currently validates outputs; the streamed path must be checked against a native oracle, not assumed |

## Recommended packet

1. Repair the denominator and length pinning in `measurement_protocol.py`; record
   actual generated tokens per run.
2. Rebuild the Djinn arm onto the real public path, reusing the qualified
   generation contract (`generation_response`, pending-suffix, stop accounting)
   rather than a local `generate()`.
3. Verify FlexGen bring-up on this machine before timing; it is the competent
   specialist and a naive resident baseline is not a substitute.
4. Add an output-correctness check on the executed streaming path against a
   native oracle at matched precision.
5. Only then run the reproduction, on this A40, reporting it as a new
   measurement on new hardware.

No performance claim may be made before 1-4 are done. Historical numbers are not
evidence to reuse.
