# Tensor Process last stretch — claim design v1

**Date:** 2026-08-21  
**Status:** design freeze. **Not a campaign. Not a paper result. Not authorization
to run B4.**  
**Depends on:** B2, B3, C0, AdaBN application freeze, `ASPLOS_SUBMISSION_PROGRAM`
§0 and B4–B5.

This file ranks the claim so a later GPU campaign cannot invert it. It exists
because “run B4 on WRN” is obvious only after this ranking. Doing the campaign
without it produces a capacity plot that a reviewer kills with `eval()`.

## 1. Critical review of the stretch as it stands

What is already strong:

- **Soundness.** Strict export reports `buffers_to_mutate={}` while train-mode
  BN writes those buffers; `run_decompositions({})` enumerates them. MinMax
  `min_val`/`max_val` are the same fact for a second class. This is the
  reviewer-#429A/#429D request, and it does not need a 40 GiB OOM.
- **Portability.** EI-cert with the same D and `request_id` replay ties
  (`REPLAY_TIE`, isolation tie). That is a theorem, not a defeat: the
  certificate is sufficient.
- **Necessity versus a plausible policy.** `requires_grad` misses BN and
  MinMax. Plants show the incomplete extractor cannot deploy, and that sharing
  under that policy contaminates BN on Tiny/ResNet.
- **Size estimate.** WRN-101-2 unique R = 476 MiB; clones bind 40 GiB at N=87;
  shared ≈ 581 MiB. A1 live R check is a full Text clone per step (~476 MiB),
  disclosed.
- **Stop rules held.** No B4 in `train()` pretending `eval()` is dishonest.
  No opcode widening for QAT. No EI-cert withholding.

What is weak if we stop here:

- No measured bind. B3 is construction accounting, not an N-arm on the
  production path.
- Corruption is not shown on the sized trunk.
- A1 cost is a Tiny plant, not a WRN execute tax.
- The application is still a user sentence (“AdaBN is the product”), not a
  campaign that only that product can justify.
- C0’s headline `C0_OBSERVERS_IN_D` is a fixture. Using it as a second
  *application* would make the paper weaker, not broader.

What would make a “completed” stretch *look* done and still be weak:

- Capacity hero plot in `train()` with EI-trainable as the only baseline
  (hides EI-cert; reviewer D’s cache objection returns).
- Title still “GPU disaggregation for interactive AI.” Interactive serving is
  `eval()`. This stretch is not that paper.
- Attaching MinMax to WRN to combine “exports, mutates, binds.” That is a
  B2 fixture at larger R.
- Dropping A1 to make sharing look cheap.
- Two-host before a local bind: confirms a tie on a NIC.

## 2. What “strong” means (claim rank)

The contribution, in this order, is:

```text
1. Automatic derivation of the writable set from the decomposed export
2. The certificate is sufficient (any enforcer that consumes it shares safely)
3. A plausible handwritten policy is not (requires_grad shares mutating BN)
4. Therefore sharing a mutating trunk is licensed by (1), not by caching
5. On one sized AdaBN program, (4) is also a capacity fact (clone binds)
```

(1)–(3) are the result. (4) is the systems reading. (5) is the existence
proof that (4) is not vacuous on a 40 GiB GPU. Invert this order and the
paper is a cache plot plus a BN footnote.

**Title discipline.** This stretch’s paper, if it exists, is about *sharing
a trunk that mutates in-place buffers PyTorch does not classify as
parameters*. It is not interactive LLM serving, not density, not latency.
The vision remains the project; it is not this result’s load-bearing wrap.

**EI-cert is in the theorem.** Report the tie in the first two pages. Djinn’s
remaining uniqueness is *deriving* D, not *enforcing* a D someone else wrote.

## 3. Application (the only non-obvious bit)

Capacity (5) is allowed only on the AdaBN freeze:

`experiments/asplos_tensor_process_b4_adabn_application_freeze_v1.md`

Live per-session BN statistics, frozen convolutions, frozen BN affine, small
head, WRN-101-2. If that is not the product, **(5) is out** and the stretch
completes as (1)–(3) plus B3 estimates in limitations (“we did not claim a
bind on an honest eval trunk”). That is a strong *correctness* note and a
weak *systems* paper. Do not manufacture (5) with `train()` on a serving app.

QAT stays **coverage**: MinMax mutates in `eval()`; eager `prepare_qat` does
not export. Not a second B4. Not PT2E in this stretch.

## 4. Design first, then obvious todos

**Design is this file plus a B4 campaign protocol.** The protocol freezes N,
arms, the named byte-gap, and A1 as an endpoint *before* any sweep. It does
not run until the user authorizes AdaBN as the product.

After that authorization, the todos are obvious and should not be redesigned:

1. Implement B4 harness on the production Tensor Process path (not a private
   capsule-only loop). Same trust premises. EI-cert consumes the certificate.
   EI-trainable may not.
2. Isolation plant at N=2 (byte-gap) before any OOM hunt.
3. Capacity sweep: clone vs shared, N grid frozen in the campaign protocol.
4. Record A1 snapshot bytes and extra milliseconds per step on WRN.
5. Stop on B5 labels. Do not retcon.
6. Two-host only if (5) holds locally. Confirmation, not uniqueness.
7. Do not: latency vs EI TCP, SLOC, EfficientNet, Dropout admit, Tiny clones,
   PT2E, EMA, vision-hero reframing.

If the user does **not** authorize AdaBN: skip 1–6. Write the correctness
stretch (export vs decompose, A2 empty mutation, C0 coverage, EI-cert tie,
EI-trainable plants) and mark capacity `DEFER_POLICY_SAFE`. That is completing
the stretch honestly, not making a systems paper strong.

## 5. What we will not do to “make it strong”

- Widen the admitted class.
- Withhold replay or the certificate.
- Count fixtures as applications.
- Spend the A40 on a uniqueness hunt EI-cert already ended.
- Mix this result with GPU-free interactive serving as if one experiment
  proved both.
