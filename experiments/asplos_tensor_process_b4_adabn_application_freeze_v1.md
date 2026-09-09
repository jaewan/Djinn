# Tensor Process B4 — AdaBN / test-time BN application freeze v1

**Date:** 2026-08-21  
**Depends on:** B2 `experiments/asplos_tensor_process_b2_application_selection_protocol_v1.md`;
B3 `experiments/asplos_tensor_process_b3_application_probe_results_v1.md`;
A1 `experiments/asplos_tensor_process_a1_live_r_immutability_protocol_v1.md`;
A2 `experiments/asplos_tensor_process_a2_empty_mutation_protocol_v1.md`;
program `ASPLOS_SUBMISSION_PROGRAM_20260821.md` §0, B2–B5.  
**Status:** prospective application freeze. **Not a B4 campaign. Not a paper result.
Not an authorization to run N-sweeps.** B4 remains unauthorized until the user
explicitly starts it.  
**Label (if later run):** `LOCAL_LOOPBACK`  
**Verdict:** **conditional.** Defensible if and only if live per-session BN
statistics are the intended semantics. If honest engineering is `eval()`, this
file says **do not run B4**.

This document exists so a later B4 protocol cannot retcon the application after
seeing capacity numbers. It does not implement a harness. It does not change
capsule fail-closed rules. It does not retcon B2 or rewrite B3.

## 1. The application (one paragraph)

A multi-tenant serving process holds **one frozen convolution trunk**
(`requires_grad=False` on conv weights and on BatchNorm affine `weight`/`bias`)
and, for each concurrent session (tenant or unlabeled domain), a **private copy
of BatchNorm running statistics** (`running_mean`, `running_var`,
`num_batches_tracked`) that **continue to update on that session’s forwards**,
plus a **small per-session trainable head** (B3 construction: replaced 10-way
`fc`). Sessions share the trunk bytes; they must not share the statistics.
That is Adaptive Batch Normalization / test-time BN packaged as a concurrent
service: frozen spatial filters, live per-domain normalization state, a thin
head. It is **not** “we train models,” **not** generic inference, and **not**
the usual frozen-backbone linear probe (those call `eval()` or freeze BN).

Literature is cited only for the *statistics semantics*, not for multi-tenant
GPU sharing, which those papers do not study. AdaBN (Li, Wang, Shi, Hou, Liu,
*Pattern Recognition* 80:109–117, 2018; preprint arXiv:1603.04779, 2016)
freezes learned weights and replaces source BN mean/variance with target-domain
estimates (online EMA in their implementation note). Prediction-time / test-time
BN (Nado et al., arXiv:2006.10963, 2020; Schneider et al., NeurIPS 2020)
recomputes BN statistics from unlabeled test batches under covariate shift.
TENT (Wang, Shelhamer, Liu, Olshausen, Darrell, ICLR 2021) is **adjacent, not
this app**: it also estimates BN stats on the test stream, but additionally
optimizes channel-wise affine parameters by entropy minimization. Affine
parameters are `requires_grad`-visible if unfrozen; they are **not** the
export/`requires_grad` residue. This freeze keeps BN affine frozen, matching
AdaBN, not TENT. Do not claim their accuracy or mCE numbers.

## 2. What would make it dishonest (`DEFER_POLICY_SAFE`)

B3 already showed the escape: the same Wide-ResNet-101-2 in `eval()` admits
with `mutation_witness=absent` and BN on Text. A2’s eval Tiny plant is the
same fact on a fixture. If any of the following is the honest engineering for
the paper’s application, **do not run B4**:

- `model.eval()` / `backbone.eval()` on the trunk.
- `track_running_stats=False` (batch stats may still normalize; persistent
  buffers stop being the writable set).
- Freezing or resetting BN running statistics, or treating them as constants
  copied from ImageNet pretraining.
- Selling the experiment as standard linear-probe / frozen-backbone serving.

Those choices delete the residue. `requires_grad` is then the correct writable
set, and a competent hand-written policy is safe. B2 and B5 name that stop
`DEFER_POLICY_SAFE`. This freeze accepts train-mode BN with
`track_running_stats=True` **because** the application’s state *is* those
buffers. If the user will not defend that sentence to a reviewer, stop here.

## 3. Consequential corruption test (`DEFER_NOT_CONSEQUENTIAL`)

EI-trainable classifies `D = {p | p.requires_grad}` and physically shares the
rest. BN running statistics have `requires_grad=False`, so they land on shared
Text. Two sessions with **disjoint input streams** and **distinct first-moment
shifts** (synthetic per-session mean offset on the same `3×224×224` tensor
shape is enough; ImageNet-C is not required) then mix statistics.

**Named outcome (required).** After interleaved train-mode forwards, session
B’s named buffers `running_mean`, `running_var`, and `num_batches_tracked`
(all 312 B3 mutation targets, with `bn1.running_mean` as the printed witness)
must **byte-differ** from an isolated native replica that consumed **only** B’s
stream in the same order. Djinn and EI-cert must **byte-match** that isolated
native at the same names. EI-trainable must also show **identical BN storage
tokens** across sessions (one Text); Djinn/EI-cert must show **distinct** BN
tokens.

That outcome is application-level: AdaBN’s per-domain state *is* those
statistics. Session B’s running mean is no longer the mean of session B’s
data. If EI-trainable mixes buffers but every named buffer still matches
isolated native (or the paper cannot exhibit the byte gap), freeze
`DEFER_NOT_CONSEQUENTIAL` and do not argue capacity. Do not substitute a
nameless “tensor version moved” story. Probe-head accuracy drift is optional
corroboration, not a substitute for the byte test.

## 4. Sized program (one trunk)

**Wide-ResNet-101-2** from B3. Not ResNet-50 (same effect class). Not
ResNet-18 (B2 §4, `N=961>768`). Not EfficientNet (Dropout RNG refuse).

Pinned construction, copied from B3, not retconned: `torchvision`
`wide_resnet101_2(weights=None)`; `train()`; all parameters
`requires_grad=False`; replace `fc` with a 10-way `Linear` that requires grad;
inputs batch 2 × `3×224×224`; seed `20260821`. Device: this A40 under `flock`.

B3 measured unique storage (do not re-estimate here): `mutation_witness=present`;
312 `BUFFER_MUTATION`; 104 BN modules; **R = 476.22 MiB**; **D = 619.4 KiB**;
**N = 87** to put `N·R` over 40 GiB; shared at that N ≈ **581.5 MiB**. Clone
binds; shared fits. If a later B4 protocol runs, it freezes N, trial count, and
endpoints **before** the sweep and may not change this trunk.

## 5. B4 arms (if later authorized)

Same trunk, same private per-session Data (BN stats + head), same batch. Do
not withhold replay, durability, or the certificate from a baseline.

| arm | writable set | sharing | replay | expected |
|---|---|---|---|---|
| Djinn cert+share | capsule certificate | shared Text | production `request_id` | safe, shared; BN in D |
| EI-cert | same certificate, thin controller | shared Text | `request_id` table | **TIE** — certificate portability, not defeat |
| EI-trainable | `requires_grad` only | shared Text | `request_id` table | **unsafe**; cross-session BN mix; named byte gap in §3 |
| Clone-per-session | any | none | production-equivalent | safe, pays `N·R` |

EI-cert is mandatory. An advantage that exists only because one arm omits a
guarantee another provides is not an advantage (`ASPLOS_SUBMISSION_PROGRAM`
§9). EI-trainable must not copy `certificate.d_groups`; it may inspect
`named_parameters()` / `named_buffers()` like a competent explicit service.

Endpoints, to be frozen in a later B4 protocol, not here: maximum admitted N
at zero correctness failures; HBM at fixed N; unique storage tokens; magnitude
and detectability of the §3 corruption on EI-trainable.

## 6. Stop rules

- `DEFER_NO_BIND` — clone arm does not bind 40 GiB at any runnable N.
- `DEFER_POLICY_SAFE` — honest engineering is `eval()` / frozen BN /
  `track_running_stats=False` (§2). B3 already produced this stop for the
  *eval* program; this freeze is the only remaining BN path.
- `DEFER_NOT_CONSEQUENTIAL` — EI-trainable does not produce the named §3
  byte gap (session B stats still match isolated native).
- `STOP_INVARIANT_WEAKENED` — any arm passes only by relaxing CAS, the
  barrier, identity, replay, or live R restore.

**This freeze does not start B4.** It is the prerequisite application document.
A separate B4 campaign protocol is still required before any N-sweep. Status
remains prospective until the user authorizes that campaign on this trunk.

## 7. A1 cost (do not drop)

Live R immutability snapshots unique-storage bytes of every R representative
**before** compute and byte-compares after CUDA synchronize (A1 protocol).
That snapshot is a **full Text clone per step**. On this trunk that is
**~476 MiB** of extra traffic/memory per execute, reportable overhead, not a
sampling schedule. Do not drop the check to make sharing look cheaper. Do not
present `_version` or the schema barrier as continuous R enforcement.

## 8. Narrowing

B4 on this freeze, if it ever runs, is a **single effect class**: normalization
statistics. ResNet-50 is the same class; do not add it for architecture
tourism. Quantization observers and in-graph EMA remain unauthorized here. A
sibling QAT export probe is the other next-step path; this freeze does not
own it and does not treat a QAT admit as already true. A single-class paper
must say so (program Phase C / §5).
