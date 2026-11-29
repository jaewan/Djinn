# Target scenario: idle tenancy on a shared interactive GPU host

**Status:** evidence document. **Revised 2026-09-14 after external review**, which
found several conclusions running ahead of the evidence. The measurements stand;
the inferences drawn from them have been demoted to hypotheses where they were
not established. What survives as a result is narrower and is marked as such. New file;
nothing in your dirty set was touched, and no GPU of yours was used. The a401
measurement is read-only (`nvidia-smi` + `ps` only — no other user's files were
read, no process was signalled). The floor measurements below ran on *our* idle
A40, which held 1 MiB and zero compute processes throughout.

---

## 0. What this is

Djinn's density result (`OSDI_Evaluation/expB_session_density/RESULTS_GQA_AND_CONCURRENCY_20260905.md`)
closes by arguing against itself on two grounds, both of which a reviewer will
reach for:

1. **"Density is bandwidth-bound, not memory-bound."** At a 2 s tool call the
   sustainable density is ~2.4× below the memory ceiling, so the headline
   number is the wrong number.
2. **"GQA erodes the motivation."** A plain resident engine already holds 117
   sessions on one A40 with GQA against 60 with MHA; every KV-shrinking advance
   (GQA → MLA → quantized KV) shrinks the set of deployments that need the
   mechanism at all.

Both objections are *parameterised* — by the idle period `T`, and by how much of
the footprint is KV. This document reports a measured workload where both
parameters move several orders of magnitude in Djinn's favour, and where the
mechanism's memory claim is therefore the honest claim rather than a 2.4×
optimistic one.

The workload is not hypothetical and not constructed. It is the machine next to
this one.

---

## 1. What is on a401 right now

`ssh na1` resolves to **a401**, an A40 (46,068 MiB, driver 560.35.05, compute
mode `Default`, **no MPS daemon**, persistence disabled).

<!--NUMBERS-->
| | |
|---|---:|
| compute processes ("tenants") | **18** |
| GPU memory they hold | **39,850 MiB = 38.9 GiB = 86.5 % of the card** |
| GPU utilisation across the window | **0 % in every one of 67 samples** |
| longest gap between samples | 61 s |
| samples / observation window | 67 / 64 min 37 s |
| per-PID footprint drift across the window | **0 of 18 processes** |
| process age (elapsed), min / median / max | 2.5 d / 4.5 d / 5.5 d |
| host CPU %, max over all tenants | 2.2 % |
| per-tenant held MiB | 1,064, 1,064, 1,064, 1,138, 1,140, 1,140, 2,174, 2,174, 2,206, 2,206, 2,290, 2,520, 2,568, 2,836, 3,388, 3,626, 3,626, 3,626 |
| distinct owners | jilab |
<!--/NUMBERS-->

Every one of the 18 compute processes belongs to **`jilab`**, not to you. They
are Jupyter `ipykernel` processes. I did not kill them and will not: they are
idle in GPU-utilisation terms but they are live interactive notebook state, and
terminating them destroys a colleague's in-progress work irreversibly. That is
not incidental to this document — **it is the finding.** The administrator's
only available lever is destructive, so it does not get pulled, so the card
stays 86.5 % occupied at 0 % utilisation for days.

---

## 2. The per-process tax, measured

How much does a process pay on an A40 *before it holds a single byte anyone
cares about*? Measured directly on our own idle A40 (driver 560.35.03, torch
2.8.0+cu128), reading back what `nvidia-smi` attributes to the measuring pid —
the same accounting the a401 trace uses:

| what the process has done | attributed by nvidia-smi |
|---|---:|
| `torch.cuda.init()` + a 1-byte tensor (`CUDA_MODULE_LOADING=LAZY`, the default) | **262 MiB** |
| + one fp16 matmul (forces the cuBLAS handle) | 300 MiB |
| + one softmax (forces elementwise kernels) | 342 MiB |
| the same, with `CUDA_MODULE_LOADING=EAGER` | 878 MiB |
| + one fp16 matmul, `EAGER` | **1,112 MiB** |

The spread is entirely **kernel images**. With lazy loading — torch's default,
and what a real notebook runs — a fresh process resident-izes cubins only as it
touches ops, so a long-lived kernel that has exercised a broad slice of torch
*converges upward* toward the eager figure. The eager number is therefore not an
alternative configuration; it is the **asymptote** of the default one.

a401's leanest real tenant is **1,064 MiB**, which is 95.7 % of that 1,112 MiB
probe, and three separate kernels sit at exactly 1,064 MiB — a floor in this
population, and consistent with the mechanism.

**Consistent is not the same as established, and an earlier draft of this
document treated it as such.** Two totals of similar magnitude can be composed
differently: 1,064 MiB could be 878 MiB of context and kernels plus 186 MiB of
payload, or 600 MiB and 464 MiB. Nothing here opens those processes. Nor does
lazy loading *guarantee* convergence to this probe's particular set of kernel
images — a long-lived process may never touch many of them, or may load
libraries the probe never loaded, in either direction.

What is established is the floor underneath: **every CUDA process on this card
pays at least 262 MiB**, measured, before it holds anything, and that is a
quantity that can only grow with use.

So the card's occupancy decomposes as:

<!--DECOMP-->
| layer | GiB | % of card | % of everything held | status |
|---|---:|---:|---:|---|
| total held by the 18 tenants | **38.9** | 86.5 % | 100 % | measured |
| CUDA context, at the measured lazy floor (18 x 262 MiB) | **4.6** | 10.2 % | 11.8 % | **lower bound, proved** |
| context + kernel images, at the measured asymptote (18 x 1112 MiB) | 19.5 | 43.4 % | 50.2 % | hypothesis |
| the leanest tenant's whole footprint (18 x 1,064 MiB) | 18.7 | 41.6 % | 48.1 % | upper bound on the tax, not a decomposition |
| above the leanest tenant's footprint | 20.2 | 44.9 % | 51.9 % | unidentified |

**Only the second row is established.** Every CUDA process pays at least 262 MiB
here -- measured on an identical A40, and a floor that can only grow -- so
4.6 GiB (10.2 % of the card) is per-process tax independent of what
the tenants run. The rows below it are not decompositions: a 1,064 MiB footprint
and a 1112 MiB probe reaching a similar total does not establish that the
tenant's total is composed the same way, and lazy loading guarantees no
convergence to this probe's particular set of kernel images -- a process may
never touch them, or may load libraries the probe does not.
<!--/DECOMP-->

**4.6 GiB — 11.8 % of everything held — is per-process tax that this measurement
establishes**, duplicated 18 times because there are 18 processes and for no
other reason. The 18.7 GiB figure in the table is an *upper bound* on that tax,
not a decomposition, and an earlier draft reported it as one.

Even the established term needs a caveat before it is extrapolated: 262 MiB was
measured with this torch build, this driver and this card. A tenant on a
different stack pays a different floor.

Two properties of this quantity matter for the paper:

- It is **invariant to KV geometry**. GQA, MLA and KV quantization shrink KV
  bytes per session. None of them shrink a CUDA context or a kernel-image
  working set. Objection (2) above does not touch this term at all.
- It is **invariant to model size**. A tenant running a 300 M parameter model
  pays the same 0.26–1.09 GiB as one running a 70 B model.

---

## 3. The regime argument

This is the substantive claim, and it is an argument about where on the
duty-cycle axis the mechanism is being evaluated.

The density document's own model: with `N` sessions, duty cycle `af` and idle
period `T`, restore demand is `N(1−af)/T` and serialized capacity is
`1/restore_ms`, with measured `restore_ms` of 25.6 (MHA, 512 MB) and 13.2 (GQA,
256 MB) — flat in `K`, aggregate 19–20 GB/s, at the practical PCIe 4.0 x16
ceiling.

**Two limits on what follows, both of which an earlier draft understated.** That
document's own errata — its line 3 — labels the sustainable-density table *"a
conditional model, not measured serving capacity"*. And its session geometries
are not these tenants': nothing here has measured restoring a Jupyter kernel, or
established what these kernels would even have to restore. So the table below
propagates a model, not a measurement, and the `T` it is evaluated at is
**assumed**.

Evaluating that same model in both regimes:

<!--REGIME-->
| geometry | assumed return interval | restore capacity | restore demand | utilisation |
|---|---|---:|---:|---:|
| | *(the a401 rows are conditional: the trace establishes 0 % utilisation across its window, NOT that these tenants go days between GPU work)* | | | |
| MHA, 512 MB/session | IF the 18 returned every 2.5 d (shortest process age) | 39.1/s | 8.48e-05/s | **0.0002171 %** |
| MHA, 512 MB/session | IF the 18 returned every 4.5 d (median process age) | 39.1/s | 4.61e-05/s | **0.000118 %** |
| MHA, 512 MB/session | agent, 2 s tool call, af = 0.2, N = 100 | 39.1/s | 40/s | **102.4 %** — at the published bound |
| GQA, 256 MB/session | IF the 18 returned every 2.5 d (shortest process age) | 75.8/s | 8.48e-05/s | **0.0001119 %** |
| GQA, 256 MB/session | IF the 18 returned every 4.5 d (median process age) | 75.8/s | 4.61e-05/s | **6.085e-05 %** |
| GQA, 256 MB/session | agent, 2 s tool call, af = 0.2, N = 200 | 75.8/s | 80/s | **105.6 %** — at the published bound |
| MHA, 512 MB/session | all 18 return at once, at this geometry's measured per-restore cost | — | — | **461 ms** total |
| GQA, 256 MB/session | all 18 return at once, at this geometry's measured per-restore cost | — | — | **238 ms** total |
<!--/REGIME-->

Both agent rows land just past 100 % at exactly the published sustainable `N`
(`N ≤ 100` MHA, `N ≤ 200` GQA, at `T = 2 s`), which is the check that this is the
density document's own model re-evaluated, not a new one.

Read as a conditional, the table says this: **if** a tenant population returns on
a timescale of days rather than seconds, the restore path runs at ~10⁻⁶ of
capacity and bandwidth stops being the binding resource. The 461 ms / 238 ms
figures are the same arithmetic — 18 × a per-restore cost measured on a
*different* session geometry — not a measured restoration of these notebooks.

**What the a401 trace does and does not support.** It establishes 0 %
utilisation in every one of its samples and per-PID footprints constant to the
MiB. It does **not** establish multi-day idle intervals: process age is not idle
duration, a caching allocator holds memory across compute, and sampling once a
minute cannot see a kernel that ran between samples. So "these tenants go days
between GPU work" is a hypothesis the trace is consistent with, not a finding.

Subject to that, objection (1) — "the memory ceiling is 2.4× optimistic" — is a
statement about sub-5-second tool calls, and would not bind at `T` of days.
Objection (2) — "GQA makes baselines fit unaided" — is the more robust half of
the argument, because it does not depend on `T` at all: the per-process floor of
§2 is invariant to KV geometry, so KV-shrinking advances do not erode it. **If
one part of this section survives review, it should be that one.**

---

## 4. What Djinn does to this population

Separating what is provable from what is not, because the difference is exactly
what a reviewer will probe.

### 4.1 Established, model-independent — and not distinctive

Djinn clients hold **no CUDA context**. A tenant that is not running is not a
process on the device. Collapsing 18 contexts to one reclaims:

<!--RECLAIM-->
| collapsing 18 contexts to 1, priced at | reclaimed | % of card | status |
|---|---:|---:|---|
| the measured lazy floor (262 MiB) | **4.3 GiB** | **9.7 %** | **established** |
| the measured asymptote (1112 MiB) | 18.5 GiB | 41.0 % | hypothesis |
| the leanest tenant's footprint (1,064 MiB) | 17.7 GiB | 39.3 % | upper bound |

The first row is what this measurement supports. The others require knowing how
the tenants' footprints are composed, which nothing here establishes.

**And this term is not distinctive to Djinn.** Any shared model server -- Triton,
vLLM, a plain multi-client process -- also collapses N contexts to one. Context
amortisation is table stakes; what would distinguish a lifetime-decoupled runtime
is private state surviving non-residency, which is a different claim needing
different evidence.
<!--/RECLAIM-->

This term requires no assumption about what the tenants are running, how many
distinct models there are, or whether any weights are shared. It follows from
the process count alone — which is also why **it is not an argument for Djinn
specifically.** Any shared model server collapses contexts the same way. This
section measures the size of a problem; it does not establish that a
lifetime-decoupled runtime is the answer to it.

### 4.2 Contingent, and honestly unknown

The remaining **20.2 GiB above the observed floor** is content I cannot
identify, because identifying it would mean reading `jilab`'s process memory or
files, which I will not do. Three possibilities, with very different
consequences:

- **Model weights.** If tenants hold overlapping models, Djinn's
  content-addressed registration (`ModelCacheV23`, full-digest Text Segment
  sharing) holds one copy per *distinct* model rather than one per tenant. The
  saving scales with the duplication factor, which is unmeasured.
- **Session KV.** Parked on `IO_WAIT` and restored on `COMPUTE`
  (`djinn/handlers/agent_handler.py`), at the measured 13–26 ms per session.
  This is the term the density result already quantifies.
- **Arbitrary user CUDA tensors** — intermediate activations, a dataset pinned
  to the device, a half-finished experiment. **Djinn's abstraction does not
  cover this**, and no amount of runtime engineering makes it cover it, because
  the tenant is a Python process holding live references.

Honest position: §4.1 is established but not distinctive; §4.2 is where anything
distinctive would live, and this measurement cannot size it. Do not put a number
on §4.2 in the paper. Establishing the distinctive claim needs a controlled
comparison against **both** one-process-per-tenant and an ordinary shared model
server, with equivalent tenant behaviour — which this observation does not
provide.

---

## 5. The four attacks, and the answers

**"This is just a badly-administered lab machine. Use Slurm, or cull idle
kernels."**

This is the strongest attack and it must be named in the paper rather than
avoided.

The structural point is sound and does not depend on this machine: Jupyter's
`cull_idle_timeout` terminates the kernel, which **destroys every Python object
in it** — the loaded model, the preprocessed dataset, the variables the next cell
depends on. Culling trades the GPU for the researcher's state. That trade is
forced *only* while state cannot outlive residency, which is the thesis.

**What this trace cannot tell you is why a401 in particular is configured as it
is.** An earlier draft asserted that culling was "either unset or deliberately
disabled" and narrated the administrator's reasoning from process ages alone.
Ages establish neither. Drop the narration and keep the structural argument,
which stands on its own.

**"0 % utilisation over a short window proves nothing."**

Correct, and the objection is stronger than it first looks. Sampling once a
minute cannot see a kernel that ran between samples, so even "0 % in every
sample" bounds utilisation weakly. Process age is not idle duration. And
constant footprints do **not** imply inactivity: a caching allocator holds its
blocks across compute, so a busy process can look exactly like this one.

The three signals together — utilisation, ages of 2.5–5.5 days, footprints
constant to the MiB — make sustained idleness plausible. They do not measure it.
Measuring it needs either a much higher sampling rate or per-process accounting
this trace does not collect.

**"CUDA MPS already shares one context between clients."**

True, and it is the honest competing mechanism for §4.1 specifically. MPS funnels
clients through one server context and would compress the per-process floor. It
is **not deployed here** (compute mode `Default`, no `nvidia-cuda-mps` daemon,
18 distinct contexts visible).

**Correction to an earlier draft, which described MPS inaccurately.** On Volta
and later — and this is an Ampere A40 — NVIDIA documents *isolated GPU address
spaces per client* and independent per-client context storage. It is not true
that MPS leaves tenants without allocation isolation. What remains true is
narrower: fault containment on a shared GPU still has limits, and, more to the
point, MPS addresses the *context* term and nothing else. It does not share
weights by content, and it does not let private state survive non-residency.
a401 under MPS would still hold every tenant's weights and KV for as long as
they stayed connected. See NVIDIA's MPS documentation.

**"Djinn requires tenants to be Djinn clients; these are notebooks."**

Also true, and it bounds the claim to §4.1 plus whatever of §4.2 is model weights
and KV. The scenario to write is not "Djinn reclaims a401 as it stands" — it is
"a shared interactive host whose tenants use a lifetime-decoupled runtime does
not pay this tax," with a401 as the measured statement of what the tax is.

---

## 6. What to do with it

1. **Use it as motivation, not as a result.** One measured number belongs in the
   paper: 18 tenants hold 86.5 % of an A40 at 0 % utilisation across the sampled
   window, and at least 4.6 GiB of that is per-process tax. Everything else here
   is a hypothesis about a machine we did not instrument.
2. **Lead with the KV-invariance of the per-process floor**, which is the part of
   §3 that does not depend on an assumed return interval and is the most robust
   thing in this document.
3. **Do not present the 10⁻⁶ restore figure as a property of this workload.**
   It is a conditional evaluation of a model whose own errata calls it
   conditional, at a `T` this trace does not establish.
4. **State the MPS, shared-server and client-boundary caveats in the paper**, not
   in rebuttal. Any reviewer who has run a shared GPU box will find all three.
5. **To make a real claim, run a controlled comparison**: identical tenant
   behaviour against one-process-per-tenant, an ordinary shared model server,
   and Djinn. That is the experiment this observation argues is worth building,
   and it is not this observation.

---

## 7. Reproducing, and the trace still accruing

A read-only sampler is running on a401 as `anna_yoon` (`~/idle_tenant_trace/`),
recording one row per minute for 12 hours: GPU utilisation, per-PID held memory,
owner, elapsed time, CPU%, RSS. It uses `nvidia-smi` and `ps` only. It has a
bounded lifetime so it cannot be forgotten on a shared machine.

All three scripts live in `OSDI_Evaluation/resubmission_replay/idle_tenancy/`.

```bash
cd OSDI_Evaluation/resubmission_replay/idle_tenancy

# refresh the trace and regenerate every table in this document
scp na1:idle_tenant_trace/tenancy.jsonl .
python3 render.py                     # [trace.jsonl] [target.md] both default correctly

# the per-process floor, on an idle A40; refuses to run if any other
# compute process is on the device, so it cannot perturb a colleague
CUDA_MODULE_LOADING=LAZY  python ctx_floor.py
CUDA_MODULE_LOADING=EAGER python ctx_floor.py

# restart the sampler on the shared host (12 h, one row/min, bounded)
scp sample.py na1:idle_tenant_trace/
ssh na1 'cd ~/idle_tenant_trace && nohup python3 sample.py >> sample.log 2>&1 &'
```

Every table in §1–§4 is regenerated mechanically by `render.py` from those two
sources — the `<!--NAME-->` / `<!--/NAME-->` anchors in this file delimit what it
overwrites. Figures quoted in the prose are read off those tables by hand, so if
the trace moves, re-render first and then reconcile the prose.
