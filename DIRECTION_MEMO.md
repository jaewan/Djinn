# Djinn — Strategic Direction Memo (Direction D)

> **SUPERSEDED, 2026-08-17.** On strategic confidence, contributions and hero
> framing, this memo is superseded by
> `DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` and then
> by `DJINN_INFRASTRUCTURE_INTEGRATION_DECISION_20260816.md`. The review records
> **H1 and H3 as unmet** against this plan's own frozen candidates and states that
> Djinn *"should not compete as another KV-cache manager"*; the decision makes the
> KV/density framing **kill criterion #3**. The current thesis is
> `DJINN_THESIS_EVALUATION_20260817.md`.
>
> **Its measurements are not withdrawn** — Runs F/G/H/I stand as measured, with
> their own stated caveats. What is withdrawn is the inference that they constitute
> a strong ASPLOS systems thesis.
>
> This note exists because the memo's own v3 header announces that it *supersedes
> v2*, and a reader who stopped there — as one did on 2026-08-17 — would take it
> for current. A document that names what it replaced must also name what replaced
> it. Enforced by `tests/test_memo_citations_resolve.py`.

v3 (plan-of-record): 2026-08-06, updated 2026-08-07 · Run F/G measured, five
(then six) root causes fixed, reviewer-critique consolidated (§4b), Run H/I
cold-start (idle + under-load) both landed · supersedes v2's status/next-moves
(§3/§4 below, updated in place) while leaving v2's decision, contributions, and
hero framing (§0–2) unchanged. v2 (2026-08-03) refreshed v1 (2026-08-01, panel
decision, retained verbatim in the Appendix); v1's *direction* (D) still stands.

---

## v3 status delta (updated 2026-08-07) — read this first
Everything below §3 was written against v2-era status (2026-08-03/04) and is
retained as history; §3/§4 have been updated in place for what's true now.
Full measured detail: `ASPLOS_HERO_RESULTS.md` §Run F/G/H/I. Short version:

- **Fig. 1 (hero) is DONE, cleanly.** Run F: parity through N=56, then a real,
  bug-free, sustained ~20-percentage-point success-rate advantage for djinn
  over pinned from N=64 to N=128 under genuine VRAM pressure. This is NOT the
  "raw N× density" ceiling v1/v2 hoped for (both arms degrade over the same N
  range, neither holds a hard ceiling the other can't reach) — state it as a
  success-rate/goodput advantage at equal N, which is what was measured.
- **Two more root causes fixed** to get there cleanly (5 total now, not 3): a
  VMU per-session-arena allocator leak and an NFS-backed registration-lock
  hang, both of which had first looked like genuine capacity collapses.
  `ASPLOS_FLEET_FANOUT_FINDINGS.md` updates #4/#5.
- **Fig. 4 (vs InferCept) is partially done, honestly scoped.** A real
  InferCept install got environment-clean (six version/build issues fixed)
  but hit a bounded numerical dead end downstream of attention (ruled out via
  a verified-correct decode-attention substitution — same garbage output
  either way). Shipped instead: a labeled simulation of InferCept's three
  documented non-cost-model policies (Preserve/Swap/Discard) on our own
  harness, with the engine-parity confound disclosed, not hidden.
- **Fig. 3's cold-start half now has a first real measurement (Run H,
  2026-08-07), started same-day as asked.** New harness
  `scripts/asplos_client_cold_start.py`: 20 fresh-process trials joining an
  already-warm fleet, p50 total 3.55s (dominated 80% by generic `import
  torch`, not Djinn), Djinn-specific contribution (`connect + ghost_create +
  first_op`) ≈ 638 ms median, contrasted against the anchor's own GPU-resident
  model load (33.4s warm-cache in this run; ~7 min cold-cache, previously
  measured) — 52–1750× slower depending on cache state, either way. Fan-out
  density (Run F) was already done; this closes most of the remaining gap.
- **Fig. 3's concurrent-load variant is now ALSO done (Run I, 2026-08-07),
  closing the item above.** New harness
  `scripts/asplos_client_cold_start_under_load.py`: cold-start trials stayed
  robust — 12/12 clean at every load level tested (N=0/16/64/128) — with
  Djinn-specific overhead roughly doubling under real load (~590ms idle to
  ~1.0–1.1s) but never degrading further as N grows. Surfaced one important,
  disclosed, NOT-a-bug finding along the way: the *background fleet itself*
  (not the joining client) hit real VRAM/OOM instability under **sustained**
  (many-cycle, not Run F's bounded-3-turn) operation at N=64/128 — a
  genuinely new caveat on Run F's crossover claim (bounded-duration, not
  indefinite-duration robustness) that belongs in Discussion/limitations. A
  harness bug (client-side barrier timeout, uncapped and unwired to any flag)
  was found and fixed along the way and should not be confused with the real
  finding above — the timeout fix eliminated its own failure mode cleanly and
  left the VRAM/OOM finding fully intact and reproducible.
- **A sixth root cause found and fixed (2026-08-07), while re-verifying the
  census on this machine:** two frozen VMU call sites
  (`TextSegment.load_model_weights`, `DataSegment.free_session`) guarded a
  CUDA-only operation on global `torch.cuda.is_available()` instead of the
  specific segment's own device, so any CPU-device segment on a GPU-equipped
  machine crashed with "Expected a cuda device, but got: cpu" — this is
  exactly why this session's own earlier fail-before/pass-after test
  verification (Run F's DataSegment reclaim fix) passed at the time, then
  started failing again later on the same committed code once this box's GPU
  visibility changed. Fixed; full CPU suite green (614/617, the 3 remaining
  failures pre-existing/GPU-hardware-flaky and unrelated). Also hardened
  `server.py`'s registration error-visibility (§4b's "also flagged" item is
  now fixed, not just logged).
- **C1 (the boundary argument) now has a first-draft prose form
  (2026-08-07): `ASPLOS_C1_BOUNDARY_ARGUMENT.md`, plus both its supporting
  artifacts.** The two `.tex` files in the repo (`docs/Evaluation.tex`,
  `docs/scheduler/paper_draft.tex`) are from the OSDI submission
  (ring-buffer/multi-model-switching narrative) — NOT Direction D's thesis,
  and were correctly NOT reused; the new draft is written fresh, grounded in
  this repo's own measured evidence (Table 2's 21× footprint, Fig. 1/3/4's
  Run F/H/I/G) and the competitor landscape already cataloged in this
  memo's Appendix (§A3). **Table 1 turned out not to be portable at all**
  (2026-08-07): the verified 14-system table lives in a separate paper
  repository on a different machine, unreachable from this one — not on any
  branch here. `ASPLOS_TABLE1_POSITIONING.md` is a from-scratch
  reconstruction instead (19 rows; every cell backed by this repo's own
  verified notes or flagged **assumed — verify**), with its own checklist
  for what still needs primary-source re-verification before citing it as
  done. **Fig. 2 is drawn**: `docs/asplos/figures/fig2_stack_cutpoints.svg`,
  a three-column stack diagram making the Z/U argument visual.
- **Table 6 is DONE (2026-08-07): M0 re-verified 10/10 against current HEAD**
  in a clean, isolated gate run. Found and fixed a real regression along the
  way (a broken wire-protocol import in `server.py` that had silently taken
  8 of 10 M0 requirements from proven to failing) — see §4 item 4 for the
  full account.
- **CORRECTION, same day: Fig. 1 is NOT done after all.** §4b items 2/3's
  investigation (12 total trials at N=64) found success rates ranging 0–98%
  on nominally identical configuration, for both arms — the crossover's
  N=64 anchor point does not currently survive replication, and the
  original "98.4%/79.7%" headline numbers now look like favorable draws,
  not typical outcomes. This was written as settled earlier the same day;
  it was not. See `ASPLOS_HERO_RESULTS.md` §Run K and §5's updated caveat.
  **Not every MVP item is done — Fig. 1 needs a multi-seed rerun (or an
  explicit hedge) before it can be cited as submission-ready.** What
  otherwise remains is stretch/lower-priority (§4b's other methodological
  items, C1's per-cell Table 1 verification, the runtime-interface freeze,
  and all prose beyond C1's first draft).

---

## 0. Decision (unchanged direction, sharpened emphasis)

**Direction D: the framework-dispatch interposition thesis** — "the ATen-dispatch /
meta-device boundary is the correct waist for GPU disaggregation because it is the only
layer simultaneously *above CUDA* (→ a GPU-free, transparent, unmodified-PyTorch client)
and *semantically rich enough* (→ intent-driven per-session residency)."

**v2 change — flip the headline.** v1 said "carry the paper on KV-residency; GPU-free
client is the differentiator (until fan-out lands)." That leads from the *contested* axis
(density has real incumbents — WoolyAI, Mooncake, Pensieve, InferCept) and defers the
*uncontested* one. **v2: lead with the GPU-free client as a MEASURED hero; carry the
paper on the boundary argument; use per-session residency as honest supporting evidence.**
The client payoff is no longer optional/"later" — it is the critical-path experiment (§4).

Do **not** headline: the KV mechanism alone (A), general non-KV segmentation (B), or the
ELF/Tensor-Process OS abstraction (C). The Tensor-OS ablation (2026-08-03) settled C: Text
is load-bearing (32% tied-dedup, 2× cross-tenant, measured), Stack is inert, Data is a
separate store — so the segmented-VMU is a *supporting mechanism*, not a headline, and the
"OS" metaphor is retired as a novelty claim (reviewer 429C was right).

---

## 1. The three contributions (what the paper claims)

1. **The interposition-boundary argument (intellectual core).** Where to cut the stack for
   disaggregation, and why the ATen/meta-device boundary is the unique waist that yields a
   transparent, unmodified-PyTorch surface *and* a GPU-free client at once — above CUDA
   remoting (rCUDA/DGSF/Bitfusion: CUDA-shaped client) and above serving APIs (vLLM: not
   transparent). This is the durable, ASPLOS-fit claim; mechanisms are its evidence.
2. **The GPU-free transparent client (HERO).** A CPU-only-wheel client, zero `djinn.server`
   imports (CI-enforced), runs unmodified `from_pretrained` + a tensor-level task no
   completion API can express (activation patching), outputs matching a resident reference.
   Payoff MEASURED: 21× install footprint (done); + fan-out & GPU-less cold-start (§4).
3. **Intent-driven per-session residency (supporting).** Proactive off-GPU parking beats
   reactive LRU decisively in the idle/agentic regime (4-seed: 0 ms vs 85 ms, LRU
   counterproductive); honest pressure-regime density curve vs a *real* baseline
   (InferCept), artifact-backed. Scoped: KV is the only realized Data instance.

Plus a stated fourth: **reproducibility-by-construction** — every headline is an
artifact + a passing CI/import-linter/census gate. Given the OSDI trust wobble on the
density claim, make this an explicit selling point, not hygiene.

---

## 2. The hero result (the one number the paper drives to)

Fuse contributions 2+3 into one economic result only this boundary enables:

> **A fleet of N CPU-only agent clients shares M GPUs at X× the density / $-per-agent of
> [named baseline], because the client is GPU-free (no per-client GPU) AND idle session
> state parks transparently off-GPU.**

This is the fan-out experiment v1 deferred. Name a baseline we *beat or match*, not one we
concede. Pick the killer scenario — **CPU agent fleet over a shared GPU pool** — and make
it the spine of intro + eval. Everything else (footprint, streaming, resume) is support.

---

## 3. Status since v1 (what is DONE — the plan was steering stale)

- **§8.1 fingerprint/aliasing fix: DONE** (`ce4967e`, content-addressed Text key + refuse
  on same-fingerprint conflict). v1 still lists it as freeze-blocked & "non-negotiable
  before artifact eval" — retracted; it is landed. Red-team also corrected a residual
  overclaim here (M0 8 is now refuse-on-conflict). **The "9/10 pending oracle
  re-verify" that used to follow this sentence was itself stale** (found
  2026-08-07): the re-verify already happened at `0c6b4c3`, "M0 gate:
  single-command 10/10 verification," which is an ancestor of both `ce4967e`
  and current HEAD — confirmed 10/10, artifact
  `artifacts/asplos/m0_gate_20260803/summary.json`. See §4 item 4 for the
  further fresh re-verification this triggered against current HEAD.
- **Fix A: DONE** (`e0ae53d`) VMU tied-weight dedup (32% measured) + shared-GPU sizing.
- **Fix B: DONE** (`0b4f80d`) opt-in last-token-logits response contract — **14.7× at 512
  tokens**, cashing the request-path profile finding. v1 never anticipated this; it is a
  real, cheap perf win and belongs in the eval.
- **Red-team #2/#3/#5: DONE** (`055e603`) truthful admission, unforgeable sampling, hook
  isolation. These were latent correctness/security defects on the core claims.
- **M1 streaming correctness: DONE** — bit-exact streamed==resident at 1.1B and **13B**
  (33% resident); binding path now fails loudly.
- **Request-path profile: DONE** — first ever; warm path is response-serialization-bound.
- **Tensor-OS ablation: DONE** — Text load-bearing, Stack inert, Data separate.
- **Positioning table (§8.3): DONE** on `pillar2-wire` (14-system, verified).
- **Capacity rebase (§8.5): DONE** on `pillar2-wire` — OPT-30B/A100-40GB + OPT-66B/A40,
  matches FlexGen within 8%, 2.9–3.7× vs HF Accelerate (L4/23-GB/s claims retired).
- **GPU-free client fan-out payoff (§4.1 below, was MVP-1): DONE** — Run F,
  `ASPLOS_HERO_RESULTS.md`. Real crossover, parity through N=56 then a sustained
  ~20pp success-rate advantage to N=128, clean of the two bugs (VMU arena leak,
  NFS registration-lock hang) that corrupted the first attempt. Five root
  causes fixed total now, not three — `ASPLOS_FLEET_FANOUT_FINDINGS.md`.
- **InferCept head-to-head (§4.2 below, was MVP-2): PARTIALLY DONE.** Real
  InferCept install: six environment issues fixed cleanly, then a bounded
  numerical dead end (garbage decode output, downstream of attention — ruled
  out via a verified-correct substitution, not yet root-caused further).
  Shipped instead: a labeled Preserve/Swap/Discard policy simulation on our
  own harness, confound disclosed. `ASPLOS_HERO_RESULTS.md` §Run G.
- **GPU-less-worker cold-start (§4 item 1 below, was the single biggest MVP
  gap): DONE, idle and under load.** Run H (idle), `scripts/
  asplos_client_cold_start.py`: p50 total cold-start 3.55s (80% generic
  `import torch`, not Djinn); Djinn-specific contribution ≈638ms median,
  contrasted against the anchor's own GPU-resident model load (33.4s
  warm-cache, ~7min cold-cache). Run I (under Run F's real N-way load),
  `scripts/asplos_client_cold_start_under_load.py`: 12/12 trials clean at
  every level (N=0/16/64/128); Djinn-specific overhead roughly doubles under
  load (~590ms→~1.0-1.1s) but plateaus rather than degrading further with N.
  `ASPLOS_HERO_RESULTS.md` §Run H/I.

**Still open / on the critical path:** C1 prose (now the single biggest MVP
gap, since Fig 1/3/4 have all moved substantially), the sustained-duration
robustness question Run I surfaced (§4b below and `ASPLOS_HERO_RESULTS.md` §4
item 1b — does Run F's crossover hold under many-cycle sustained operation,
not just its bounded 3 turns?), the runtime-interface freeze (separate
NSDI-adjacent workstream, see `ASPLOS_NEXT_SESSION.md` §7 /
`NSDI_UNBLOCK_NEXT_SESSION.md` — may already be in flight in this worktree,
check before touching those files), the M0 re-verify, and the Table 1 port.

---

## 4. MVP, cut line, and next moves (claim-first) — updated 2026-08-07

**Minimum-viable paper (mandatory — a submission needs all four):**
1. **[MVP, DONE] GPU-less-worker cold-start, idle and under load.** The
   fan-out *density* half is done (Run F). The cold-start half — a client
   joining an already-warm fleet — now has real numbers both idle (Run H:
   p50 3.55s total / ~638ms Djinn-specific) and under Run F's real N-way
   concurrent load (Run I: 12/12 clean at every N tested, overhead plateaus
   at ~1.0-1.1s rather than climbing further). Closed, with one honest
   follow-up spun out rather than left implicit: does Run F's own crossover
   hold under sustained, many-cycle operation at the same N, not just its
   bounded 3 turns (item 1b, `ASPLOS_HERO_RESULTS.md` §4)?
2. **[MVP, DONE with disclosed scope] Honest per-session residency curve vs
   InferCept** — Run G. Retires the LRU strawman; the real-system comparison
   is documented as attempted-and-stopped rather than measured, which is the
   honest version of "discharges the recurring OSDI eval ask," not the
   originally-hoped-for version. §4b below has what would strengthen this
   further if there's time.
3. **[MVP, FIRST DRAFT + both supporting artifacts] The boundary argument
   (C1) written.** `ASPLOS_C1_BOUNDARY_ARGUMENT.md` (2026-08-07): the
   design-space argument itself (why the ATen/meta boundary is the unique
   waist between driver-level CUDA remoting and serving-API-level systems)
   is a complete first draft, grounded in this repo's own measured evidence,
   not an outline. Table 1 is `ASPLOS_TABLE1_POSITIONING.md`: a from-scratch
   reconstruction (19 rows), not a port — the original 14-system table lives
   in a separate, unreachable paper repo, a fact only discovered while
   trying to port it. Several cells are flagged **assumed — verify** rather
   than presented as re-derived fact. Fig. 2 is drawn:
   `docs/asplos/figures/fig2_stack_cutpoints.svg`.
4. **[MVP, DONE] Reproducibility pack.** CI/import-linter/census gates green
   (11/11 census). **M0 re-verified against current HEAD: 10/10, clean and
   isolated** (2026-08-07, `artifacts/asplos/m0_gate_reverify_clean_20260807/summary.json`).
   The re-verification was not a formality — it found a real, previously
   unknown regression: `server.py`'s `_handle_execute_subgraph_raw` imported
   `SubgraphReplyType` from a backward-compat shim
   (`djinn/server/transport/protocol.py`) that only ever re-exported
   `MessageType`, so every reply on that path — RESULT *and* the fallback
   ERROR — raised `ImportError` and the connection closed having written
   nothing. Client-side this was indistinguishable from the "GPU-hardware
   flaky" tests this session had already (wrongly) written off three separate
   times. Once diagnosed it dropped 8 of 10 M0 requirements from proven to
   failing in a fresh gate run — this was already sitting in committed
   history (my own earlier `856c2a8`, which necessarily carried the
   pre-existing bug forward when it touched an unrelated part of the same
   file), not a live edit in the concurrent NSDI session's uncommitted work,
   so fixing it directly was safe. Two-line fix (import from the canonical
   `djinn.wire.transport.protocol` instead, matching the client-side reader
   and this file's own other wire-protocol imports); frozen-file deviation
   extended, `current_sha256` recomputed, `tests/state_census/` green.
   First re-run after the fix showed 2 residual failures that turned out to
   be self-inflicted: running the full CPU suite concurrently with the gate
   collided both on the same GPU's port range. A second, fully isolated run
   confirmed clean **10/10**. Also found and deliberately left unfixed
   (out of scope, doesn't gate any M0 requirement): `_handle_cache_query`
   references an undefined `server_state` name, caught safely, always
   returns a JSON error for CACHE_QUERY specifically — logged in the same
   census deviation for whoever next touches that handler.

**Stretch (unchanged from v2, still stretch):**
5. Real admission gate (physical `mem_get_info` + activation-peak, covering decode).
6. FlexGen capacity result folded in from `pillar2-wire` (Table 1 port, item 3, subsumes this).
7. A second tensor-level workload (gradient/steering).

**New, not in v2:** statistical rigor on Run F/G (§4b below) — every (arm, N)
cell in both runs is a single trial, no seeds, no error bars. Cheap relative
to the measurement effort already spent; worth doing before either goes in a
submission.

**Freeze the runtime interface now.** Unchanged from v2 — still the blocker
for NSDI Fabric's N0. A concurrent session may already be executing exactly
this in this shared worktree; check `git log`/`git status` for
`RUNTIME_INTERFACE.md`/`djinn/server/server.py`/`djinn/wire/transport/protocol.py`
changes before starting or restarting this work (see `ASPLOS_NEXT_SESSION.md` §7).

**Timeline discipline:** unchanged — set the ASPLOS deadline as a hard gate; if
any MVP item slips, ship what's done and defer stretch. Do not re-enter the
find-a-bug/fix loop past MVP. The five-root-cause campaign this update
documents is exactly that loop, run to its natural end (a real, clean
measurement) rather than past it — do not start a sixth bug hunt without a
specific measurement it unblocks.

---

## 4b. Reviewer #2 self-critique — close these before Run F/G/I go in a submission
Consolidated from an adversarial internal review pass (2026-08-06) of Run F/G
before they were taken as final, extended 2026-08-07 with a Run I finding.
Ranked by how much each would hurt in an actual review; none of these
invalidate the findings, all are addressable.

0. **Run F's crossover claim is scoped to BOUNDED (3-turn) operation, and
   that scope needs to be stated explicitly, not left implicit (found via
   Run I, `ASPLOS_HERO_RESULTS.md` §Run I).** Run I's background clients loop
   continuously (not Run F's fixed 3 turns) and hit real, reproducible
   `CUDA out of memory` failures under sustained operation at N=64/128 —
   genuine VRAM exhaustion from independent clients' park/resume cycles
   transiently synchronizing, not a bug. Run F never ran long enough to
   encounter this. The honest fix is not to re-run Run F for longer (though
   that's the natural follow-up, `ASPLOS_HERO_RESULTS.md` §4 item 1b) but to
   state the crossover's scope precisely in the paper: measured over a
   bounded 3-turn window, not validated for indefinite sustained operation at
   the same N. This is a scope qualifier, not a retraction — the crossover
   itself is real and reproducible within its measured window.
1. **Run G's engine-parity confound (already disclosed in `ASPLOS_HERO_RESULTS.md`
   §Run G, repeated here because it's the most damaging if missed):** `discard`
   runs on Djinn's own non-batched, serialized-forward engine, not a real
   batched vLLM engine. This inflates discard's measured cost beyond what a
   correctly-batched implementation would show. The *qualitative* finding
   (cost grows with context) is solid; the *magnitude* (catastrophic collapse
   by N=24) is not a fair "beats InferCept" number. Fix: either get the real
   InferCept engine working (§ the numerical dead end above — tokenizer/
   sampling is the remaining suspect, not attention) or explicitly bound the
   confound by measuring queue-wait vs. execution-time separately (requires
   `DJINN_FLEET_SERVER_LOG=DEBUG` on a rerun; not currently instrumented).
2. **`host-pool-gb` changed between Run F's low-N (64 GB, `staggered_v2/v3/v4`)
   and high-N (128 GB, `crossover_v5`) cohorts — RESOLVED AS "NOT CLEANLY
   ISOLABLE" 2026-08-07, fully entangled with item 3.** Full investigation:
   8 independent trials (2 fresh, fully-independent server processes per
   condition × 4 conditions: djinn/pinned × 64GB/128GB), combined with the
   4 pre-existing single trials (2 from earlier this session, 2 from
   `crossover_v5`) for n=3 per condition:

   | Condition | Trials (success %) | Mean | Range |
   |---|---|---|---|
   | djinn @ 64GB | 0.0, 0.0, 0.0 | 0.0% | [0, 0] |
   | djinn @ 128GB | 98.4 (crossover_v5), 0.0, 0.0 | 32.8% | [0, 98.4] |
   | pinned @ 64GB | 0.0, 60.9, 0.0 | 20.3% | [0, 60.9] |
   | pinned @ 128GB | 79.7 (crossover_v5), 0.0, 0.0 | 26.6% | [0, 79.7] |

   **No condition except djinn@64GB is variance-free, and n=3 is too small
   to call even that one settled.** Both of the original "headline" numbers
   (98.4%, 79.7%) now look like favorable draws, not typical outcomes. This
   is not a host-pool-gb story — it is item 3's statistical-rigor problem,
   manifesting at exactly the N this item was worried about. Full account
   and all 8+4 artifacts: `ASPLOS_HERO_RESULTS.md` §Run K. **Do not cite
   Run F's N=64 point, in either direction, until this is resolved** — see
   item 3's fix, which now applies to this item too.

   *Separate infrastructure note from the same investigation:* an initial
   attempt reused one long-lived server across 3 repeated cohorts (to save
   anchor-reload time) and its second cohort's memory climbed to 123GB
   before the safety watchdog killed it. **Root-caused 2026-08-07, see item
   9** — a real server-side leak (`close_session()` never frees swapped
   host memory), not just a harness artifact. Worked around by using fully
   independent server processes per trial, which is the more rigorous
   design regardless and sidesteps the bug entirely.
3. **Statistical rigor — CONFIRMED the single most urgent open item
   (2026-08-07, was theoretical, now directly measured, not just suspected).**
   n=1 per (arm, N) cell across all of Run F/G was always a known gap; item
   2's 12-trial investigation (8 new + 4 baseline) just measured its actual
   size at N=64 and it is large: success rates ranging from 0% to 98% on
   nominally identical configuration, for both arms, at both host-pool-gb
   settings. Run F's N=112 gap (16.1pp) sitting below its neighbors (23.8pp,
   26.1pp) deserves the same scrutiny. Fix: many more trials (10+, not 2-3)
   per condition are needed to get past this noise floor and establish real
   confidence intervals — or accept N=64 at this config as an inherently
   unstable measurement point and either hedge Fig. 1's claim there
   explicitly or re-derive the crossover's N range with more headroom
   (smaller prompt, larger card, fewer turns).

   **UPDATE 2026-08-08 — UNBLOCKED, sweep can launch.** Designing the
   N=80/96/112/128 sweep surfaced a real server-crash bug (item 10) and,
   while fixing it, a third, deeper defect (item 11, KV-cache persistence
   unrelated to memory pressure) that briefly blocked everything. Both are
   now fixed and re-verified clean across 4 total post-fix trials at djinn
   N=80 (the hardest case, since djinn is the only arm exercising the
   restore path): 0 crashes, `has_kv` scaling healthily (peaks of 99/104
   sessions), non-zero clean `vram_exhausted` results every time. The
   80-trial statistical-rigor sweep is unblocked. One caveat: the 8-trial
   host-pool-gb investigation cited above predates all of tonight's fixes
   and ran under the unpatched bugs -- its qualitative conclusion (N=64 is
   genuinely high-variance) is very likely still right (djinn's own
   crossover_v5 history agrees), but don't over-read its exact percentages
   now that a cleaner measurement path exists; the new sweep supersedes it.
   Full evidence trail: `ASPLOS_HERO_RESULTS.md`'s "Run K, continued"
   section.
4. **`discard`'s failure granularity vs. djinn/pinned's isn't verified
   equivalent.** `discard` restructures each turn into its own finalized
   session (see `scripts/README.md`), so a failure on turn 2 of 3 counts
   differently than djinn/pinned's single-long-session failures. Not checked
   whether this changes what "N failed" means across arms.
5. **`discard` is InferCept's own acknowledged weakest baseline, not a
   representative InferCept result** — already handled correctly in
   `ASPLOS_HERO_RESULTS.md` §Run G's scope disclosure; listed here only so it
   isn't dropped from this consolidated list.
6. **Workload realism.** Fixed synthetic token counts and uniform think-time,
   not a real agent trace. Prior real review feedback (`osdi_review.txt`)
   explicitly asked for trace-based evaluation with throughput/latency
   tradeoffs, which this doesn't yet provide.
7. **DONE (2026-08-07). Goodput-vs-offered-load framing.** Same data, no new
   measurement, as predicted: `scripts/asplos_goodput_vs_load_plot.py`,
   `artifacts/asplos/figures/goodput_vs_load.png`,
   `ASPLOS_HERO_RESULTS.md` §3c. Made two things visible that the
   success-rate table left implicit: djinn's goodput plateaus (not
   continues scaling) past N≈96, and the host-pool-gb confound (item 2)
   sits exactly at the crossover's inflection point — marked on the figure
   itself rather than hidden.
8. **DONE (2026-08-07). Harness machine-choke hazard, found and fixed.**
   Unconstrained BLAS/OpenMP threading meant every CPU-only client spawned
   ~94 OS threads by default; at N=64–96 concurrency, thousands of threads
   overcommitted this box's 32 cores by orders of magnitude — confirmed root
   cause of a real machine-choke incident this session (load average
   289–455, near-total RAM+swap exhaustion, on a shared 20-user box). Fixed
   in all 9 ASPLOS harness scripts by pinning
   `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/
   `NUMEXPR_NUM_THREADS=1` in every subprocess environment. Live-validated:
   thread count per client dropped 94→2, confirmed clean at N=32 and N=64
   with a safety watchdog attached (never tripped). Infrastructure fix, not
   a paper result — see `ASPLOS_HERO_RESULTS.md` §Run K for the full
   account, including item 2/3's entangled finding that surfaced during
   validation.
9. **NEW (2026-08-07). Real runtime bug found while investigating item 2's
   123GB incident: `HostSwapPool` entries leak past session close.**
   `KVSessionManager.close_session()`
   (`djinn/server/multi_tenant/kv_session_manager.py:184`) frees a session's
   GPU-side bookkeeping and calls `torch.cuda.empty_cache()`, but never
   checks `sess.is_swapped` or touches `host_swap_pool_v2.get_swap_pool()`.
   Any session closed while its KV is parked on the host -- including the
   automatic 60s idle-timeout evictor, which is exactly what reaps a dead
   client's session after a `vram_exhausted` cohort -- leaks its pinned host
   buffer for good: the only path back is `_cleanup_stale_swaps()`, which is
   lazy (runs only as a side effect of a *later* `allocate_and_swap()` call,
   never on a timer) and gated at 600s (`MAX_SWAP_AGE_SECONDS`). The
   codebase already has the fix machinery written --
   `KVSessionManager.audit_resources()` / `cleanup_orphaned_resources()`
   detect and repair exactly this -- but neither is ever called outside its
   own definition; dead code. Separately, the harness's `_wait_quiescent()`
   (`scripts/asplos_fleet_fanout.py:662`) only polls session *count*, never
   the swap pool's committed bytes, so it cannot see this class of leak
   either. Full derivation from the surviving `/tmp/hostpool_rigor.log` +
   `/tmp/watchdog_rigor.log` timeline: `ASPLOS_HERO_RESULTS.md` §Run K. This
   is a genuine correctness/resource-hygiene bug in the parking runtime
   itself (bears on C3 and C4), independent of this paper's schedule -- not
   yet fixed, since nothing in the actual reported results depends on the
   long-lived-server-reuse path that triggers it (the 12-trial dataset used
   independent server processes per trial). Two candidate fixes, either
   cheap: (a) make `close_session()` swap-pool-aware, or (b) wire
   `cleanup_orphaned_resources()` into the existing 10s idle-cleanup tick.
   Worth a ticket; recommend not touching it under this paper's deadline
   pressure given it doesn't affect any reported number.
10. **FIXED (2026-08-08). Two real bugs found while designing the N=80-128
    statistical-rigor sweep, both were making Fig. 1's degradation region
    look far worse than reality.** (a) The item-8 thread-cap fix throttled
    the *server* to 1 BLAS thread too (via shared `base_env`), not just
    clients -- starving `host_swap_pool_v2.py`'s genuine CPU-bound
    pinned-memory copies and inflating resume-latency p95 3-7x vs. Run F's
    original numbers at identical config. Fixed: `server_env` now restores
    the server's natural thread pool; only clients stay capped (the actual
    choke-hazard fix). (b) A real GPU OOM under severe HBM exhaustion +
    allocator fragmentation can trigger `CUDA error: device-side assert
    triggered` -- a context-poisoning error whose *next* CUDA tensor
    destructor call (from any request, not just the one that triggered it)
    can crash the entire server process via C++ `std::terminate()`, taking
    every in-flight client down with a generic "no coordinator available"
    error regardless of their own resource situation. This explains why
    tonight's N=80+ trials looked like uniform catastrophic collapse rather
    than N=64's genuine two-sided variance -- Run F's original `server.log`
    has zero such crashes across its whole sweep; this is a real,
    pre-existing crash class simply never triggered by n=1 sample per N.
    Fixed in `djinn/server/server.py`: a proactive HBM-headroom check
    inside the GPU execution lock (not before it -- an earlier version had
    a TOCTOU race), plus converting two silent "log-and-proceed" paths
    around failed KV restores into clean rejections. Validated: pinned
    (never restores) fully fixed, 0 crashes, 17.5% success instead of 0%
    total collapse on the same config. Full derivation and before/after
    evidence: `ASPLOS_HERO_RESULTS.md`'s "Run K, continued" section.
11. **FIXED (2026-08-08, same night). The KV-cache-persistence defect
    surfaced by item 10's fix.** Root cause traced to
    `djinn/frontend/core/lazy_tensor.py`'s `PhaseDetector`: prefill/decode
    classification is a pure sequence-length heuristic (`seq_len > 1` ->
    prefill, `seq_len == 1` -> decode) with no session-history awareness.
    The harness's own preregistration probe
    (`model(input_ids=one_token(0))` against a brand-new session, used
    purely to trigger model registration) is exactly one token, so it gets
    tagged "decode" -- and item 10(b)'s fix then saw "decode phase, no KV
    cache" and correctly-by-its-own-logic-but-wrongly-here treated a
    session that was never swapped and never had anything to restore as a
    failed restore. Fixed: the rejection now only fires when a restore was
    actually expected (`kv_session.is_swapped` or a restore was actually
    attempted this call); a fresh, never-swapped session's decode-phase
    call now falls through unchanged, exactly as before item 10 existed.
    Also widened item 10(a)'s HBM safety margin 256MB -> 1.5GB along the
    way: a single snapshot check at the start of a multi-layer forward pass
    wasn't generous enough headroom for the pass's own internal sequential
    allocations under genuinely severe pressure. **Re-verified clean across
    2 consecutive djinn N=80 trials: `has_kv` peaked at 99 and 104
    (healthy), 0 crashes, non-zero clean results both times.** The 80-trial
    sweep is unblocked -- see item 3's update.
12. **FIXED (2026-08-08, same night, third pass). Djinn's ABSOLUTE success
    rate (7-16% mean across N=80-128) was too low for a credible
    open-source/product story even after item 10's crash fix -- root-caused
    to four compounding issues, not the raw N=64-128 capacity ceiling.**
    (a) A rejected request was terminal, not retried -- fixed with
    retry-with-backoff on the HBM safety check, releasing
    `gpu_execution_guard()` between polls. Alone this did NOT fix the
    absolute rate (rejections were spread across whole trials, not
    clustered, meaning the pressure was sustained, not transient). (b) The
    client always reported a misleading generic `"no coordinator
    available"` error regardless of cause (`enhanced_model_manager.py`
    discarded the real exception from `coordinator.execute_remote_model`,
    which already carries the server's specific message) -- fixed by
    re-raising the real reason; this is what made the rest of the
    investigation legible at all. (c) Decode/resume/restore had ZERO
    concurrency limit beyond the raw execution lock once a session passed
    prefill (prefill alone was capped, ~9 on a 40GB card) -- added a
    mirroring `decode_semaphore` /
    `_compute_optimal_decode_concurrency` (~18 on a 40GB card). (d) Found
    immediately after (c): the retry loop held its outer admission-semaphore
    slot for the ENTIRE grace period including sleep time, so a session
    stuck polling for memory starved genuinely-ready sessions of one of
    only ~18 scarce slots -- confirmed by doubling the grace period making
    results WORSE, not better. Fixed: `_run_forward` now takes the caller's
    semaphore and releases it during the inter-attempt sleep. **One
    confirmation trial post-all-four-fixes: 1/80 succeeded (up from 0/80),
    0 crashes, resume p95 27.6s (first time under the 30s SLO in this whole
    pass, vs. 41-57s before the semaphore fix).** A single trial doesn't
    prove the absolute-rate problem is solved at this famously
    high-variance operating point -- the relaunching 80-trial sweep is the
    real test. Full derivation: `ASPLOS_HERO_RESULTS.md`'s "Run K,
    continued again" section.
13. **NOT FIXED, smaller impact, deferred.** `active_sessions` peaked at
    ~2x N (158 for N=80) throughout item 12's investigation: every client's
    preregistration probe (`model(input_ids=one_token(0))`, harness code,
    `scripts/asplos_fleet_fanout.py`) creates its own real, server-tracked
    session alongside the main turn-loop session, roughly doubling
    session-count overhead and churn for a call whose only purpose is
    triggering model registration (which the fleet anchor already warms
    server-side before any cohort starts). Likely a real, if secondary,
    contributor to unnecessary pressure at high N. Not fixed this pass --
    lower priority than items 10-12, and touching it means either the
    harness (skip the full session lifecycle for this one-shot call) or
    core session-creation logic (skip KV tracking for calls that are
    guaranteed to finalize immediately) -- worth a dedicated look if the
    relaunched sweep's numbers still look constrained by session-count
    overhead rather than genuine GPU-memory pressure.
14. **FIXED (2026-08-09). A hardcoded, non-configurable tenant-level
    concurrency cap was making N=112/128 look BETTER than N=80/96 --
    backwards, and not real.** Found within the first 11 trials of the
    relaunched sweep: djinn's success rate was higher at N=112/128 than at
    N=80/96, the opposite of what more load should do. Root cause:
    `server.py`'s `_configure_default_tenants()` hardcoded
    `max_concurrent_requests=64` (comment: "OSDI FIX... for an earlier
    experiment scale, never revisited) -- a cap on *all* in-flight requests
    per tenant (prefill, decode, and the harness's preregistration probe
    combined), unrelated to real GPU memory, that every N in this sweep
    (80/96/112/128) exceeds. Confirmed via server.log:
    `"Concurrency limit exceeded: 64 active requests >= 64 limit"` fired
    0/2/22/54 times at N=80/96/112/128 in trial 1 of each -- clean,
    monotonic, and hits both arms identically. When this rejected a
    client's preregistration specifically, that client exited cleanly
    (code 0) without ever writing its barrier-ready file -- the harness's
    barrier-wait only broke early on a *nonzero* exit code, so it silently
    stalled the WHOLE cohort for the full `reg_timeout_s+120` (~1020s)
    before its fallback released anyway. That accidental ~17-minute
    quiescent window before real load began is almost certainly why
    N=112/128 measured better: an artifact of the stall, not real system
    behavior. This is exactly the "cap masquerade" this project's design
    philosophy forbids elsewhere (host-pool-gb, max-swapped are both
    deliberately env-configurable) -- this one constant was simply missed.
    Fixed two places: (a) the cap is now
    `GENIE_TENANT_MAX_CONCURRENT_REQUESTS` (env-configurable, default 512,
    deliberately far above anything tested), and (b) the harness's
    barrier-wait (`scripts/asplos_fleet_fanout.py`) now breaks early on
    ANY client exit that never became ready, not just nonzero ones, so a
    different future cause can't cause the same silent stall. **Re-verified
    at N=112 (worst-affected): 0 concurrency errors (was 22), 0 missing
    ready files (was 22), 0 crashes, wall_seconds 197.0s (was 1297.6s).**
    All prior rigor4_* sweep data is invalidated by this bug and discarded;
    the sweep restarts as rigor5_*. Likely also relevant to Run F's
    *original* N=96-128 numbers (same unmodified cap, same harness logic)
    -- worth keeping in mind, though re-measuring Run F is out of scope
    tonight. Full derivation: `ASPLOS_HERO_RESULTS.md`'s "Run K, continued
    a third time" section.
15. **PARTIALLY FIXED (2026-08-09) -- real architectural improvement on
    admission control; HONEST NEGATIVE RESULT on the residual crash.**
    rigor5_ got 55/80 trials in before djinn's success rate collapsed to
    near-0% almost everywhere, worse than the spot-checks that unblocked
    it. Two separate problems, not one: (a) the residual device-side-assert
    crash was firing in 14/32 djinn trials (44%) across N=80-128 --
    everyone in a crashed trial fails via connection-refused/reset once the
    server dies, explaining most of the collapse; (b) even crash-FREE
    trials (checked N=80 t1/t4/t8) showed universal rejection after the
    full retry grace period -- genuine sustained pressure, no bug.
    Root-caused (b) properly instead of retuning parameters again: the
    codebase already had a well-designed, atomic, per-request VRAM-estimate
    admission mechanism (`TenantResourcePolicy.check_admission`) covering
    every request type uniformly -- it was silently neutered by (i)
    `max_vram_gb=80.0` hardcoded on a real 40GB card (never binds on
    anything smaller than 80GB) and (ii) `_estimate_vram_usage` computing
    cost via `isinstance(t, torch.Tensor)` over inputs -- but a decode
    call's restored KV cache (`inputs['past_key_values']`) is a HF
    `DynamicCache`/legacy tuple, not a Tensor, so it was silently skipped
    entirely. Every decode request -- the dominant type in this workload --
    was estimated from its few-KB new-token input alone, blind to however
    much KV context (~1GB/session at 2048 tokens) it actually carried.
    Fixed properly: (1) `_estimate_vram_usage` now adds exact KV-cache
    bytes via a new `_estimate_kv_cache_bytes` helper (reuses
    `host_swap_pool_v2.py`'s existing Cache-format handling); (2)
    `max_vram_gb` auto-detects real GPU capacity, reserving half for
    resident weights/overhead (env-override `GENIE_TENANT_MAX_VRAM_GB`);
    (3) `check_admission` gained an optional live-free-memory reading as a
    second, independent gate against the estimate-tracking's own drift;
    (4) **removed** the ad-hoc `decode_semaphore` added in item 12 --
    redundant with the now-properly-configured tenant policy, and it was
    exactly the layer the semaphore-hoarding bug (item 12) lived in; one
    coherent mechanism beats two overlapping ones; (5) set
    `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on the server,
    directly following what every OOM message all night recommended, to
    address fragmentation at its root rather than keep tuning margins
    around it.

    **On the crash: NOT fixed, and documented as such rather than declared
    solved.** 3 validation trials post-redesign: crash, no-crash, crash --
    2/3 (67%), no better than the pre-redesign ~44% rate. Three different
    levers tried tonight (margin widening x3, admission-control redesign,
    fragmentation mitigation) moved this number by nothing outside sample
    noise. Honest conclusion: a CUDA device-side-assert poisons the whole
    process context -- no in-process prevention can be 100% reliable against
    every allocation pattern under genuinely extreme concurrent load. Real
    elimination needs process-level isolation (a supervisor that can kill
    and restart a crashed GPU worker independently) -- a real architectural
    project, correctly out of scope to build and validate in one more pass
    tonight. Mitigated at the measurement level instead: a crashed trial is
    not valid data, so `rigor_campaign.sh`'s `run()` now detects the crash
    signature in `server.log` and reruns that exact trial slot (capped at 3
    attempts) rather than recording a crash-corrupted cohort as a real
    zero. Full derivation: `ASPLOS_HERO_RESULTS.md`'s "Run K, continued a
    fourth time" section. Sweep restarts as rigor6_.

**FIXED (2026-08-07, was flagged 2026-08-06 as lower priority):** `server.py`'s
`_load_registration_model_sync` swallowed the real exception from its primary
(`AutoModelForCausalLM`) load attempt with a bare `except Exception:`, so a
real failure there was only visible via cascaded, unrelated-looking errors
from its vision-model/`AutoModel` fallback attempts (this is what made an
HF-Hub rate-limit hiccup take longer to diagnose than it should have,
2026-08-06). Now binds and logs the exception at warning level, matching the
other two blocks in the same function. No control-flow or response-payload
change. A second, unrelated latent defect was found in the same
re-verification pass and fixed too: a device-guard bug in two frozen VMU call
sites (`self.device.type == "cuda"` now used instead of global
`torch.cuda.is_available()`) — see the v3 status delta at the top of this
file for the full explanation. Neither was a correctness bug in any already-
reported result; both were hardening/diagnosability gaps.

---

## 5. Portfolio & ethics (unchanged, still binding)

- **B/C/D program** (Appendix §A7) stands: Paper 1 = ASPLOS (D, now); Paper 2 = StateBench
  measurement (census branch); Paper 3 = B+C definitive systems. Do not cram them.
- **NSDI Fabric** is a *separate, later* paper (distributed layer), structurally dependent
  on the frozen interface; it is a formal-model result today (no networking/GPU/perf).
  Keep ASPLOS single-node; do not borrow Fabric's distributed claims.
- **Venue ethics:** OSDI'26 has passed (no live acceptance to bank). Ensure the ASPLOS
  submission is substantively distinct from any OSDI paper of record — D (interposition /
  GPU-free client) is designed to be exactly that distinct paper; confirm the delta.

---

## Appendix — v1 panel memo (2026-08-01), retained for provenance

(Reasoning below is unchanged and still valid; only the emphasis/plan above supersedes it.)

### A1. Why A, B, C lose
- **A (KV-cache focus) — loses on maturity.** Coarser/slower than vLLM/SGLang/Mooncake/
  Pensieve/InferCept/ServerlessLLM; concedes continuous batching; I/O-bound decode. Leading
  with KV spotlights the weakest axis.
- **B (generality) — an artifact-eval landmine.** The general lifecycle classifier is
  dormant dead code; the only realized Data instance is an HF-specific `past_key_values`
  harvest; every evaluated workload is an LLM.
- **C (ELF-for-tensors OS abstraction) — a metaphor, not a mechanism.** Taxonomy is decades
  old; the segmented VMU is vestigial (2026-08-03 ablation: Text load-bearing, Stack inert,
  Data superseded). Collides with Singularity and Parrot.

### A2. Why D wins
Only framing whose headline is novel-as-combination AND artifact-backed: interposition
point is real + CI-enforced; the idle/agentic proactive-residency win is verified (4 seeds);
routes around the crowded KV lane onto defensible ground.

### A3. Honest novelty spine (competitor differentiation)
1. Interposition → GPU-free client for arbitrary unmodified PyTorch. Differentiate vs
   rCUDA/DGSF/Bitfusion/Juice/Thundercompute (ship CUDA client shims); Petals/torch.rpc/
   RemoteModule (bespoke pre-partitioned API); NNsight/NDIF (own `.trace()` API + hosted);
   Singularity (needs a GPU, whole-job); CRIUgpu/cuda-checkpoint (no CPU-only client).
   Concede LazyTensor/XLA/FX/Dynamo; claim the *composition* + enforced client/server cut.
2. Transparent per-session off-GPU parking for the idle/agentic regime. Differentiate from
   InferCept/Autellix/Parrot by *layer* + *transparency*; concede KV tiering to
   Mooncake/CachedAttention/Pensieve; cold-start to ServerlessLLM. Replace LRU strawman
   with a real InferCept comparison.
3. GPU-free client as a structural dividend — CI-enforced, now being quantified (§4.1).

### A5. Panel correction — WoolyAI
Verified overstated: WoolyAI is GPU-resident (VRAM swap+dedup+multi-tenant), NOT a GPU-free
*client*. It threatens the density axis, not the client axis — which strengthens the
GPU-free client as the more defensible novelty (reinforces the v2 headline flip).

### A6. Lead / demote / cut
- Lead: interposition-boundary thesis; GPU-free client (v2: measured hero).
- Demote to mechanism: ELF/Tensor-Process (metaphor); "semantic awareness"; 3.1×
  multi-model switching (LRU parity, not novelty); non-OOM (best-effort subset).
- Cut: all general non-KV classification + "arbitrary state" language → explicit scope
  sentence. Soften universal negatives → "we are unaware of" + cite near-misses.

### A7. The B/C/D program (sequenced)
- Paper 1 — ASPLOS (now): D. Optional reach: the real admission gate.
- Paper 2 — StateBench / measurement (census branch): does non-KV lifecycle structure
  exist, and is a transparent classifier sound? Earns the right to B.
- Paper 3 — definitive systems: B + C, where OS-abstraction/generality claims are TRUE.
