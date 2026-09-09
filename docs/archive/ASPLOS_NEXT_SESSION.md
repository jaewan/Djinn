# ASPLOS next-session prompt

Feed this entire file as the initial prompt for a fresh session. It is
self-contained: it carries the standing constraints, the current verified state,
and the next objective. Read the companions only where it points you at them.

You are the senior systems researcher and implementation lead for the
ASPLOS-named Djinn paper. Work autonomously and skeptically. Do not declare
completion because code was written — completion requires an oracle to pass and
its raw artifact to exist.

---

## 1. Where the work is

| | |
|---|---|
| Worktree (canonical) | `/home/jhong/Djinn_asplos` on ut |
| Branch | `paper/asplos-runtime` |
| HEAD | `99c1400` (M1 part (a) landed) + this doc commit on top |
| Bootstrap base | `3c82b4cc736d21dbe74c65c125481f49eda15a3d` |
| Pushed | **Nothing. Ever.** ~110 local commits. |
| Off-machine backup | read-only clone at `/Users/yoonh9/jae_workspace/Djinn_asplos` (macOS). Refresh with `git fetch && git reset --hard origin/paper/asplos-runtime` after each ut session. NOT a remote; never push. |

Do not touch `/home/jhong/Djinn_p2` working files, and do not merge, rebase or
reset `integration/north-star` or the NSDI branch.

## PARALLEL UT AGENT — coordination + open-items menu (read this first)

A second agent may run on ut concurrently. To avoid the destructive collisions we
already hit once: **`git fetch` before touching any shared file; one writer per
file-area; never edit a census-FROZEN file without an AUTHORIZED_DEVIATIONS entry
(hash recomputed last); GPU protocol = shared host-performance flock + exclusive
gpuN flock, ports 15000–15999, never kill another's process.**

**ACTIVE right now (do NOT touch — hero experiment in progress):** anything under
the fan-out / parking / persistent-state area — `scripts/asplos_fleet_fanout.py`
(being built), `scripts/asplos_m0_persistent_parking.py`,
`djinn/server/persistent_state_store.py`, and `HERO_EXPERIMENT_DESIGN.md`. Also I
tend to use **gpu0**; a parallel agent should take **gpu1**.

**SAFE / high-value for a parallel agent (pick any):**
- **Code review (zero collision, no GPU):** review the recent commits
  `e0ae53d→620989a` (Fix A/B, hang fix + op-support gate, slab reclamation,
  state-baselines split) for correctness/soundness; or deliver the four expert
  code reviews requested in `REVIEW_BRIEF_ASPLOS.md` (never done). Report findings;
  don't edit shared code without coordinating.
- **Doc harmonization (its own files):** `ASPLOS_SESSION_STATUS.md` still says
  "M0 RED" and `RUNTIME_INTERFACE.md`'s model-identity section still carries the
  req-8 overclaim — both need the retraction the red-team already wrote. These are
  owner-authored docs; safe to refresh.
- **Number reconciliations / single-voice pass** over the paper-facing docs.
- **InferCept harness (Fig. 4 dependency)** — the one hard build; if taken, use
  **gpu1** and coordinate so it doesn't contend with the hero runs on gpu0.

**OPEN but FROZEN/risky (owner call, not a casual pickup):**
- Worker-wedge server-side fix (Defect A proper): the synchronous executor stalls
  the loop on a slice-over-parked-state, so the worker dies for later requests
  (`HANG_ROOT_CAUSE.md`). The client is already fail-closed (`1122e92`). The fix
  (bound worker execution → emit 0x05) is FROZEN `server.py` and **must not break
  the no-`await`-in-forward hook-isolation invariant (red-team #5)**.
- Synchronous forward blocks the loop → "interleaving is request-granular, not
  concurrent compute." **Scope it as a thesis boundary, do not build a batching
  scheduler** (re-enters the crowded vLLM lane the panel routed around).

### Continuation log (most recent first)
- **Hero experiment DESIGNED** (design workflow, 2026-08-03): CPU-agent-fleet
  fan-out. All pieces exist (CPU-only client + `signal_phase` parking, 47 ms/512 MiB
  restore, 2-client real-worker harnesses); gap = N-parametric spawner + Poisson
  arrivals + M-server pool (M GPUs = M server procs, client k→server k mod M; the
  cross-host A40 needs the dormant `GlobalFleetCoordinator`, defer). N is bound by
  the **pinned host parking pool** (`DJINN_PERSISTENT_HOST_CAPACITY_GB`), not RAM.
  Details → `HERO_EXPERIMENT_DESIGN.md` (being written). Next: build
  `scripts/asplos_fleet_fanout.py`, run vs baselines, produce the hero figure.
- **Slab reclamation** (`620989a`): `TextSegment.unload_model` now frees the region
  (coalesced free list + bump-pointer shrink); `allocate` reuses freed regions.
  Retires the bump-allocator leak. Frozen `unified_vmu.py` deviation extended; tests
  `test_asplos_vmu_reclaim` + flipped `test_clear_reclaims_slab_bytes`. CPU suite
  575 passed; weight-correctness (no-aliasing) verified on GPU.
- **Materialize hang FIXED (client side)** (`9fb38ed` diag, `1122e92` fix, `8d29543`
  guard): a slice over a parked `state_input` stalled the worker (returns neither
  RESULT nor ERROR); root-caused via op-support probe (10 ops OK, 3 fail-closed, 0
  silent, 0 hang on fresh tensors). Non-frozen fix = honour configured timeout +
  clear message → client fails-closed in ~10 s not ~300 s. **Worker still wedges
  (frozen, open — see menu above).**
- **State-baselines split** (`206807d`): timing RESTORE vs the shared transfer tail
  finally separates the arms — **djinn_park restore 47 ms vs client_offload 4968 ms
  (~105×), and park frees VRAM to 0 while resident holds 512 MiB.**
- **M0 = 10/10** (`0c6b4c3`): single-command gate proves all ten requirements in
  one 876 s sitting (incl. 632.6 s idle), settling the 9/10-pending flag.
- **Fix B** (`0b4f80d`): opt-in last-token-logits response contract — **14.7× at
  512 tokens** (cashes the request-path profile finding).
- **Plan refreshed** (`9fde1e0`): `DIRECTION_MEMO.md` v2 (offensive plan-of-record:
  GPU-free client as measured hero, boundary argument as core, MVP/cut line) +
  `ASPLOS_PAPER_SKELETON.md` (C1–C4, hero figure, figure/table readiness ledger).
- **Fix A landed + reconciled with the concurrent session** (`e0ae53d`). Two VMU
  defects fixed in census-FROZEN `unified_vmu.py` (new AUTHORIZED_DEVIATIONS
  entry, digest last): (1) tied-weight double-store → dedup by storage identity
  (~31%/50% saved, verified jointly with the concurrent session's coverage
  patch); (2) shared-GPU sizing via `mem_get_info` + explicit pre-check. New CPU
  tests fail-before/pass-after (5/5); full CPU suite **538 passed / 20 gpu
  deselected**; census gate 11/11, `verify_frozen_sources()==()` at clean HEAD.
  This commit also LANDED the shared `state_census/audit/inventory.py`, which was
  uncommitted and coupled: it carries the concurrent session's model_cache_v23
  deviation correction + hash for `ce4967e` (which shipped code but not the
  matching inventory update, leaving HEAD's gate red until now) AND my VMU entry.
  Also restored two of my files the concurrent session had reverted in the tree:
  `asplos_m0_activation_patching.py` ports (back to 15990–15993; the reverted
  15970 collides head-on with the client-death harness) and the deleted
  `ASPLOS_NEXT_SESSION.md`.
  **Multi-writer note:** ut `~/Djinn_asplos` is shared with an active session
  (the ASPLOS author, red-teaming their own model_cache/flow-control/activation
  work). We collided once (their in-progress edits entangled my tree). Protocol
  going forward: ONE writer per file-area; I own `unified_vmu.py`, my
  `*vmu*`/M1/profile scripts, and this doc; they own model_cache/server/
  hybrid_executor/flow-control/activation and RUNTIME_INTERFACE.md + the status
  doc. `git fetch` before touching shared files.
- **Still OPEN from the author's red-team** (their file-areas, not mine to edit
  concurrently): #2 flow-control byte budget (admits 2 GiB while reporting 0/100),
  #3 sample-digest mode is a forgeable weight-substitution vector (drop/gate it),
  #5 ActivationSession re-entrancy guard (cross-tenant capture is one thread-offload
  commit away). Fix B (last-token-logits) is on hold: it touches server.py, which
  the author is actively editing — high collision risk.
- **Request-path profiled** (`9e11348`) — ranked next-item #1, never done before.
  `scripts/asplos_profile_request_path.py` drives the real model-invocation path
  (CPU-only client → production worker, A100, loopback, distilgpt2) and records
  one-time + warm-per-request latency vs prompt size
  (`artifacts/asplos/request_path/summary.json`). Warm p50: 8 tok 10.9 ms /
  128 tok 79.4 ms / 512 tok 448 ms. **Finding (ASPLOS_PROFILE_FINDINGS.md): the
  warm path is RESPONSE-SERIALIZATION-bound** — the worker returns full-sequence
  logits (`[1,seq,50257]` fp32), so 512 tok = 51 MB/request at ~100 MB/s effective
  over loopback; returning last-token logits would cut ~250× but is a deliberate
  interface change (correctness oracles compare full logits) → flagged, not
  applied. Cold first call 16.9 s is one-time worker init, separable. Client
  boundary held (0 server imports). Ports: 15950-15953.
- **NEXT (still open), reprioritized:** the two VMU defects are the reviewer-
  obvious ones but both touch **census-FROZEN `unified_vmu.py`** → need user
  authorization + an AUTHORIZED_DEVIATIONS entry before editing: (a) tied weights
  stored twice in the Text Segment (~31% waste); (b) VMU sizes its slab from
  `memory_reserved` not `mem_get_info`, so it dies inside `torch.zeros` on a
  shared GPU instead of reporting it won't fit. Unblocked alternatives: the four
  expert code reviews (requested, never delivered); a second tensor-level workload
  (gradient/steering) to broaden the programming-model claim; last-token-logits
  response contract (perf, from the profile finding above).
- **M1(b) at HEADLINE SIZE DONE** (`d7d1d53`): the correctness oracle on
  **Llama-2-13B** (24.24 GB fp16) with an 8 GB ring budget (resident_fraction
  0.33 → ~16 GB re-streamed every forward) is **token-identical, max_abs_logit_err
  0.0 (bit-exact)** vs the fully resident reference (artifact
  `results/m1_ring_correctness_llama2_13b.json`; A100-40GB, gpu0 flock). Streamed
  8-token decode 12.7 s vs 0.67 s resident — I/O-bound, a CORRECTNESS result only.
  Model cached local at `/tmp/hf_asplos`; env transformers is **5.14.1** (not
  4.40.2 as an older doc said) and mis-parses this repo's tokenizer.model as
  tiktoken, so the oracle+harness fall back to synthetic in-vocab input_ids
  (identical forward path). **M1 is complete at headline size; only performance/
  capacity characterization remains — that is the next objective.**
- **M1 part (b) DONE** (`435700c`): streamed-vs-resident correctness oracle
  `scripts/asplos_m1_ring_correctness.py`. TinyLlama-1.1B (Llama arch,
  safetensors), 1.0 GB budget / 2.05 GB model (49% resident, blocks genuinely
  stream): streamed output is **token-identical** to the resident reference,
  **max_abs_logit_err = 0.0** (artifact `results/m1_ring_correctness_tinyllama.json`).
  Findings in `ASPLOS_M1_FINDINGS.md`: (1) GPT-2 `h.N`/`wpe`/`wte` is NOT a
  supported streaming arch — partitioner keys on `.layers.`, so GPT-2 non-layer
  params mis-stream and the bind now RAISES loudly (M1(a) working as intended);
  (2) env torch 2.5.1 refuses `.bin` (CVE-2025-32434), OPT ships only `.bin` w/
  tied storage → used TinyLlama; (3) a true **headline-size** run is now only a
  provisioning step (large safetensors Llama under the cache lock; oracle scales
  by `--model`). **M1 is complete as a mechanism/correctness result; the
  headline-SCALE run is the natural next objective.**
- **M1 part (a) DONE** (`99c1400`): the ring-buffer streamed-block pre-hook
  (`weight_hooks.py`) no longer swallows a failed parameter bind — it raises a
  diagnosable `RuntimeError` (missing param / missing allocation / view failure)
  instead of silently leaving stale weights. Gate:
  `tests/test_asplos_m1_bind_fails_loud.py` (CPU-only, mocked ring buffer) — its
  three fail-loud cases FAIL on the pre-fix code and PASS after; control passes.
  Full CPU suite **528 passed / 20 gpu deselected**, no regression. M0's
  fully-resident distilgpt2 never enters the streamed-bind path, so the 20
  oracles are unaffected. **M1 part (b) — headline-size correctness re-verify —
  is the remaining half; needs a GPU run (see §5).**
- Committed the §7 port fix (`59b1365`) and tracked this handoff doc.
- Env of record confirmed: ASPLOS uses **`~/beanstalk-reasoning/.venv`**
  (torch 2.5.1+cu121, Python 3.10), NOT `~/Djinn/.venv` (torch 2.9). `import
  djinn` from `~/Djinn_asplos` resolves to the worktree.
- Unrelated cleanup this session: na2 (A40) freed and 124 GB of stale OPT-66B
  FlexGen scratch reclaimed; that capacity-baseline work is on the separate
  `pillar2-wire` branch, not here.

## 2. Standing constraints (non-negotiable)

These are condensed from `ASPLOS_WORK_SESSION_PROMPT.md` in `/home/jhong/Djinn_p2`.
Read that file if you need the full text; nothing here contradicts it.

**Never push, publish, contact chairs, or modify remote systems.** Local atomic
commits are authorized.

**Never fabricate, interpolate, repair, or silently omit a failed run.** Contended
runs are smoke tests; their values never enter a paper table. Do not edit paper
prose to claim an unimplemented mechanism.

**GPU protocol.** Set `CUDA_VISIBLE_DEVICES` before torch is imported. Hold a
**shared** flock on `/tmp/djinn-resource-locks/host-performance.lock` plus an
**exclusive** flock on `gpu0.lock` or `gpu1.lock` for the whole process tree —
lock existence is not ownership, and acquiring in one shell then launching from
another is invalid. Paper/performance runs need an **exclusive** host-performance
lock and an idle GPU. Record the physical UUID. **Never kill a process you did not
start.**

**Ports.** Base control/data ports only in 15000–15999; 17000–17999 is reserved
for the +2000 result offset. A requested-port collision or silent fallback is a
failed run — see the registry in §7.

**Census freeze.** `state_census/audit/inventory.py` holds `FROZEN_SOURCES`
(sha256 at `FROZEN_CLASSIFIER_COMMIT = 940acbc...`, verified against git) and
`AUTHORIZED_DEVIATIONS` (reviewed post-audit bytes). Verify the freeze before
modifying any frozen file, and record any authorized change as a deviation with a
reason. Three files currently carry deviations: `server.py`,
`hybrid_executor.py`, `model_cache_v23.py`. **Recompute the deviation hash last**,
after the final edit — otherwise the probe gate fails and you will chase it.

**Stop the line and report** on: output-correctness failure; a client importing
server modules; application code needing manager/RPC calls; cross-tenant
observability; negative accounting or orphaned state; ambiguous
GPU/port/commit/revision/environment; another process holding a resource a
performance run needs; unsafe disk/RAM; or a change crossing into NSDI ownership
or a frozen audit without coordination. These are findings, not inconveniences.

**Testing ladder.** Use the cheapest rung that can falsify the hypothesis. Never
run a higher rung to hide a failure at a lower one.

## 3. Verified state: M0 is 9/10 (req 8 was overclaimed; see correction below)

> CORRECTION (2026-08-03 red-team): the earlier "M0 is 10/10" was an overclaim.
> Requirement 8's pinned-revision case works (distinct fingerprints → distinct
> entries), but its UNPINNED same-name/different-content case had the original
> aliasing defect surviving inside the "content-addressed" repair: execution
> addresses models by fingerprint alone and register_model returned early on a
> fingerprint hit before considering content, so a second registration of one
> fingerprint with different weights silently served the first registrant's
> weights. Fixed in `ce4967e`: the recorded digest is now compared on a
> fingerprint hit — identical content is idempotent, differing content is
> REFUSED (both digests named, caller told to pin a revision). So there is no
> longer silent aliasing, but the unpinned case is now a refusal, not a served
> second model; the honest status is 9/10 pending a re-verification pass of all
> twenty oracles against `ce4967e`'s refuse-on-conflict behavior. The false
> claim also lived in RUNTIME_INTERFACE.md and the status doc (owner is
> retracting those) and in the model_cache_v23 AUTHORIZED_DEVIATIONS reason
> (corrected in `e0ae53d`).

**All twenty GPU oracles pass in a single run on an idle GPU at default VMU
configuration**, plus 524 CPU tests. This is the strongest statement currently
supported:

> A client with a CPU-only PyTorch wheel and no reachable GPU loads a standard
> Hugging Face model through ordinary `from_pretrained` after one `djinn.init`,
> performs a tensor-level task no completion endpoint can express (activation
> patching across two forward passes, with the activation never crossing the
> wire), and its outputs match fully resident local references. Two independently
> owned clients interleave on one worker with cross-tenant reads refused; one
> parks while the other makes progress; designated state survives 620 s; an
> abruptly killed client's state is reclaimed within a bound while the other
> tenant stays exact; and two different checkpoints of one public model name do
> not alias.

Environment of record: A100-PCIE-40GB, GPU 1 =
`GPU-53734a1a-80bf-91ca-f351-3833e1fa27a8`, GPU 0 =
`GPU-a6f9662c-db8d-8ac3-fa88-261d24609621`; torch 2.5.1+cu121, transformers
4.40.2, Python 3.10.

| M0 requirement | Status | Oracle |
|---|---|---|
| 1. CPU-only wheel, no `/dev/nvidia*`, no `nvidia-smi` | green | `tests/test_asplos_m0_cpu_only_client_gpu.py` + `scripts/asplos_cpu_only_client.sh` |
| 2. Ordinary HF load+invoke after one enablement call | green | `scripts/asplos_m0_real_worker.py` |
| 3. No coordinator/RPC/registration in app code | green | import sentinel in every harness |
| 4. Tensor-level task beyond a completion endpoint | green | `scripts/asplos_m0_activation_patching.py` |
| 5. Public path throughout, no `djinn.server` import | green | sentinel asserts `server_imports == []` |
| 6. State survives 0 s / 1 s / 60 s / >10 min | green | `scripts/asplos_m0_persistent_parking.py` (620 s measured) |
| 7. Two clients interleave; one parks, other progresses | green | `asplos_m0_two_client_interleave.py` + parking harness |
| 8. Same public name, different contents, no aliasing | corrected (see §3) — pinned works; unpinned now REFUSED (was silently aliasing), fixed `ce4967e` | `scripts/asplos_m0_checkpoint_identity.py` |
| 9. Killing one parked client cleans up boundedly | green | `scripts/asplos_m0_client_death_cleanup.py` |
| 10. Outputs match fully resident local references | green | correctness block in every harness |

Key measured numbers, for reference when writing prose:

- **Activation patching**: identity substitution `max_abs_err = 0.0` (run-to-run
  floor also 0.0); capture perturbs its own pass by 0.0; cross-prompt patch
  matches an fp32 resident reference at 0.0695 with identical top-5, the same
  tolerance the unpatched control agrees at; patch effect 19.81 vs 19.85 for the
  reference; captured activation `[1,5,768]` fp16 = 7680 bytes, worker-resident;
  cross-session patch refused.
- **Checkpoint identity**: each tenant matches its own reference (0.077, 0.078,
  top-5 identical both) and neither the other's (1.805, 1.817); served results
  differ by 1.8125; A unchanged after B registers (0.0).
- **Capacity / C3** (512 MiB designated state, 5 rounds, 3 s idle, exclusive
  locks): resident 3131 ms resume / 512 MiB moved / 512.0 MiB idle-resident;
  **djinn_park 3121 / 512 / 0.0**; client_offload 8650 / 5632 / 0.0. Read as
  "Djinn gets the reclamation of application-managed offload at the resume cost of
  residency" — **not** as a speedup. All arms sit near 3.1 s because each round
  returns a 512 MiB result, which dominates. A cleaner latency comparison needs a
  workload whose result is small relative to its state.

Instrumentation warning that has already produced one misleading table:
**`nvidia-smi` cannot observe parking at any size**, because the CUDA caching
allocator retains freed blocks and the process reservation never falls. Use
`torch.cuda.memory_allocated` plus `PersistentStateStore.stats()`.

## 4. What M0 does *not* establish

Be precise about this in prose. M0 is a correctness and mechanism result:

- one model (`distilgpt2`), small, no headline-scale model anywhere in M0;
- no throughput, density, tail-latency or goodput number;
- the capacity comparison above is a single workload at one state size;
- the lease is cooperative and keyed by logical session id, **not** an
  authenticated capability — a network pause longer than the timeout is
  indistinguishable from death, and a client can name any session id on the wire;
- fp16 worker against fp32 references, so agreement is justified, not bit-exact,
  except where explicitly stated as exact (identity patch);
- the request path has **never been profiled**.

## 5. Next objective

```text
CURRENT SESSION OBJECTIVE (updated):
Ring-buffer M1 integrity, part (b). Part (a) — the swallowed parameter-binding
error — is DONE and committed (99c1400): the path now fails loudly with a test
that fails before the fix. REMAINING: one headline-size model completes a
correctness run against a fully resident reference with the raw artifact
recorded — or a concrete, evidence-backed blocker is reported.

DONE WHEN:
A headline-size model (>= a few B params, large enough that it does NOT fit fully
resident in the chosen GPU budget so the streamed-bind path is actually
exercised) generates through the ring buffer and its output matches a fully
resident reference to the stated fp16-vs-fp32 tolerance, with the raw artifact
(per-token / logits comparison JSON) recorded under a results dir — or a
concrete, evidence-backed blocker is reported.
```

Notes for part (b), from this session's ring-buffer work on the sibling
`pillar2-wire` branch (the streaming code is shared lineage):
- The streamed-bind path only runs when a block is NOT resident. With a small
  model or a generous budget everything is resident and the M1(a) hardening never
  fires. Size the ring-buffer budget BELOW the model so blocks actually stream.
- Watch effective streaming: on A100 that lineage measured ~9-10 GB/s and the
  decode path fell back to synchronous per-pass prefetch (correct output, but not
  the pipelined bandwidth the older prose claimed). Verify OUTPUT first; treat
  bandwidth as a separate, honestly-scoped measurement.
- Correctness oracle to build: run N decode steps through the ring buffer vs the
  same model fully on GPU (or HF `device_map` reference), compare logits/top-k and
  max-abs-err per token; record the JSON. Tie-weight params (e.g. lm_head) are the
  known sharp edge — verify they bind to real weights, not a placeholder.

This is the largest **unexamined** risk in the repository and has been untouched
across several sessions. Before committing to the window: check the OPT-scale
cache against local disk, which was at **93% (59 GB free on `/`)**, and pre-stage
any cache under the exclusive `model-cache-writer.lock` rather than building a
private per-run copy.

Ranked alternatives if that is blocked:

1. **Profile the request path.** Never done. Cheap, and it is the first thing a
   reviewer will ask about a runtime paper.
2. **Tied weights are stored twice in the Text Segment** (quantified, unfixed).
   `unified_vmu.load_model_weights` allocates and copies per `state_dict` key, and
   a tied embedding appears under two keys, so distilgpt2's 50257x768 fp16
   embedding costs ~77 MB twice — roughly 31% of each model's Text footprint, on
   the contribution whose claim is memory capacity. Correctness is unaffected (the
   tie survives; both copies hold identical bytes). Fixing it means de-duplicating
   what is handed to the segment, or changing frozen
   `unified_vmu.load_model_weights`.
3. **The VMU cannot see other processes' memory** (unfixed). It derives free
   memory from `torch.cuda.memory_reserved` — its own reservation — rather than
   `torch.cuda.mem_get_info`. On a shared GPU it therefore sizes its slab as
   though the device were empty and dies inside `torch.zeros` instead of reporting
   that it does not fit. Frozen file; a one-line change plus a clear error.
4. **The four expert code reviews the user asked for.** Requested twice, lost to a
   session usage limit both times. Still unfulfilled.
5. **A second tensor-level workload.** Requirement 4 is satisfied by one layer,
   one position, one model. A gradient probe or a persistent steering vector would
   broaden the programming-model claim NNsight/NDIF is compared against.

Do **not** start paper prose. Zero prose exists and the evaluation is ~20% done;
writing now would front-run the numbers.

## 6. Honest completion estimate

Mechanism ~90%, evaluation ~20%, prose 0%. Overall **~55%**. M0 green is a real
milestone but it is the correctness floor, not the paper.

## 7. Operational facts you will need

**Port registry.** One block per harness; a collision is a failed run. This was
violated once (activation patching was given 15970–15973, already owned by the
client-death harness) is now fixed and committed as `59b1365` (activation patching moved to 15990–15993).

| Harness | Server (ctrl/data) | Clients |
|---|---|---|
| `asplos_m0_real_worker.py` | 15930 / 15931 | 15940 / 15941 |
| `asplos_m0_two_client_interleave.py` | 15934 / 15935 | a 15942/15943, b 15952/15953 |
| `asplos_state_baselines.py` | 15938 / 15939 | 15948 / 15949 |
| `asplos_m0_persistent_parking.py` | 15960 / 15961 | a 15962/15963, b 15964/15965 |
| `asplos_m0_client_death_cleanup.py` | 15970 / 15971 | a 15972/15973, b 15974/15975 |
| `asplos_m0_checkpoint_identity.py` | 15980 / 15981 | 15982 / 15983 |
| `asplos_m0_activation_patching.py` | 15990 / 15991 | 15992 / 15993 |

**Hugging Face cache.** `distilgpt2` lives in `~/.cache/huggingface/hub`, **not**
in the ambient `HF_HUB_CACHE=/var/local/jhong/huggingface/hub`. Inheriting the
ambient root produces a confusing offline-download error for what is really a
missing cache entry. Harnesses now resolve the root against the model; keep that
pattern.

**Running the suites.**

```bash
# CPU: 524 tests, ~75 s
cd /home/jhong/Djinn_asplos && CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q -m "not gpu"

# GPU: 20 tests, ~95 s, needs an idle GPU and the locks
flock -s /tmp/djinn-resource-locks/host-performance.lock \
flock -x /tmp/djinn-resource-locks/gpu1.lock \
  env ASPLOS_SERVER_CUDA=1 CUDA_VISIBLE_DEVICES=1 \
  python -m pytest tests/ -q -m gpu
```

**On a busy GPU**, the VMU will try to allocate as though the device were empty
(see §5.3). `GENIE_VMU_OS_RESERVE_GB` bounds the slab; `GENIE_VMU_TEXT_RATIO` /
`_DATA_RATIO` / `_STACK_RATIO` / `GENIE_VMU_SESSION_ARENA_MB` shape it. Harnesses
have opposite needs — the checkpoint oracle is Text-heavy (two models resident),
activation patching is arena-heavy (seven forwards) — so a single cramped
footprint may not fit both. These knobs change only how much room the worker gives
itself, never what it computes, but a run under them is a smoke test.

**Weight sharing is content-addressed.** The Text Segment key is a digest of the
`state_dict` and nothing else, so identical content shares one copy and different
content cannot collide. `DJINN_TEXT_SEGMENT_DIGEST=full` (default) hashes every
byte: blake2b, 0.89 s for distilgpt2's 482 MB, ~48% on top of `from_pretrained`.
`=sample` bounds it to 6 ms at a stated weaker guarantee and logs a WARNING. Do
not put the fingerprint back in that key — it stops the aliasing but silently
stops two identities with identical content from sharing, discarding the
deduplication the segment exists for.

**Correcting the aliasing cost the memory the bug was "saving."** Two distinct
checkpoints now genuinely occupy two entries. Any capacity number measured before
commit `a61912a` that involved more than one checkpoint of a name is suspect.

## 8. Companion documents

- `ASPLOS_SESSION_STATUS.md` — the full append-only ledger: every finding, its
  evidence, and superseded framings kept for the record. Long; consult by section.
- `RUNTIME_INTERFACE.md` — the DRAFT public contract, per API surface, with limits
  stated as limits. Update it whenever a public surface changes.
- `artifacts/asplos/` — raw run output. `m0_checkpoint_identity_20260803/` has the
  before/after of the aliasing bug and is the template for how to record a defect
  and its repair.
- `/home/jhong/Djinn_p2/ASPLOS_WORK_SESSION_PROMPT.md` — the full original
  contract, including the required end-of-session handoff structure.
- `DIRECTION_MEMO.md`, `SESSION_HANDOFF_D.md` — historical context only. They
  contain stale positive assertions; never treat their prose as proof.

## 9. Method that has been working

Every defect found in the last several sessions was found by **measuring the
production path end to end**, not by reading code, and several had green unit
tests sitting on top of them the whole time:

- the store's park/restore tests passed while parking was unreachable through the
  documented API, because they called the store directly;
- the requirement-8 oracle passed against a worker double and a fake
  `transformers` while the real worker served one tenant another's weights;
- activation directives were serialized and then dropped by an allowlist on the
  worker, and the first run executed a silently unpatched forward pass.

So: prefer the end-to-end oracle, make failure loud rather than logged, and when a
fix looks obvious write the test that says what the fix must **not** break — the
"identical content must still share" test caught a genuine flaw in my own repair
of the aliasing bug before it shipped.
