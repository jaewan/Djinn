# Djinn — Session Handoff (Direction D to completion)

You are taking over the Djinn project to finish it under **Direction D**. Read this whole file
first, then `DIRECTION_MEMO.md` (the authoritative strategy). Do not re-open the direction
decision — it was made by a cross-examined 5-expert panel (vote D×5). Your job is to execute the
remaining D work to a submittable ASPLOS extended paper, honestly and reproducibly.

---
## 0. TL;DR mission
Finish the **extended paper** on **Direction D**: "the framework-dispatch (ATen/meta-device)
boundary is the right waist for GPU disaggregation — simultaneously *above CUDA* (→ GPU-free
transparent client) and *semantically rich* (→ intent-driven per-session KV residency)." Carry
the paper on the **KV-residency evidence** (3.24× density under pressure); the **GPU-free client +
interposition boundary** is the differentiator. Own the KV scope; do NOT claim general non-KV
segmentation or an OS abstraction (both were verified to be aspirational in the code).

---
## 1. Machines & environments
- **This machine (local, macOS)** — the **Overleaf paper git repo** lives here:
  `/Users/yoonh9/jae_workspace/Djinn_Paper` (git remote = Overleaf). Build the paper here.
  A CPU venv for `lint-imports` may exist at `/tmp/djinn_lint_venv` (recreate if gone:
  `python3 -m venv /tmp/djinn_lint_venv && .../pip install import-linter numpy && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e djinn_src/Djinn --no-deps`).
- **ut (`ssh ut`)** — **2× NVIDIA A100-PCIE-40GB**. Code repo at `~/Djinn`. Python env
  `~/Djinn/.venv` (**torch 2.9.0+cu128**). This is the primary experiment box.
  **A second agent session (the "census session") also works on ut** — see §3 coordination.
- **na2 (`ssh na2`)** — **A40 48GB**, env `.venv` (**torch 2.4.1+cu121**), repo at
  `~/jae_workspace/Djinn_Paper/djinn_src/Djinn`. Backup GPU box; was intermittently unavailable.
  Torch differs from ut (2.4.1 vs 2.9) — validate on the box you quote numbers from.

---
## 2. Git topology (READ — easy to get wrong)
Two SEPARATE repos:
1. **Paper** = the local Overleaf repo (`/Users/yoonh9/jae_workspace/Djinn_Paper`, branch `master`).
   The code tree `djinn_src/` is NOT tracked here. Recent commits: `5eb5816` (A100 numbers +
   memo), `eb72334` (D framing pass). **Committed locally, NOT pushed to Overleaf** — pushing is
   outward-facing; do it only when the user explicitly asks.
   - Commit gotchas on this repo: global `commit.gpgsign=true` **hangs** commits on a passphrase
     prompt — use `git commit --no-gpg-sign -F <msgfile>`. Heredoc-in-`$()` also hangs; write the
     message to a file and use `-F`. A repo-local identity (`dominico1004 <dominico1004@gmail.com>`)
     and `commit.gpgsign=false` are already set locally.
2. **Code** = the ut repo `~/Djinn`.
   - `~/Djinn` is on branch **`integration/census-audit`** (the census session's; HEAD `be60167`),
     with ~21 uncommitted files that are OUR working copy (same content as the pillar2-wire branch).
   - **Your clean code branch is `integration/pillar2-wire`** in the worktree **`~/Djinn_p2`**
     (HEAD `dbe9826`): Pillar-2 wire relocation + import-linter contract + bf16 codec + A100
     experiment artifacts + the memo. Commit new CODE here.
   - The editable `pip install -e` points at `~/Djinn`, so `import djinn` from either dir resolves
     to `~/Djinn`'s tree. To RUN experiments against our code, run from `~/Djinn` (its working tree
     already has our changes) or reinstall `-e ~/Djinn_p2` in a fresh venv.

**Sync rule:** when copying local→ut, use **targeted per-file `rsync` (NO `--delete`)**. A prior
`rsync --delete` over `~/Djinn` clobbered concurrent work; and `rsync -R` has silently missed a
file once — always verify after sync and clear stale `.pyc` for moved/shimmed modules.

---
## 3. Coordination with the census session (HARD CONSTRAINT)
A parallel session runs a **classifier audit** on ut branch `integration/census-audit`. It
**froze 12 classifier/server source files** at commit **`940acbc`** so it can measure the shipped
classifier as-is. **DO NOT edit these frozen files** until the user says the census freeze is
lifted (editing them breaks the audit — it happened once and had to be reverted):
```
djinn/frontend/core/operation_classifier.py   djinn/server/meta_simulator.py
djinn/frontend/core/srg_enrichment.py         djinn/server/hybrid_executor.py
djinn/server/model_cache_v23.py               djinn/server/state_cache.py
djinn/backend/runtime/unified_vmu.py          djinn/server/server.py
djinn/core/fingerprint_policy.py              djinn/server/semantic_memory_manager.py
djinn/core/enhanced_model_manager.py          djinn/server/optimizations/tensor_registry.py
```
Check: `cd ~/Djinn && python -c "from state_census.audit import FROZEN_SOURCES,FROZEN_CLASSIFIER_COMMIT; print(FROZEN_CLASSIFIER_COMMIT[:12]); [print(s.path) for s in FROZEN_SOURCES]"`.
The census's own conclusions are in `~/Djinn/state_census/audit/DECISION_MEMO.md`.

**GPU etiquette on the shared box:** pin your work to **GPU 0** (`CUDA_VISIBLE_DEVICES=0`), leave
GPU 1 for the census session / other users. Another user runs jobs on the A100s intermittently —
**check `nvidia-smi` first; spin/sleep-wait until idle** (util<10% AND <2GB used) rather than
contending. **Never `pkill` a process you didn't start.** Pick a free port; don't disturb 5556 if
something else owns it.

---
## 4. What is already DONE (verified)
**Code (branch `integration/pillar2-wire`):**
- Pillar-2 wire relocation: CUDA-free `serialization`/`fast_serialization`/`profiling_context`/
  `transport` moved to a neutral `djinn/wire/` package; re-export shims at old `djinn.server.*`
  paths; client imports zero server modules. import-linter layering contract is **green + a
  BLOCKING CI job**. bf16 weight codec fixed (bit-exact + fail-closed) + tests. **13/13 GPU tests
  pass on A100.** Full CPU suite ~397 passing.
**Experiments (A100 40GB) — committed under `OSDI_Evaluation/`:**
- Exp A (LRU vs semantic, 4 seeds): switching win = LRU caching, NOT semantic; in the idle/agent
  regime LRU is counterproductive (85ms switch, 10–28% resident) while semantic = 0ms/100%.
- Exp B (session density, PRESSURE regime): **djinn 81 vs pinned 25 = 3.24×**, flat ~88ms, pinned
  OOMs at 26; djinn bounded by the 64GB host pool (64 swapped + 17 resident), not the 100-cap.
  No-pressure counterpoint: pinned 128 vs djinn 32 (regime-dependent — both reported).
- Round-trip: warm 12–18ms, cold 0.3–0.45s (one-time; the earlier 2936ms was first-CUDA-init, not
  a torch-2.9 regression). Ftext demo: cross-tenant weight-bleed confirmed end-to-end (Text dedup
  keys on model_id, not fingerprint).
**Paper (Overleaf repo):** A100 numbers integrated into the eval; **Direction-D framing pass done**
(abstract/intro/Sec3/conclusion/related-work) — extended builds **22pp**, camera-ready **15pp**,
0 undefined refs. Generality/"arbitrary state"/"correct by construction" claims cut or scoped.

**Added in the LATEST session (see `REVIEW_BRIEF_ASPLOS.md` for the scrutiny map):**
- **#4a GPU-free client footprint** — packaging split (`pyproject.toml` client/server extras),
  reproducible harness `OSDI_Evaluation/gpu_free_client/measure_client_footprint.py` + JSON
  artifact. Measured: client 184.5 MB download / 814 MB installed vs server 3.79 GB / ~6.4 GB
  (21× / ~7.8×), 0 CUDA bytes on client, 0 server modules on import. Paper `Ext_GPUFreeClient`
  (`tab:client_footprint`). Commits: code `11ee914`, paper `dc2ece2`.
- **#1 positioning table** — one verified 14-system, 4-axis table; two overlapping tables merged;
  honest conjunction (concedes Petals/NNsight/torch.rpc on GPU-free; Mooncake/InferCept/Pensieve
  on parking). Some cites `%TODO`. Paper commit `462cb82`.
- **#2 capacity rebase (retires 70B/L4/24GB/3.21×)** — measured OPT-30B on **A100-40GB** and
  OPT-66B on **A40-48GB**, 3-way vs FlexGen + HF Accelerate (FlexGen forces OPT). Djinn matches
  FlexGen within 8% TTFT, 2.9–3.7× vs HF; GPU-Only OOMs. Ring-buffer OPT fixes landed
  (`weight_hooks.py` parent-layer pre-hook, `ring_buffer.py` execution-order block_idx — NOT
  frozen files). Harnesses+artifacts under `OSDI_Evaluation/capacity_rebase/`. Commits: code
  `06c1cbd` (on `pillar2-wire`), paper `2a9aca4`. Extended now **23pp**, camera-ready 15pp, 0
  undefined. **CAVEAT: capacity numbers are LATENCY-ONLY; OPT output correctness NOT yet verified
  (lm_head tied-weight synchronous fallback) — see brief §2 Claim B. Effective BW ~9–10 GB/s
  (A100) means decode is effectively synchronous; the old 23 GB/s/88%-PCIe claim was retired.**
- **na2 OPT-66B HF/FlexGen baselines**: light battery running (`/tmp/na2_light.sh`); session-only
  cron `ba05b9a4` folds them into `tab:virt_metrics` + amends the commit when all 4 JSONs land.

**Current HEADs:** paper (local `master`) `2a9aca4`; code (`integration/pillar2-wire`, `~/Djinn_p2`)
`06c1cbd`. Neither pushed. Paper commits are `--no-gpg-sign` (global gpgsign hangs).

---
## 5. Remaining work to finish D (prioritized)
Legend: [CPU]=no GPU, [A100]=needs ut GPU, [FROZEN]=blocked on census freeze lift, [OUT]=outward-facing (ask first).

1. **[DONE — commit `462cb82`] Disaggregation positioning table** — 14 systems, 4 axes, verified
   from primary sources, tables merged. Remaining nit: a few `%TODO` cites (Singularity/Mooncake/
   NNsight/CRIUgpu named-not-cited).
2. **[DONE — commits `06c1cbd`/`2a9aca4`] FlexGen baseline + capacity rebase.** Retired 70B/L4;
   now OPT-30B/A100-40GB + OPT-66B/A40-48GB, 3-way vs FlexGen + HF. **OPEN:** (a) OPT-output
   correctness run (latency-only so far); (b) na2 66B HF/FlexGen baselines (cron `ba05b9a4`);
   (c) explain/justify decode being effectively synchronous (~9–10 GB/s A100).
3. **[A100] InferCept head-to-head** on the idle/agent regime, to retire the LRU strawman in Exp A.
   NOTE: no harness exists yet — building a FAIR one is nontrivial (InferCept is vLLM-based, a
   different serving stack). If a fair comparison is infeasible in scope, the honest move is to DROP
   it and keep InferCept as a related-work contrast (the panel's fallback). Decide with the user.
4. **[PARTIAL — commits `11ee914`/`dc2ece2`] `djinn[client]` packaging split** → footprint delta
   DONE (21×/7.8×, measured). **STILL OPEN:** GPU-less-worker cold-start + CPU-agent-fleet fan-out
   study (the memo's ask to make the client a *measured* contribution, not just footprint+invariant).
5. **[FROZEN] Fingerprint `model_id` → content-hash** fix (kills the demonstrated cross-tenant Ftext
   bug; `fingerprint_policy.py`/`model_cache_v23.py`/`unified_vmu.py` are frozen). After the freeze
   lifts, land it on `pillar2-wire` and present as the "we measured this, then fixed it" arc.
   Similarly the frozen fixes: real admission gate (physical `mem_get_info` + activation peak,
   covering decode) and fix/delete the dormant classifier.
6. **[A100, optional reach] Real admission gate** — the one OS-flavored (C-adjacent) increment that
   fits the window and doesn't require displacing PyTorch's allocator. Converts non-OOM from a
   caveat to an enforced, testable mechanism. Frozen-gated (touches `server.py`/`meta_simulator.py`).
7. **[CPU] ASPLOS reformat**: `usenix.sty` → ACM `acmart` (sigconf); **double-blind** anonymization
   sweep (author block, repo/artifact pointers, "our prior work"); fit the ASPLOS page limit from
   the 22pp draft. Do this LAST, once framing/content settle.
8. **[CPU] Number reconciliations still open** (need ground truth): eviction/migration bandwidth
   stated 3 ways (Sec5 ≈24 GB/s vs Sec6 6.5 evict / 13.2 restore); 70B size 140 GB vs 128.5 GB FP16.
9. **[CPU] Single-voice harmonization** pass over the full extended paper after the above.

Startable NOW without GPU or freeze: **4b (client fan-out prep), 7-prep, 8, 9.** (#1, #2 core,
#4a done this session.) **First thing a review session should do: read `REVIEW_BRIEF_ASPLOS.md`
and run the OPT-output correctness check for Claim B (does not exist yet).**

---
## 6. How to build / test / run
**Build paper (local):** `cd ~/jae_workspace/Djinn_Paper && pdflatex -interaction=nonstopmode main_extended.tex && bibtex main_extended && pdflatex main_extended && pdflatex main_extended` (repeat for `main.tex`). Check: 0 undefined refs, 0 `^! ` errors.
**lint-imports (local):** `/tmp/djinn_lint_venv/bin/lint-imports` in `djinn_src/Djinn` — must say KEPT / 0 broken.
**CPU tests (ut, GPU-safe):** `ssh ut 'cd ~/Djinn && source .venv/bin/activate && CUDA_VISIBLE_DEVICES="" python -m pytest -q -m "not gpu"'`
**GPU tests (ut):** same with `CUDA_VISIBLE_DEVICES=0 python -m pytest -m gpu -q`.
**Round-trip (ut):** server binds DATA port **5556** (not arbitrary `--port`). Start
`python -m djinn.server --port 5556 --gpu 0`, wait for `:5556`, then
`python OSDI_Evaluation/roundtrip_smoke.py --model gpt2 --server 127.0.0.1:5556 --iters 5`;
kill only your own server PID.
**Exp A:** `python OSDI_Evaluation/ablation/scripts/expA_lru_vs_semantic.py --workload both --n 40 --seed 42 --output <json>`
**Exp B (pressure):** `python OSDI_Evaluation/expB_session_density/session_density_harness.py --gpu 0 --model llama-2-7b --seq-len 2048 --arms djinn,pinned --n-start 8 --n-step 8 --n-max 160 --refine --active-fraction 0.2 --host-pool-gb 64 --out-dir <dir>` (`--real-model` is currently a NO-OP; synthetic KV is memory-faithful).
**Ftext demo:** `python OSDI_Evaluation/ftext_collision_demo.py --gpu 0`.
Long runs: launch in background and poll `nvidia-smi`; a good-citizen battery template is `/tmp/gpu_battery.sh` (idle-guard, GPU-0 pin, own-PID-only cleanup).

---
## 7. Hard rules (do not violate)
- **Never fabricate or interpolate a number.** Report harness failures verbatim. If an experiment
  can't run, say so.
- **Respect the census freeze** (§3). Don't edit frozen files; don't `rsync --delete` ut; pin GPU 0.
- **Commit when the user asks; don't push to Overleaf or any remote without explicit ask** (outward-facing).
- **OSDI withdrawal must be formal, dated, and confirmed BEFORE any ASPLOS submission** (dual-submission
  bright line). The D rescoping is needed for the OSDI camera-ready too, so it isn't wasted either way.
  The user handles the withdrawal with the PC.
- Keep every claim scoped to what the artifact demonstrates (KV only; non-OOM best-effort/static;
  density = pressure regime; switching = caching). The whole point of D is honesty-as-strength.
- Verify competitor/SOTA claims from primary sources; don't assert product capabilities from memory.

---
## 8. Key documents
- `DIRECTION_MEMO.md` — authoritative strategy (Direction D, why A/B/C lose, novelty spine, B/C/D
  program, next moves). READ IT.
- `~/Djinn/state_census/audit/DECISION_MEMO.md` (on ut) — census conclusions.
- `H100_RUN_HANDOFF.md` — older experiment-run handoff (superseded for direction by this file).
- Paper eval: `Texts/Ext_Evaluation_additions.tex` (A100 numbers, `tab:density_pressure`,
  `tab:lru_ablation`, `tab:e2e_latency`), `Texts/Sec6_Evaluation.tex` (core H100/L4 results).
