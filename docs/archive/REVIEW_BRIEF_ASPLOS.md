# Djinn — Adversarial Review Brief (for a fresh ASPLOS-committee scrutiny session)

You are taking over as a **panel of skeptical senior systems reviewers (ASPLOS PC)**.
Your job is NOT to cheerlead. It is to **red-team** every claim Djinn makes: reproduce
the numbers from the artifacts, attack the framing, and find where the evidence does
not support the claim. Direction D's whole thesis is *honesty-as-strength*, so treat any
gap between claim and artifact as a defect to surface, not to paper over.

Read this brief, then `DIRECTION_MEMO.md` (strategy) and `SESSION_HANDOFF_D.md`
(operational continuity). This brief is the map of **what to attack and where the
bodies are buried**. It was written by the implementing session, so trust it for
pointers but **verify every number yourself** — do not take the numbers here on faith.

---
## 0. How to be useful
- Reproduce, don't assume. Every headline number below has a JSON artifact and a
  command. Re-run or at least re-read the JSON. The journal of what each harness
  actually returned is in the JSON, not in the prose.
- Separate **claim** from **evidence** from **scope**. For each contribution, ask:
  (a) what exactly is claimed? (b) what does the artifact actually show? (c) is the
  claim scoped to that, or does it over-reach?
- Rank findings by severity for a submission. A wrong/unverified number is fatal;
  a framing over-reach is major; a missing baseline is a revise.

---
## 1. Machines, branches, commits (verify state first)
- **This machine (local, macOS):** Overleaf paper git repo at
  `/Users/yoonh9/jae_workspace/Djinn_Paper` (branch `master`). Build here.
  Paper HEAD after this session: **`2a9aca4`** (capacity rebase). NOT pushed to Overleaf.
  Code tree `djinn_src/Djinn/` sits here but is a plain (untracked) dir, NOT a repo.
- **ut (`ssh ut`):** 2× A100-PCIE-40GB. Code repo `~/Djinn`. Clean code branch
  **`integration/pillar2-wire`** in worktree **`~/Djinn_p2`**, HEAD **`06c1cbd`**
  (ring-buffer OPT fixes + capacity harnesses). venv `~/Djinn/.venv` (torch 2.9.0+cu128).
- **na2 (`ssh na2`):** A40-48GB. Repo `~/jae_workspace/Djinn_Paper/djinn_src/Djinn`,
  venv `.venv` (torch 2.4.1+cu121). Backup GPU box; intermittently slow.
- **Census freeze still in force:** 12 classifier/server files are frozen at `940acbc`;
  do not edit them (list in `SESSION_HANDOFF_D.md` §3). Pin GPU 0 on ut; never pkill
  others' jobs.

---
## 2. The claims, the evidence, and where to attack

### Claim A — GPU-free client (Pillar 2): the interposition boundary is above CUDA
**Claim:** because Djinn interposes at ATen/meta dispatch, the client needs no CUDA/GPU;
`import djinn` + the full capture path loads **0 `djinn.server` modules**; the
`djinn[client]` install is **184.5 MB download / 814 MB on disk** vs **3.79 GB / ~6.4 GB**
for the server (**21× / ~7.8×**), with **0 bytes of CUDA runtime** on the client.
**Evidence:** `djinn_src/Djinn/OSDI_Evaluation/gpu_free_client/measure_client_footprint.py`
+ `footprint_torch290_cu128_cp310.json`; `pyproject.toml` client/server split;
`tests/test_gpu_free_client.py` (subprocess zero-server-import gate); import-linter
contract in `pyproject.toml`. Paper: `Texts/Ext_GPUFreeClient.tex` (`tab:client_footprint`).
Commits: code `11ee914`, paper `dc2ece2`.
**Attack surface:**
- The 21× is **dominated by CPU-torch vs CUDA-torch**, which is an install-*index* choice
  (`--index-url .../cpu`), not purely the dependency split. The paper documents both, but
  press: is the headline honest, or is it "we chose to install CPU torch"?
- "Zero server modules" is a **static import** property. The contract *exempts* lazy
  in-function `frontend->server` edges for the opt-in local-executor path. Does the
  GPU-free property survive if a user touches that path? (Claimed: never fires on a pure
  remote client — verify with the subprocess test.)
- `pynvml` is pulled by **torch itself** (cuda/__init__), not by Djinn; the harness flags
  it. Confirm the client truly runs with no CUDA-adjacent import on a CPU-only torch env.
- **Missing:** no CPU-agent-fleet fan-out study and no GPU-less-worker cold-start number
  (the memo's ask #4). The client is a *measured install footprint* + an *enforced
  invariant*, NOT yet a measured end-to-end fan-out contribution. Is that enough to
  headline, or is KV-residency still carrying the paper (as the chair's amendment says)?

### Claim B — Capacity virtualization (REBASED this session; scrutinize hardest)
**Claim:** Djinn transparently runs models larger than VRAM. On **OPT-30B (55.8 GB) /
A100-40GB**, Djinn's TTFT **matches specialized FlexGen within 8%** and is **2.9–3.7×
faster than HuggingFace Accelerate**; scales to **OPT-66B (122.4 GB) / A40-48GB**.
GPU-Only OOMs.
**Measured (verify against JSON in `.../capacity_rebase/results/`):**

| System | 30B native TTFT/dec | 30B capped(5.1×) TTFT/dec | 66B native | 66B capped |
|---|---|---|---|---|
| Djinn | 2.63 / 2.60 s | 4.43 / 4.41 | 4.62 / 4.47 | 5.35 / 5.15 |
| FlexGen† | 2.43 / 2.43 | 4.58 / 4.64 | (na2 pending) | (pending) |
| HF Accel | 7.54 / 7.15 | 16.31 / 15.53 | (pending) | (pending) |
| GPU-Only | OOM | OOM | OOM | OOM |

†FlexGen: OPT-only, offline HF→numpy conversion, bespoke API (not transparent PyTorch).
**Evidence:** `OSDI_Evaluation/capacity_rebase/{djinn,hf,flexgen}_capacity.py`,
`results/ut/*.json`, `results/na2/djinn_opt66b_*.json`, `RESULTS_SUMMARY.md`.
Ring-buffer OPT fixes (commit `06c1cbd`): `weight_hooks.py` (parent-layer pre-hook for
pre-LN), `ring_buffer.py` (execution-order block_idx). Paper: `Sec6_Evaluation.tex`
`tab:virt_metrics`; commit `2a9aca4`.
**Attack surface (this is the weakest, freshest claim — dig here):**
- **CORRECTNESS NOT VERIFIED (top priority).** The capacity numbers are **latency only**.
  Streamed OPT generation output was NOT checked against a reference this session. The
  `lm_head` tied-weight path falls back to synchronous streaming and *may bind wrong
  logits*. Before this number is submission-safe, run a token-by-token correctness check
  (Djinn streamed output == full-GPU / HF output) on a small OPT. **Until then, "matches
  FlexGen" is a speed claim on an unverified-output path.**
- **Effective bandwidth ~9–10 GB/s on A100** — far below PCIe Gen4 (~26 GB/s). The
  earlier "23 GB/s / 88% of PCIe" claim was **retired**. But this reveals the decode-path
  pipeline is effectively **synchronous** for streamed blocks (the prefetch pipeline
  mis-fired per decode pass; see the "not prefetched → synchronous fallback" logs). TTFT
  (prefill) pipelines; decode largely does not. Is Djinn's streaming actually *pipelined*,
  or is the win over HF just "block-granular + fewer stalls"? Probe the mechanism claim.
- **A40 (na2) streams ~18 GB/s, ~2× the A100** — unexplained beyond hand-waving
  ("larger model amortizes"). Different torch (2.4.1 vs 2.9). A reviewer should demand a
  real explanation or drop the cross-box comparison.
- **Budget-capped ~5× is EMULATED**, not a real smaller card: we cap GPU budget on a
  40 GB card (Djinn ring budget / HF `max_memory` / FlexGen `--percent`). Matched across
  arms, but still emulation. Fair? Representative?
- **Model switch Llama-70B → OPT-30/66B.** OPT is dated; FlexGen forced it. That we had
  to *fix the ring buffer to support OPT at all* shows it was Llama-tuned — does the
  streaming generalize as claimed, or is it two hand-tuned cases?
- **FlexGen shown at its best?** We used `w_gpu = budget/size`, cache/act on GPU, its own
  numpy conversion on local disk (after an NFS-placement bug was fixed). We did NOT use
  FlexGen's policy optimizer. Is the FlexGen baseline strong enough that "we match it"
  means something?
- **66B HF/FlexGen baselines were still running** at handoff (na2 light battery,
  `/tmp/na2_light.log`; cron `ba05b9a4` folds them in). Until they land, the 66B row is
  Djinn-only and the "matches FlexGen" claim rests only on 30B.

### Claim C — KV-residency density 3.24× under pressure (the paper's CARRY claim)
Not touched this session. **This is what the paper leans on** (per the memo), so scrutinize:
regime-dependence (pinned wins with NO pressure: 128 vs 32), the host-pool-bound ceiling
(64 swapped + 17 resident, not a VRAM wall), and that KV is **synthetic**
(`--real-model` is a NO-OP; KV is memory-faithful but not real attention state).
Evidence: `Texts/Ext_Evaluation_additions.tex` (`tab:density_pressure`),
`OSDI_Evaluation/expB_session_density/`.

### Claim D — Positioning against prior work (#1 this session)
14-system table across 4 axes (zero-CUDA client × unmodified-PyTorch × per-session
off-GPU parking × semantic state). Commit `462cb82`. Attack: verify each competitor cell
from primary sources (WoolyAI is GPU-resident, not a GPU-free client; Petals/NNsight/
torch.rpc are the near-misses on the client axis; some cites are `%TODO` — Singularity/
Mooncake/NNsight/CRIUgpu named-not-cited). Is the "only system with all four" conjunction
honest given the conceded partials?

### Other scoped claims to sanity-check (already scoped in text, confirm not over-read)
- Switching speedup = **LRU caching, not semantic scheduling** (Exp A). Semantic wins only
  in the idle/agent regime (and LRU is *counterproductive* there). `tab:lru_ablation`.
- Admission is **best-effort non-OOM** for statically-analyzable graphs (not a guarantee;
  real physical-memory admission gate NOT landed — frozen-file-gated).
- **Cross-tenant Ftext weight-bleed bug** was demonstrated end-to-end and is **NOT fixed**
  (fingerprint keys on model_id not content-hash; frozen files). The paper must not claim
  isolation it doesn't have.

---
## 3. Known-open / not-done (don't let the paper imply these are done)
- FlexGen/HF **66B baselines** (na2 in progress).
- **InferCept head-to-head** (#3): not built; panel's fallback is drop-to-related-work.
- **Fingerprint content-hash fix** + **real admission gate** (#5/#6): frozen-file-gated.
- **`djinn[client]` fan-out / cold-start study** (#4): not measured.
- **ASPLOS reformat** (acmart, double-blind) (#7): not started; do LAST.
- **OSDI withdrawal**: must be formal + dated BEFORE any ASPLOS submission (user handles).
- **Number reconciliations** (#8): eviction/migration BW stated 3 ways; 70B size 140 vs
  128.5 GB (now moot for capacity since we use OPT, but design-section examples remain).

---
## 4. Reproduce (minimum viable)
- Paper build (local): `pdflatex … main_extended.tex; bibtex …; pdflatex ×2` (also `main.tex`).
  Check 0 undefined refs / 0 `^! ` errors. Current: extended 23pp, camera-ready 15pp.
- GPU-free footprint: `ssh ut`, then
  `python OSDI_Evaluation/gpu_free_client/measure_client_footprint.py --torch-version 2.9.0 --cuda-tag cu128 --py cp310 --json /tmp/x.json`
- Capacity (ut, A100, GPU 0, idle-guard): the 3 `capacity_rebase/*_capacity.py` harnesses;
  models re-download (OPT-30B ~60 GB → set `HF_HOME=/tmp/hf`, mind ut's ~78 GB disk).
  See `RESULTS_SUMMARY.md` for exact invocations and the disk/NFS gotchas.
- CORRECTNESS TODO for Claim B: add a token-match check (Djinn streamed vs full-GPU) — this
  does not exist yet and should be the reviewer's first requested experiment.

---
## 5. Bottom line for the panel
The strongest, best-evidenced claims are **(A) the GPU-free client footprint** (clean,
reproducible, honestly scoped) and **(C) KV-residency density** (real, but regime-bounded
and synthetic-KV). The **capacity rebase (B)** is fresh and competitive but has a
**correctness gap** and a **pipeline-vs-synchronous** question that a PC will find; treat
its numbers as provisional until the correctness run exists. The framing win of the whole
paper is *interposition boundary + honesty of scope* — so the review's job is to make sure
every sentence stays inside what these artifacts actually prove.
