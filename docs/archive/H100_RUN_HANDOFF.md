# Djinn — H100 experiment run (session handoff)

> Paste this file's contents as the first message in a fresh Claude Code session on
> the H100 machine (after moving `~/Djinn` there). It is self-contained.

## Context (read first)
Djinn is a framework-level GPU disaggregation system: it interposes at PyTorch's
ATen dispatch (`__torch_dispatch__`), infers shapes on the `meta` device, builds a
Semantically Rich Graph (SRG) on a CPU-only client, and executes on a remote GPU
server that manages memory as ELF-style Text/Data/Stack segments.

Status: the paper was ACCEPTED at OSDI'26 but is being WITHDRAWN and retargeted to
ASPLOS as the "extended" two-pillar version (Pillar 1: transparent stateful
disaggregation; Pillar 2: GPU-free client). In a prior session the codebase was
hardened (no-pickle security, Class-B GPU memory-safety verified under
compute-sanitizer, bf16/dtype correctness, GPU-free client decoupling) and given a
round of performance fixes — including a real 2x-GPU-compute bug (a duplicated
execution loop in `djinn/server/subgraph_executor.py`). Everything was validated on
an A40: **77 tests green, warm round-trip ~11-13 ms**.

## Your job THIS session
Run the headline experiments on the H100, collect REAL numbers, sanity-check them
against the A40 dev values below, and report a table mapping each number -> the paper
location it fills. Do NOT edit the paper `.tex` yet (the numbers/finish pass is
separate). **Never fabricate a number** — if a harness fails, report the failure and
its traceback verbatim.

## Repo layout (on this machine)
- Code root: `~/Djinn`  (package `~/Djinn/djinn`, tests `~/Djinn/tests`,
  experiments `~/Djinn/OSDI_Evaluation`)
- Paper: `~/Djinn/Paper`  (`main.tex` = camera-ready 15pp; `main_extended.tex` =
  extended 21pp; sections in `Texts/`; refs in `sample.bib`)
- Python env: `~/Djinn/.venv` — `source ~/Djinn/.venv/bin/activate`
  NOTE: torch was 2.9.0+cu128 on the prior machine; the code was originally
  validated on 2.4.1. Confirm `torch.cuda.is_available()` and watch for any
  behavioral drift on the newer torch before trusting numbers.

## Step 0 — sanity
1. `nvidia-smi` — the GPU MUST be mostly free (experiments allocate many GB; a busy
   GPU causes OOMs that look like failures but aren't regressions).
2. `source ~/Djinn/.venv/bin/activate && python -c "import torch;print(torch.__version__, torch.cuda.is_available())"`
3. `cd ~/Djinn && python -m pytest -q`  -> expect **77 passed**. (The test
   `test_ws1c_lease_drain` needs ~19 GB free VRAM; an OOM there means the GPU is
   busy, not a code bug — it passed 77/77 on a free A40.)

## Step 1 — Round-trip (Exp C, real client<->server)
The A40 used an atomic launch script at `/tmp/rt_all.sh` which is NOT on this
machine. Recreate it:

    cat > /tmp/rt_all.sh <<'EOF'
    #!/usr/bin/env bash
    cd ~/Djinn
    source .venv/bin/activate
    pkill -9 -f djinn.server 2>/dev/null; sleep 2
    PYTHONUNBUFFERED=1 python3 -m djinn.server --port 5556 --gpu 0 > /tmp/srv_rt.log 2>&1 &
    SPID=$!
    for i in $(seq 1 45); do
      if ss -tln 2>/dev/null | grep -q ':5556 '; then echo "SERVER READY"; break; fi
      sleep 2
    done
    ss -tln 2>/dev/null | grep -q ':5556 ' || { echo "SERVER NEVER BOUND"; tail -20 /tmp/srv_rt.log; kill -9 $SPID; exit 1; }
    timeout 180 python3 OSDI_Evaluation/roundtrip_smoke.py --model gpt2 --server 127.0.0.1:5556 --iters 3 2>&1 | grep -vi "futurewarning\|import pynvml"
    echo "CLIENT_EXIT=$?"
    kill -9 $SPID 2>/dev/null
    EOF
    bash /tmp/rt_all.sh

Note the server binds the DATA port 5556 (not `--port`'s control port) — wait for
":5556" to appear. Expect: warm ~11-13 ms, cold ~450 ms, `out_shape [1,1,50257]`
for gpt2. On H100 expect warm <= A40. This exercises the patched execution +
serialization path — if output shape is wrong or fingerprints mismatch, STOP and
report.

## Step 2 — Exp A: LRU vs semantic attribution
`python OSDI_Evaluation/ablation/scripts/expA_lru_vs_semantic.py`
Decomposes the multi-model switch speedup into a caching gain vs a scheduling gain,
on two workloads. A40 dev results (sanity targets):
- Zipf-sequential (no idle): caching gain +27.2 ms, scheduling gain ~0 ms.
- Agent (idle phases): lru_off = 47.1 ms switch / 12% resident / 3.06 s makespan;
  semantic_on = 0.0 ms switch / 100% resident / 2.81 s makespan.
Fills `tab:lru_ablation` in `Texts/Ext_Evaluation_additions.tex`.

## Step 3 — Exp B: session density
`python OSDI_Evaluation/expB_session_density/session_density_harness.py`
(then `plot_density.py`). A40 PRELIM was the NO-pressure regime (TinyLlama fits):
pinned sustained 128 sessions, djinn 32 — and djinn's ceiling there was an
implementation cap (`MAX_SWAPPED_SESSIONS=100` + a small host pool), NOT memory.
THE HEADLINE YOU WANT ON H100 is the PRESSURE regime: a large model whose
per-session KV x tenants exceeds VRAM, where pinned residency OOMs at low N while
djinn keeps admitting by paging dormant Data segments to host. You will likely need
to raise the `MAX_SWAPPED_SESSIONS` cap and host-pool size first. Fills
`ssec:eval_density`. Report the crossover point.

## Step 4 — Exp D: GPU-free footprint (currently functional-only)
`python -m pytest tests/test_gpu_free_client.py -v` validates that importing the
client loads ZERO server modules and runs shape inference with CUDA hidden. The
QUANTITATIVE wheel-size footprint needs a `djinn[client]` packaging split that is
NOT built yet. Either build the split and measure the installed size, or keep the
footprint claim qualitative. Fills `ssec:gpufree_eval`.

## Step 5 — Exp E: agent vs InferCept (NO HARNESS EXISTS — decision needed)
There is currently no InferCept head-to-head harness. Options: (a) build one — a
Think-Act-Observe agent workload measuring GPU utilization / density / per-step
latency vs an InferCept-style serving baseline; or (b) drop the head-to-head and let
Exp A carry the "semantic wins on idle-phase workloads" claim. Ask the user which.

## Core table refresh (optional)
The multi-model CDF (3.1x/7.2x, median 1398 ms), 70B-on-24GB (3.21x TTFT vs HF
Accelerate, ~5.28 s/token decode), and OS-tax (~2-3 ms fixed; 27.8%/8.1%/11.8% for
GPT-2/Phi-2/Llama-2-7B) in `Texts/Sec6_Evaluation.tex` are the accepted paper's
H100/L4 numbers. Re-run to refresh if the reviewers/version demand it.

## After the numbers (separate finish pass — do NOT start unprompted)
1. Insert numbers into `Sec6_Evaluation.tex` + `Ext_Evaluation_additions.tex`.
2. Reconcile three flagged inconsistencies (only the humans/measurements know truth):
   eviction/migration bandwidth (Sec5 ~24 GB/s vs Sec6 6.5 evict / 13.2 restore);
   70B size (140 GB vs 128.5 GB FP16); H100 restore reading slower than L4.
3. Redundancy trims: merge the two near-duplicate comparison tables
   (`tab:gpufree_positioning` vs `tab:disagg_compare`); compress the ELF-lineage
   disclaimer (stated 4x) to 2; trim the GPU-free rationale restated in Related Work.
4. Title decision.
5. ASPLOS reformat: `usenix.sty` -> ACM `acmart` (sigconf); double-blind anonymize
   (author block, artifact/repo pointers, "our prior work"); fit the ASPLOS
   main-text page limit; light Related Work retune for an arch/systems audience.
Both papers currently build clean:
`cd ~/Djinn/Paper && pdflatex main_extended && bibtex main_extended && pdflatex main_extended && pdflatex main_extended`
(21pp; 0 undefined refs).

## Hard rules
- Never fabricate or interpolate a number; report harness failures verbatim.
- Check `nvidia-smi` first; a busy GPU produces OOMs that are NOT regressions.
- The OSDI paper must be formally WITHDRAWN before any ASPLOS submission (ethics:
  withdraw -> then submit; the user handles the withdrawal).
- Do not commit or push unless explicitly asked.
