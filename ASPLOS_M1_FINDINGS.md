# M1 (ring-buffer integrity) — findings

Objective was two defects on the streaming contribution: a swallowed
parameter-binding error, and headline-size correctness never re-verified.

## M1(a) — swallowed parameter-binding error: FIXED (commit 99c1400)
The streamed-block pre-hook (`weight_hooks.py`) logged "Failed to bind param ..."
and continued, leaving a param on stale slot bytes / a placeholder → silent wrong
output. Now it raises a diagnosable `RuntimeError` (missing param, missing
allocation, or view/bind failure). Gate `tests/test_asplos_m1_bind_fails_loud.py`
is a real gate (3 fail-loud cases FAIL pre-fix, PASS after; control passes). Full
CPU suite 528 passed / 20 gpu deselected — no regression (M0's fully-resident
distilgpt2 never enters the streamed path).

## M1(b) — streamed vs resident correctness: PASS on TinyLlama-1.1B
Oracle `scripts/asplos_m1_ring_correctness.py` runs the same model two ways —
fully resident vs through the ring buffer with budget < model so blocks stream and
re-bind on every forward — and compares greedy decoding.

Artifact: `results/m1_ring_correctness_tinyllama.json`
- Model TinyLlama-1.1B (Llama arch, `model.layers.N`, safetensors), 2.05 GB fp16.
- Budget 1.0 GB → resident_fraction 0.49 (blocks genuinely stream).
- **token_ids_match = True**, **max_abs_logit_err = 0.0** (bit-exact: same fp16
  weights, correctly bound), 8 greedy tokens.
- A100-PCIE-40GB, GPU-a6f9662c...; env `~/beanstalk-reasoning/.venv`
  (torch 2.5.1+cu121, transformers 4.40.2). Run under shared host-performance +
  exclusive gpu0 flocks.

This verifies the hardened streamed-bind path produces correct output on the
architecture the streaming contribution targets.

## M1(b) at HEADLINE SIZE: PASS on Llama-2-13B (A100-40GB)
Artifact: `results/m1_ring_correctness_llama2_13b.json`
- Model NousResearch/Llama-2-13b-hf (Llama arch, 40 layers, safetensors),
  **24.24 GB fp16**.
- Budget **8.0 GB → resident_fraction 0.33**: ~16 GB of weights are evicted and
  re-streamed on EVERY forward pass, so the streamed-bind path is exercised hard
  at scale (not a mostly-resident model).
- **token_ids_match = True**, **max_abs_logit_err = 0.0** (bit-exact) over 8
  greedy tokens.
- Reference 667 ms vs streamed 12,700 ms for 8 tokens: streaming is ~19x slower
  here and is I/O-bound (this is a CORRECTNESS result, not a performance claim;
  a fair perf/capacity comparison is separate future work).
- A100-PCIE-40GB GPU-a6f9662c...; env `~/beanstalk-reasoning/.venv`
  (torch 2.5.1+cu121, transformers 5.14.1). Run under shared host-performance +
  exclusive gpu0 flocks; model cached locally at /tmp/hf_asplos.
- Tokenizer note: transformers 5.14 mis-parses this repo's `tokenizer.model` as
  tiktoken (no prebuilt tokenizer.json; protobuf/sentencepiece extraction also
  failed), so the oracle and harness fall back to fixed synthetic in-vocab
  input_ids — which exercise the identical forward path and are sufficient for a
  streamed-vs-resident comparison.

**M1 is now complete at headline size:** the streamed-weight path is output-exact
against a fully resident reference on a 13B model at 3x oversubscription of its
resident budget. Remaining is performance/capacity characterization, not
correctness.

## Blockers / findings surfaced (evidence-backed)

1. **GPT-2 is not a supported streaming architecture.** Running the oracle on
   gpt2-medium raised (loudly, via the M1(a) fix) at
   `transformer.wpe` bind. Root cause: `ring_buffer._partition_into_blocks` keys
   block grouping on `.layers.` (Llama/OPT naming). GPT-2 uses `transformer.h.N`
   and non-layer params `wpe`/`wte`, so GPT-2 params fall into per-param
   single-param blocks and the non-layer embeddings get mis-streamed and fail to
   bind. Streaming today supports `.layers.`-named architectures only. This is a
   *generality* limitation, now failing loudly instead of silently — exactly the
   M1(a) intent. Fix (future): make partitioning architecture-aware, or keep all
   non-`.layers.` params resident inside the ring-buffer registration itself (the
   capacity_rebase *harness* already does this for `.layers.` models, but the
   core partitioner does not).

2. **Env of record (torch 2.5.1) refuses `torch.load` of `.bin`; requires
   safetensors** (CVE-2025-32434). OPT ships only `.bin` and its tied lm_head/
   embed weights share storage, so a naive `.bin`→safetensors convert also needs
   care. Chose TinyLlama (Llama arch + native safetensors) to avoid this. To run
   OPT here, either convert with `safetensors` handling shared storage, or bump
   torch ≥ 2.6 in a dedicated env.

3. **Headline-size run not yet done (documented next step, not a mechanism gap).**
   The oracle scales by pointing `--model` at a larger `.layers.`-arch safetensors
   model (e.g. Llama-2-7B/13B) with a budget below its size. Blocker is purely
   provisioning: a large safetensors download under the exclusive
   `model-cache-writer.lock` and disk (was 59 GB free on `/`; a 7B fp16 ≈ 13 GB
   fits, 13B ≈ 26 GB fits). Mechanism + oracle are verified; only scale remains.
