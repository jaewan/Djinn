# Actual Llama-2-70B baselines on A40

Owner request, 2026-09-10: run the L4 capacity experiment family here on A40;
defer Djinn until the H100 branch is merged. This is new A40 evidence, not L4
reproduction. No runtime or H100-owned file changes.

Pinned model: meta-llama/Llama-2-70b-hf,
revision 3aba440b59558f995867ba6e1f58f21d0336b5bb. This is a newly selected pinned
revision, not recovery of an unrecorded historical checkpoint. Fifteen safetensors
contain 137,953,408,928 file bytes (128.479 GiB parameter payload per config).
Download only safetensors/config/tokenizer; never load the full image on CPU.

Local preflight: A40 46,068 MiB nominal, idle; physical host RAM ~125.49 GiB,
available ~121 GiB; disk ~8 TiB free. Preflight is not a permanent reservation.

Selected executable baseline: native HuggingFace Accelerate automatic disjoint
CPU/GPU placement with low-CPU-memory loading, explicit GPU 36 GiB / CPU 102 GiB
placement limits, FP16 eager attention, batch 1, frozen nonperiodic P48, greedy
G50 with EOS disabled. Use safetensors low-memory loading without temporary
state-dict disk offload: predicted CPU94.5/99.3GiB plus a9.3GiB shard fits the
screened envelope, subject to the live guard. This avoids writing/reloading an
extra full CPU weight image during setup. Recheck on tiny before70B. The
steady-state device map must contain only GPU/CPU, not disk. Placement budgets
are not measured peaks. Keep at least 10 GiB host available under a sampled guard,
owned RSS <=112 GiB, and abort on swap growth >256 MiB. Sample every second;
this is a best-effort guard, not a hard memory reservation.

First qualify the loader/runner on a cached small Llama with enforced CPU/GPU
split. Actual70B sequence: load; one G2 warmup; one G50 measured call. Then a
fresh process with GPU32GiB/CPU102GiB repeats the same G50 as a placement
cross-check. Save every step's raw logits and generated IDs. Exact disagreement
is reported, not turned into a post-hoc tolerance. Agreement is cross-placement
consistency within HF, not an independent Djinn correctness oracle.

Record checkpoint file hashes, source hashes, software versions, actual inputs,
effective device map/dtypes, load time, synchronized complete-generation time,
resource samples, errors and final cleanup. No TTFT or decode-only number is
derived by dividing total generation by 50; total includes prefill. No publication
ratio or optimized-frontier claim follows from these single calls.

Before actual70B freeze, clarify the primary endpoint as complete CPU generated
IDs plus final-step last-position FP32 logits. Copying the full per-step raw
logit history for validation is separately timed after that endpoint. HF still
retains raw logits during generation; this is a validation-instrumented pilot,
not the final lean performance configuration. Earlier tiny timings included the
whole history copy and are not performance comparators.

Pre-inference correction: Transformers4.44.2 fills an explicit EOS=None from
the model config. Use EOS=[] instead; a CPU model forced to emit EOS verifies
that None stops after1token whereas [] produces all3requested tokens. The first
70B attempt was intentionally stopped after complete hash verification but
before inputs/model loading; retain its FAILED guard result, not a generation
result. Reverify all bytes against its completed checksum receipt, checking the
file set, sizes and content-addressed safetensor targets. A proposed metadata-only
reuse shortcut failed a same-size modification test and was rejected before70B
inference. Reverse file verification order favors recently cached shards without
omitting any checks; any benefit is setup-only, not generation performance.
No performance or numerical outcome motivated the EOS correction.

GPU-only is statically infeasible for128.48GiB FP16 weights on44.99GiB nominal
HBM; do not intentionally exhaust the host to manufacture an OOM. DeepSpeed is
not installed, and the old script does not configure ZeRO offload: it loads all
weights on CPU, invokes init_inference, then falls back to model.cuda(). Its
absence/failure cannot be labeled a DeepSpeed offloading limitation. Existing
FlexGen0.1.8 adapter invokes flex_opt and is OPT-specific; no Llama result or
silent OPT substitution is authorized here. Record these arms as not run, not
measured OOM. Further backend bring-up is a separate scoped implementation task.

Never invoke the old run_70b_experiment.sh: it fabricates OOM JSON for arbitrary
nonzero exits and also launches Djinn. Preserve it as historical source.
