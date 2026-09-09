# R9-AC: original-model replay inputs and remaining glue

2026-09-09 UTC. Metadata/CPU readiness only; no weights loaded, no CUDA context,
downloads, installs, commits, or remote writes. This packet does not qualify an
original-model result. Its capture preserves the source actually inspected,
metadata inventories, CPU tests, meta-construction observations, and a seal.

## Outcome and scope

The submitted evaluation families remain reasonable replay targets. Their actual
13B/70B model gates are **not ready to launch**: the inspected caches lack those
inputs, and the legacy scripts do not implement the common output/timing contract.
Current continuation and capacity components can be reused through bounded new
adapters; this does not require reopening transparency engineering or inventing a
new C2/C3 application. A successful small-model test is not an original-model pass.

The inventory searches only these user-owned default HF cache roots:

| Host | Inspected root | Observation |
|---|---|---|
| a402, local | `/home/anna_yoon/.cache/huggingface/hub` | OPT-30B/66B, GPT2-family and Qwen2.5-7B inputs present; original roster and Llama13B/70B absent |
| ut, santacruz | `/home/jhong/.cache/huggingface/hub` | NousResearch Llama-2-7B mirror and GPT2-family inputs present; original Meta13B/70B, Mistral7B-v0.1 and Phi2 absent |
| na1, a401 | `/home/anna_yoon/.cache/huggingface/hub` | This cache directory is absent; not a claim about other users or all disks |

No submitted checkpoint commit has been recovered by this inspection. The old
switching trace names `meta-llama/Llama-2-7b-hf`,
`mistralai/Mistral-7B-v0.1`, and `microsoft/phi-2` without revision fields.
`NousResearch/Llama-2-7b-hf` is a different repository identity, not proof of the
submitted Meta checkpoint. No remote GPU utilization or device capacity was queried.

## Materialized inputs

| Input | Observed snapshot | What was checked |
|---|---|---|
| UT NousResearch/Llama-2-7b-hf | `8efe6c9b93655b934e27bd9981e3ec13e55aee9d` | Config/tokenizer files, two safetensors shards, exact index-to-header tensor mapping, bounded headers and file extents |
| Local facebook/opt-30b | `ceea0a90ac0f6fae7c2c34bcb40477438c152546` | Config/tokenizer, indexed `.bin` shard materialization and sizes, not pickle decoding |
| Local facebook/opt-66b | `7259969061237fe940036d22bea0fd349e4485e9` | Same metadata/stat scope; availability does not make this the paper's 70B checkpoint |
| Local/UT gpt2 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | Config/tokenizer and safetensors header/extent |
| Local/UT gpt2-medium | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | Same |
| Local/UT distilgpt2 | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | Same |
| Local Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` | Config/tokenizer and indexed safetensors header/extent |

UT's mirror has a complete safetensors route while its alternative `.bin` index
points at absent shards. The helper reports both facts and accepts only the
complete route as materialized. Blob filenames are not treated as recomputed
content hashes. Only metadata/tokenizer files and bounded headers are hashed;
full weight payload identity and numerical correctness remain unqualified.

The local pinned stack is Torch2.8.0+cu128 / Transformers4.44.2. UT's default
Python reports Torch2.5.1+cu121 / Transformers4.40.2. na1's default Python has no
installed distributions for the inspected ML packages; this does not rule out an
uninspected virtual environment. Copying a model to a host does not qualify its
execution environment.

## Shape, cut and resource contract

The submitted Sec6 whitebox cell says Llama-2-13B, 2048 input tokens, layer labels
1/10/20/30/39. Define these labels as **completed decoder-layer counts**. Their
capture indices are 0/9/19/29/38 and first resumed indices 1/10/20/30/39. Every arm
must complete the same final logits; transfer-only and recompute-to-cut timings
remain separate components, not competitors to restore-plus-tail execution.

The source itself explains why `--max-length 2048` is not an input-length oracle:
all three legacy scripts use `"The future of AI is" + " context token" *
(max_length // 4)` and `padding=True`, not padding to `max_length`. The new capture
optionally evaluates this expression using only UT's actual mirror tokenizer and
records every ID; this can diagnose that fixture but cannot recover the original
13B run. The replay must freeze and assert its actual 2048 IDs and attention/position
inputs independently. Do not quietly call a shorter sequence a 2048-token run.

Declared standard Llama geometry gives the following **calculations**, checked
against local meta-only model construction. These are not recovered absent-model
configs or measured peaks. Both synthetic13B/70B shapes construct on the pinned
stack with all parameters and buffers remaining meta.

| Quantity, batch1 | Llama13B assumption | Llama70B assumption |
|---|---|---|
| Layers / hidden / intermediate / Q heads / KV heads | 40 / 5120 / 13824 / 40 / 40 | 80 / 8192 / 28672 / 64 / 8 |
| Untied fp16 parameter bytes | 26,031,728,640 (24.244 GiB) | 137,953,296,384 (128.479 GiB) |
| One `[1,2048,hidden]` fp16 activation | 20,971,520 (20 MiB) | 33,554,432 (32 MiB) |
| Full `[1,2048,32000]` fp32 logits | 262,144,000 (250 MiB) | 262,144,000 (250 MiB) |
| KV at2048, **if** cache enabled | 1.5625 GiB | 0.625 GiB |
| One fp32 eager attention-score tensor | 640 MiB | 1024 MiB |

The paper's 10.5MB activation does not describe an fp16 `[1,2048,5120]` tensor.
Current whitebox execution uses `use_cache=False`; its retained state also includes
downstream forward context, so activation bytes alone are not a complete storage
budget. Preserve actual state inventories, masks/positions, dtype, and transient
copy accounting. Attention workspaces, context clones, output conversion, ring
slots and allocator slack require further memory beyond this table.

Local physical CPU RAM is 134,741,946,368B (about125.49GiB), less than one declared
70B fp16 image. That does **not** prove all loading strategies impossible: mmap,
disk streaming or disjoint CPU/GPU placement can differ. It does preclude assuming
that the current full-CPU-load-plus-staging route fits in physical RAM. Freeze a
host/setup policy before a70B attempt. One/two/three full-image equivalents are
128.48/256.96/385.44GiB; these are accounting scenarios, not measured retention.
UT's inspected physical RAM is about375.42GiB, but availability is not a resource
reservation or permission to run. No cloud instance recommendation is implied.

For L4, do not substitute nominal24GB for measured usable HBM or use all HBM as a
weight budget. A chosen ring must include its actual resident allocation and
staging slots, plus KV/activations/context and VMU backing outside the ring.
Freeze these from the real device before launch. With weights streamed each
forward, traffic and link rate provide a conditional lower bound, not a predicted
speedup over Accelerate or a guaranteed fit.

## Which runner actually executes which cell?

| Cell | Reusable executable path | Remaining minimal glue and gate |
|---|---|---|
|13B common-output whitebox | `resubmission_continuation/reference.py` supports Llama full-forward hooks; `baseline.py::RetainedWorker` and production `continuation_executor.py` support Llama block/tail execution; `public.py` drives public capture/park/restore/patch/resume | Acquire chosen actual13B inputs, freeze2048 IDs and count-to-index mapping, pass/observe fp16+eager registration explicitly, replace GPT2-frozen cases with a named13B scope, preserve actual complete logits and executed regions, qualify unchanged and modified state before timing |
|13B/70B independent offloaded continuation reference | `resubmission_continuation/offloaded_reference.py` supplies useful offload pattern, **not a ready Llama runner** | It imports OPT internals, names `model.decoder.*`, hardcodes `architecture='opt'`, and exposes neither its GPU32GiB nor CPU112GiB defaults through CLI. Add bounded architecture-aware block/tail tracing and declared resource arguments; validate actual offload placement |
| Tiny whitebox mechanics | `original_axes/common_endpoint.py` already uses production continuation plus independent complete reference and retained-state competitor | Actual `acquire_case` restricts cut counts to1/2/3, three layers, vocab128, and1MiB host state. Do not pass a13B model without replacing these explicit fixture constants and storage budget. Its generic `block_and_tail_modules` helper is reusable |
|70B capacity / correctness | `capacity_rebase/djinn_public_arm.py` supports model/revision and GPU-free ghost client; `output_oracle.py` offers model/revision, prompt/generation count and two independent Accelerate placements | Get actual70B inputs and sufficient host/setup resources; freeze explicit precision/attention implementation and common TTFT, decode, complete response endpoints; add sealed guarded wrapper and placement/traffic accounting. Existing oracle captures first-forward last-position full logits and generated IDs, not every generation-step logit. Its defaults are OPT30B, P48/G8; no70B pass follows from these defaults |
| Original switching roster | New known-model turnover/public comparison is already qualified on its selected GPT2-family profile | Obtain actual Llama7B/Mistral7B/Phi2 checkpoints/revisions, model-footprint and metadata-only registration adapters, freeze trace/budgets and all50 actual tokens; compare capable persistent pinned-LRU, not forced reload. UT mirror is an explicit alternate candidate, not an original-revision replacement |

The old capacity `djinn_ring_buffer_measurement.py` directly loads and executes a
local model and defaults to13B. Its self-description is not evidence that it
replays the current public service or the actual70B result. Similarly, legacy
`benchmark_djinn_resume.py` invokes the old breakpoint coordinator rather than the
current qualified continuation contract. Reuse prompts/axes where valid, not
unqualified execution paths or mismatched timing endpoints.

The public capacity arm's registration deadline is based on an approximate
`12*L*h*h + V*h` parameter count. Treat it as a waiting heuristic, not actual
checkpoint footprint. Record effective worker dtype and shape-derived/observed
bytes; preserve cold registration separately from warm service.

## Shortest responsible next work

1. Complete current execution attribution and forward-overhead gates while missing
   original inputs are resolved. This is useful parallel work, not a new paper hunt.
2. Freeze one bounded13B common-output adapter using existing Llama continuation
   mechanisms. Verify actual IDs, counts/indices, and immutable/mutated outputs.
3. Choose and materialize actual original-model inputs through an explicitly
   authorized recovery/download step, without inventing submitted revisions.
4. Use adequate host/setup memory for70B and qualify its actual output and physical
   streaming before allocating a full L4 performance campaign.

No new performance, novelty, original-checkpoint correctness, or full GPU-fit
claim is established by this packet. It makes the remaining replay work concrete.
