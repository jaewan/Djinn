# R9-AI actual-roster asset handoff — 2026-09-09

Scope: immutable checkpoint assets, actual configuration/tokenizer-derived
P23 and P128 vectors, meta-only geometry and payload integrity. No model
weights were loaded, CUDA initialized, environment installed, or GPU launched
by this lane. Source changes are limited to `assets.py`, `test_assets.py`, and
this handoff. Main owns launch readiness and scientific acceptance.

## Immutable identities and actual contracts

| Key | Revision | FP16 unique parameter bytes | Constructor auxiliary bytes | Model vocabulary |
|---|---|---:|---:|---:|
| `llama7b` | `01c7f73d771dfac7d292323805ebc428287df4f9` | 13,476,831,232 | 8,448 | 32,000 |
| `mistral7b` | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 14,483,464,192 | 8,192 | 32,000 |
| `phi2` | `810d367871c1d460086d9f82db8696f2e0a0fcd0` | 5,559,367,680 | 8,390,656 | 51,200 |

These are current upstream revisions, resolved once from `main` before any
model output; the submitted cloud revisions/prompts remain unrecovered. The
byte counts above are actual-config meta-constructor inventory, not measured
GPU allocations. Ring alignment and physical storage remain main-owned.

Important differences from the tiny fixture:

- Mistral's config and verified safetensors payload are BF16. The selected
  common execution contract is explicit FP16 conversion, not on-disk FP16.
- Llama stores 8,192 additional bytes of F32 rotary buffers in its checkpoint.
  They match known nonpersistent constructor-buffer names/shapes and are
  disclosed as extra serialized buffers, not charged as additional parameters.
- Phi has BOS/EOS 50,256, but its actual `CodeGenTokenizerFast` does not add BOS
  for this input. Its P23 starts `[32, 4888, 14492, ...]`. Do not inject token1.
- Phi tokenizer base vocabulary is50,257 (length50,295 with added tokens),
  while its model vocabulary and complete logits endpoint are51,200.
- Phi nonpersistent buffers are mixed precision: F32 `inv_freq`, F16 cached
  cosine/sine tables. Their per-member dtypes/strides are in the receipt.

The fixture tokenizes a fixed neutral paragraph repeated eight times with the
actual local fast tokenizer and `add_special_tokens=True`, then takes the first
23/128 IDs. Construction text, tokenizer files/hashes and exact vectors are
recorded. It is a predeclared mechanics fixture, not a recovered paper input or
application-quality result. No output-driven seed/input search occurred.

## Receipt/API

The completed receipt uses schema `r9ai-assets/1`; require all three root flags
`metadata_complete`, `completed`, and `payloads_verified`, plus corresponding
completion/verification flags per model. None constitutes a GPU launch grant.

Each `models[key]` contains:

- `model_id`, immutable `revision`, absolute immutable `snapshot`;
- raw actual `config`, `tokenizer`, exact `input_ids` and `forward_input_ids`;
- complete `checkpoint_manifest[name] = {size, sha256}` and frozen remote LFS
  identities, selected metadata/shard inventory, and safetensors index;
- `geometry.fp16_unique_parameter_bytes`, `constructor_auxiliary_bytes`,
  `inventory.members`, `inventory.storage_groups`, and derived output/KV shape;
- `weight_header_inventory`, including each parameter/buffer's disk dtype,
  shape, offsets, owning shard and total payload bytes by disk dtype;
- after the separate credential-free sealing command,
  `checkpoint_stat_signatures[name] = {dev, ino, size, mtime_ns, ctime_ns}`.

Stat signatures are cheap drift sentinels following a complete payload hash;
they are not substitutes for source/content identity or full launch validation.

## Acquisition and verification

Metadata receipt (complete metadata only; never payload-ready):

`artifacts/resubmission/r9ai_assets_metadata_20260909T120000Z/assets.json`

That first directory's timestamp was mistakenly supplied as a label, not
sampled from the clock. It is preserved, not renamed or treated as measured
acquisition time. Resolution finished around23:14UTC; exact instrumented UTC
bounds were absent from the first helper version. Subsequent verification
records genuine measured UTC boundaries rather than backfilling historical ones.

Materialization capture:

`artifacts/resubmission/r9ai_assets_materialize_20260909T231425Z/`

The exact download helper was copied into its `executed_source/assets.py`
before extending the source with independent sealing. Downloads are explicitly
pinned, one safetensors shard at a time, to the pre-existing standard HF cache.
Each file is length/SHA256 checked; LFS digests are checked against pinned
upstream metadata. Header/index/name/shape coverage is checked without loading
tensor values. Credentials are used only from the owner's named external key
and never enter receipts, exception strings, output or the checkout.

Materialization and separate full re-verification are now complete. Main should
consume this sealed receipt:

`artifacts/resubmission/r9ai_assets_sealed_20260909T232138Z/assets.json`

Receipt SHA256:
`a37cf7a3d10b2283f8e466c1dc47fbfacb97a6e1b6944b8f5621f83d65a51ad7`.

All29 selected files (33,527,893,321bytes) are verified:9 Llama,9 Mistral,
11 Phi. Phi's disk parameters are F16. All29 stat signatures are present.
Verification ran2026-09-09T23:21:45.239303+00:00 through
23:22:24.551757+00:00; the helper was unchanged throughout. That helper and its
tests are copied in the sealing capture's `executed_source/`. No download or
verification process remains running. `ready_for_gpu_launch` remains false;
main must discharge its independent qualification gate.

The repeatable credential-free sealing command is:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/pinned/python -B -m \
  OSDI_Evaluation.resubmission_replay.actual_roster.assets verify \
  --metadata artifacts/resubmission/r9ai_assets_materialize_20260909T231425Z/assets.json \
  --out artifacts/resubmission/<fresh-r9ai-sealing-directory>
```

This mode needs no credentials/network. It rehashes every member, checks
before/after stat identity and full header coverage, and records real UTC
bounds and exact helper identity. An incomplete/changed capture refuses.

## Focused checks and limits

`test_assets.py`:29 CPU tests passed. Controls include mutable/wrong/missing
identities, incorrect input lengths/vocabulary, index disagreement, malformed
header extents, omitted/changed payload manifests, and a secret-bearing
exception whose message must not reach either stdout or the saved receipt.

These checks do not establish weight-value correctness, HF/public execution,
physical placement, performance, application quality or historical reproduction.
The strict exact-output and main-owned resource/public qualification gates remain.
