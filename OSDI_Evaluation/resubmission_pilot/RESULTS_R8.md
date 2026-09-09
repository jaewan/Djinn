# R8: comparison-plausibility decision

2026-09-06–07 UTC. Execution specification: [PROTOCOL_R8.md](PROTOCOL_R8.md).
Planning authority: master plan section 13.7. This is an execution/result
record, not a new research roadmap. No Djinn runtime edits, commits, package
installs or new application family in this packet.

## Decision

**NO_SELECTED_DIFFERENCE_FOR_CURRENT_INSTANCES.** This is a scientific
judgment constrained by the observations below, not a verdict computed by the
reducer. Do not fund further ConvFinQA prompt/precision tuning as an automatic
route to a systems result. The present fixed causal-patching task also does
not justify a C3 optimization campaign. Keep C1 and N-CAP's bounded evidence.

The screen does **not** establish a universal dominance theorem for vLLM,
LMCache or an actor; it does not prove that all document analysis, interactive
analysis or the tensor-process direction lacks value. No matched service
performance comparison, pressure sweep or quality revision ran here. Smaller
chunks can have overhead, and exact session retention can avoid some work;
neither has been turned into an application advantage in this packet.

## 1. Actual state geometry, not an inferred production trace

Re-reduced every one of the saved 42 bf16 turns in the first 12 source-order
ConvFinQA development conversations. The original R7 reference is checked
against its seal, and all IDs, ordered turns, questions and answer labels are
checked against the pinned dataset. No successful-conversation filtering.

The pinned Qwen config declares 28 layers, 4 KV heads, 28 query heads and a
3,584-wide hidden state. For full-attention fp16/bf16 KV this is
`2 * 28 * 4 * (3584/28) * 2 = 57,344 bytes/token`.
Potential cache coverage is prompt + generated tokens except the last sampled
pending token. Across the saved visits:

| Quantity | Value | Boundary |
|---|---:|---|
| Potential KV per visit | min 33.305 / median 61.414 / max 120.312 MiB | Derived from actual token IDs/config, not observed live tensors |
| Sum of the 12 last-visit images | 902,651,904 B = 0.840660 GiB | A hypothetical concurrent retention set, not measured simultaneous demand |
| Inter-turn token-prefix compatibility | 28/30 | Two canonical text reformatting steps rewrite already-cached tokens |

The mismatching transitions are Double_HII/2017/page_104.pdf turn 3
(4 cached tokens rewritten) and Single_IPG/2009/page_85.pdf-3 turn 1
(2 rewritten), with zero-based turn IDs. This is an adapter issue in the
native calibration's decode/chat-reformat route, not evidence that Djinn's
qualified suffix API corrupts those inputs. A future application adapter must
preserve token IDs end to end or explicitly start/recompute changed history;
it cannot simply append the re-tokenized suffix to old KV.

There are still no observed arrivals, held-state idle intervals, competing
demand or service requirements in these records. Increasing population can
create a declared controlled-pressure experiment, but is not an observed
operator distribution and does not itself create a difference from an offloading
incumbent. The approximately 0.84 GiB is not a claim of matched free HBM in
either engine or a theorem that document analysis never creates pressure.

## 2. Followed and exercised the incumbent's actual policy

Installed control environment: vLLM 0.28.0, LMCache 0.5.4, torch 2.13.0+cu129,
separate from Djinn's pinned environment. Full relevant source copies are
preserved with hashes, not just citations to a moving upstream branch.

Source paths (under that environment's site-packages):

- `lmcache/integration/vllm/lmcache_mp_metadata.py:177`: GetStoreMetadata
  starts at num_stored_tokens, includes previously computed GPU/CPU hits, and
  emits only complete newly available chunks. Reused CPU prefixes are not
  automatically stored again. GetRetrieveMetadata at line 271 describes the
  chunk-aligned prefix restore.
- `lmcache/integration/vllm/lmcache_mp_connector.py:960`: normal request
  completion defers freeing while an asynchronous store is outstanding.
- `vllm/v1/core/sched/scheduler.py:2388` and `:2825`: completion/finished-send
  processing ultimately frees request blocks. This is not an assertion that
  blocks are reusable before their transfer completes.
- `vllm/v1/core/block_pool.py:719`: zero-reference cached blocks enter the free
  queue; `get_new_blocks` at line 647 can evict cached contents and reuse them.

CPU execution of the installed metadata classes passed eight declared cases
across chunks 256/16, with initial, external-hit, GPU-hit and duplicate-store
controls. The real block pool, with three hash-labelled cached blocks, has
7 free blocks initially, 4 while transfer references remain, and 7 after
release. A new allocation reuses all 7 and evicts the cached hashes.
Mutations omitting stores, failing to advance the stored prefix, and failing
to release blocks are all detected. These are metadata/free-list controls,
not a CUDA-copy test or completeness proof.

The important comparison is reusable service capacity, not `nvidia-smi`
allocation: a retained vLLM arena can serve new work with freed blocks. Djinn's
physical KV reclamation is real, but does not by itself establish extra
capacity over this shared-service alternative.

By contrast, current Djinn's
[allocate_and_swap](../../djinn/server/host_swap_pool_v2.py:303) copies the
whole session, and [restore_and_copy](../../djinn/server/host_swap_pool_v2.py:460)
removes its host mapping after restoration (line 540). A subsequent park
copies the complete grown state again. This is a source-level policy
difference, not a measured total-traffic or performance ratio. Current fixed
ring reservations also do not automatically turn parked KV bytes into extra
resident weights; do not add two separate capacity results together.

## 3. The exact-KV versus chunk-tail question, on the A40

Ran the first source-order conversation's SAME five supplied token prompts,
including its wrong answers; no quality-based selection. One fresh MP server
and engine each for chunks 256 and 16, then one no-connector vLLM cold control
after the native mismatch. Qwen bf16, block size 16, eager, greedy, cap 128;
8-GiB CPU cache. GPU prefix reset between visits deliberately induces external
reuse while preserving the CPU cache. It is not natural pressure or idle time.

| Observation | Chunk 256 | Chunk 16 |
|---|---|---|
| External hits on the four continuations | 1280 / 1280 / 1536 / 1536 | 1456 / 1504 / 1552 / 1616 |
| Old-prefix tokens not externally restored | 179 / 226 / 29 / 89 | 3 / 2 / 13 / 9 |
| Complete generated IDs equal saved native HF | 4/5 — **FAIL** | 4/5 — **FAIL** |
| Complete IDs equal separate no-connector cold vLLM | 5/5 | 5/5 |

Per-request external-hit counter deltas agree with the server's actual
retrieval logs. Store logs show incremental token transfers, not a full old
prefix on each turn. Those logs count logical tokens, not independently
instrumented physical bus bytes. New user/tool tokens are separate from the
old-prefix tail in the table.

The fifth response is `1.42402545744/25.14` in both restored arms AND cold
vLLM, versus `1.42402545744*100` in saved native HF. Thus this difference also
exists without external restore; no numerical cause is isolated and neither
engine's response is promoted to a task-quality pass. The original native
qualification failures remain failures. The later same-engine control is
reported separately, not used to rename either failed run as native-equivalent.

This weakens treating a 256-token tail as an inherent incumbent limitation:
the installed engine executes smaller chunks with matching cold/restore
outputs on these five prompts. It is NOT a speedup claim for smaller chunks,
a general cache-correctness certificate, or proof Djinn can never benefit
from exact state retention. Chunking overhead and end-to-end service costs
remain unmeasured. The one-prompt R7 result was not full application qualification.

## 4. Long-idle retention is an additional explicit support limit

Current [KVSessionManager](../../djinn/server/multi_tenant/kv_session_manager.py:50)
defaults to 60 seconds since last access. Its cleanup calls close for an idle
session without exempting `is_swapped`; close also releases the host image.
The global getter schedules this cleanup when it obtains an event loop.
The inspected phase handler's IO_WAIT path parks KV but does not itself renew
the KV manager's last-access timestamp. Its explicit-tensor lease renewal is
a different mechanism. The server heartbeat loop does not renew KV access.

CPU virtual-clock control executes the real manager cleanup and host release
bodies on a surrogate CPU image: ages 59 and 60 retain it; age 61 removes
both session and host image; explicit get_or_create access refresh at age 61
retains both. No real 60-second wire run or GPU placement is claimed. A separate
host-pool stale-image policy is 600 seconds, triggered during pool cleanup.

Consequently, a future human-idle workflow cannot assume arbitrary retention
from the short public mechanics packet. It needs a declared retention/access
contract and public qualification. Do not quietly increase a timeout to make
a campaign pass. This limit does not invalidate earlier short bounded runs.

## 5. Research assessment and action

| Candidate advantage | Result of this screen | Consequence |
|---|---|---|
| Idle KV does not pin the GPU | Incumbent also makes completed-request blocks reusable after transfers | Not a selected distinction merely because Djinn parks |
| Exact KV avoids the incumbent's large uncached tail | The four tested tails shrink to 2–13 tokens with a supported smaller chunk | Possible residual tradeoff, but no independently justified material application advantage selected |
| Explicit phases reveal otherwise unavailable idle information | Request completion already releases the incumbent request's claim; CPU cache remains reusable | Need a concrete additional useful decision, not a long-delay fixture |
| General non-KV capture/park/patch | R7's same-task selected-state actor works and costs less at that endpoint | Existing task does not justify more C3 optimization; integration savings remain unestablished |
| Weight streaming plus state parking automatically combine | Static budgets and shared transfer/admission constraints prevent that inference | No summed density/capacity claim |

**Recommended stopping decision:** close this R8 packet and pause dependent
ConvFinQA quality/load tuning. Reopen only with a named useful operation and
remaining capability/resource/integration difference from the competent
alternative, or an explicit owner decision to investigate a specified unresolved
tradeoff as controlled sensitivity (not automatically a C2 or publication pass).
Do not demand a proprietary trace as a universal research prerequisite.
Changing the central paper claim or application remains a scientific scope
decision, not a routine developer default. No further ring tuning, legacy
suffix restoration, multi-model allocator or unified-store rewrite is selected.

This advances the evidence-backed resubmission DECISION, not a strong
submission claim. The original larger-than-memory result and useful public
interface coverage remain valid within their recorded bounds. This packet
does not retroactively repair withdrawn OSDI/UT interpretations.

## Validation and custody

Raw records: `artifacts/resubmission/20260906_r8_opportunity/`. Both failed
GPU native gates, cold control, both geometry captures, expiry control and
the initial/final reductions are retained. Geometry attempt 1 included
explicitly non-comparable modeled aggregate traffic; the final reducer omits
those unnecessary aggregates. The initial reduction's ambiguous
`full_native_output_matches` label inside its same-engine control was corrected
to `reference_output_matches`; no original capture was rewritten.

87 selected pytest tests passed, including 10 new screen/reducer tests;
39 pytest subtests passed. Eight installed metadata cases, three in-memory
source mutations and four virtual-clock expiry cases are separate control
counts, not additional independent hardware trials or a whole-suite certificate.
The saved-capture reducer rejects changed outputs, missing turns, changed cold
inputs, false external counters, missing retrieval logs and changed dtype.

`close_packet.py` now accepts an explicit first-capture patch, schema and
evidence input files while retaining its R7 defaults. The final manifest and
adjacent preservation receipt record the actual source copies, file-set/hash
verification and copy-only backup result. Backup uses the previously approved
directory outside every worktree; it is on the same disk, not independent
storage. GPU group cleanup status and all command logs remain in the capture.
