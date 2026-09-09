# Workflow specification — multi-turn document analysis with session-private KV

Subordinate packet under `DJINN_RESUBMISSION_MASTER_PLAN.md`. **Pre-G0
preparation.** Nothing here is approved, and this specification confers no
runtime or GPU authority. Inspected at HEAD `f25ea88`; S0 baseline
`29064c1`/`e43c9c0`, corrections `f0c38d4`, owner G0 recommendations `f25ea88`.

Values are marked **[PROPOSED]** (mine, changeable), **[OWNER]** (recorded in
§7.2 on 2026-09-05), or **[UNSET]** (blocked, and not to be defaulted).

---

## 1. The operation sequence

Enumerated and validated by `workload.py --dry-run`; the order below is its
actual output, not prose.

| # | Operation | Session | Note |
|---|---|---|---|
| 1 | `OPEN_SESSION` | A | |
| 2 | `EXECUTE_MODEL` | A | prefill + bounded greedy visit |
| 3 | `SIGNAL_PHASE IO_WAIT` | A | **after** GPU work completes; parking frees the device |
| 4 | `TOOL_START` | A | **client-side**, never reaches the worker; starts only after the ACK |
| 5 | `OPEN_SESSION` | B | |
| 6 | `EXECUTE_MODEL` | B | B executes while A is parked and the tool runs |
| 7 | `TOOL_END` | A | returns real corpus text; completion is a distinct observation |
| 8 | `SIGNAL_PHASE COMPUTE` | A | triggers restore, after the tool has finished |
| 9 | `EXECUTE_MODEL` | A | sends `pending_suffix + tool tokens`, **exactly once** |
| 10-11 | `CLOSE_SESSION` | A, B | releases owned resources |

Ordering corrected 2026-09-06; see §2b. An earlier revision ran the tool before
signalling idle.

The useful unit is step 8 producing a **correct analysis turn** under an
approved response objective. A successful restore, an admitted object, or a
token count is not that result.

## 2. Token and transcript boundary — resolved from source

This is the question that decides whether integration is even well-posed.

**The public API receives only the uncached suffix.** `server.py:48
_bind_session_kv` attaches the session's authoritative cache as
`inputs["past_key_values"]`, and binds it to *every* continuation regardless of
token count — its docstring records that restricting attachment to one-token
decode "silently reset context at every tool turn". So the client sends the new
tokens only; the server supplies history.

### (a) No `attention_mask` or `position_ids` are passed — VERIFIED sound

`hybrid_executor.py` calls `gpu_model(input_ids=..., past_key_values=...,
use_cache=True, return_dict=True)` and nothing else, so correctness depends
entirely on the model deriving `cache_position` from the cache length.
`check_suffix_equivalence.py` reproduces that exact call shape on CPU against an
uninterrupted full-sequence forward (TinyLlama, float32, deterministic):

Token agreement is exact at every position, and the reported cache length
matches the returned KV exactly. **Logit deltas are reported as diagnostics with
no acceptance verdict** — see §2b for the numerical claims that were withdrawn on
2026-09-06, including a "float64 proof" that was in fact float64-computed and
float32-reported. The operative criterion is token identity, since the workflow
decodes greedily.

Crucially, this check alone is **not sufficient**: a fixed-transcript segmented
forward never has a token that was sampled but not yet attended over, which is
exactly the pending-token case the workflow hits. Section B of the diagnostic
covers that separately, through the production loop.

Two by-products worth recording:

* **A suffix-length `attention_mask` raises** (`size of tensor a (72) must match
  tensor b (43)`) rather than silently producing wrong output. A client that
  gets this wrong gets an error, not a bad answer.
* transformers 4.44.2 returns this model's cache as a **legacy tuple**, not a
  `Cache` object, and warns the form is deprecated. The server already handles
  both (`host_swap_pool_v2` stamps `dynamic_cache` and converts via
  `_legacy_to_dynamic_cache`), but a transformers upgrade changes this shape.

Scope limit: this verifies token and position accounting for one GQA model on
CPU. It says nothing about the server, parking, admission, or the GPU.

### (b) The generation loop had no EOS handling — now instrumented, stopping opt-in

The loop iterated `for step in range(max_new_tokens)` with no EOS test and no
break, so every visit emitted exactly `max_new_tokens` and any EOS was buried
mid-sequence. `eos_token_id` appeared **nowhere** in `djinn/server`.

The fix separates two things that are not the same:

* **Visibility is unconditional.** Every generation now reports `stop_reason`,
  `eos_emitted_at`, `requested_new_tokens` and `generated_token_count`, and logs
  when an EOS was emitted but generation continued. §8.1 already required this
  ("requested tokens are not completed work"); the loop was violating the plan's
  own measurement rule.
* **Stopping is opt-in** via `stop_on_eos`, default **off**. Stopping changes how
  many tokens a request produces, and every prior throughput number was measured
  against a loop that always ran to `max_new_tokens`. Flipping the default
  silently would invalidate those comparisons rather than improve them — that is
  an owner decision, to be taken when the pilot's token accounting is set.

`_resolve_eos_ids` takes the request's ids first, then `generation_config`, then
`config`, and returns a **list** — Llama-3 declares both `<|end_of_text|>` and
`<|eot_id|>`, and stopping on one runs past the end of a turn. No known EOS means
the loop must not claim a generation finished.

Verified in `tests/test_generation_eos_accounting.py` against the **production**
decode loop, which was extracted to `run_generation_loop` for exactly this
reason: the earlier tests ran a copied loop and asserted on bytecode constants,
and neither is behavioural evidence. The real-weight parity test now asserts
that EOS actually occurs *before* the cap, without which it never exercised
early stopping at all. Weight-loading is gated behind `DJINN_TEST_LOAD_MODEL=1`,
pinned to a local revision, and offline.

**Consequence for §5.** With `stop_on_eos` off, "a correctly completed analysis
turn" still cannot mean "the model finished" — but it is now *observable*
whether it did, so success can be defined against `stop_reason` rather than a
token count.

### (c) No chat template is applied server-side

The client supplies `input_ids`. For an instruction model the template must be
applied client-side and, critically, applied **once** — the tool result appended
at step 8 must not re-open a turn the prefix already opened.

**Tool-result append discipline.** `workload.py` enforces what the runtime must:
a result is appended exactly once, only to its owning session, and only after
the tool has actually produced output. Tests cover duplication, cross-session
misuse, consumption-before-production and unconsumed results.

## 2b. Corrections and the ownership contract — 2026-09-06

Review found eight issues; all eight are **confirmed** (evidence in the session
report). The two that changed the design:

**The pending token.** Verified on TinyLlama: prompt=7, G=3, returned KV covers
**9**, not 10. The decode loop feeds y_k back as the next input, so after G steps
the KV covers `caller_input + y_1..y_{G-1}` and the final sampled token has been
produced but never attended over.

**Chosen ownership convention: client-owned pending suffix.**

| | |
|---|---|
| visible transcript | `prompt + y_1..y_G` |
| returned KV covers | `prompt + y_1..y_{G-1}` |
| pending, client-owned | `[y_G]` |
| next request sends | `pending_suffix + new tokens (tool result, delimiters)` |

Chosen because it needs **no server lifecycle change**: the server already
accepts an arbitrary suffix and attaches KV. The alternatives were an extra
forward to absorb y_G (wasted compute purely to make the cache length tidy) or
server-side stashing (new state the lifecycle does not model). Token IDs are
carried as ints end to end; history is never decoded to text and retokenised.

Appending only tool tokens loses y_G; appending all generated tokens duplicates
y_1..y_{G-1}. Both are exercised as negative controls in
`check_suffix_equivalence.py` section B, and both diverge as required.

**Four allowlists, not one.** `stop_on_eos`/`eos_token_id` were first added to
the server normalizer, where they could never arrive: the *client* serializer
(`model_execution_serializer.py`) has its own allowlist that dropped them. That
file already documents the same hazard for `activation_directives`, which once
reached the worker empty and ran a silently unpatched forward. Both sides are
now covered, and a test composes them.

Separately, `extras.get(k) or request.get(k)` discarded every falsy value, so
`do_sample=False`, `top_k=0` and `stop_on_eos=False` could not be expressed at
all — only omitted, which means something different. Presence is now decided by
`is None`.

**The response contract.** `_sanitize_result_payload` prefers `logits` over
`generated_ids`, so a generation request returned logits and the generated
tokens never reached the client. Rather than change that for every existing
caller, an opt-in `generation_response` adds a separate structure carrying
generated ids, requested vs actual counts, stop reason, EOS position (indexed
into `generated_ids`, 0-based), stopping mode, resolved EOS ids, and the
cache/pending boundary. It rides inside `metrics`, the only free-form JSON the
response protocol carries. **No KV tensors are sent.**

**EOS observation no longer synchronises per token.** The observation-only path
computes the EOS position once from the finished sequence; only the stopping
path branches per step, because it must decide whether to break. **No speedup is
claimed — this was not measured.**

**Numerical claims withdrawn.** `LlamaForCausalLM.forward` contains
`logits = logits.float()`, so returned logits are float32 whatever the parameter
dtype. The earlier "at float64 the delta is exactly 0.0" was float64-computed and
float32-reported, not an exact float64 proof. The split-point sweep was also
oversold: every split uses the same cache mechanism, so flatness is weak
evidence, not exclusion of a position bug. The diagnostic now reports deltas
without a verdict and decides its exit status on exact token and cache-length
checks only. Recorded conditions: param float32, returned logits float32,
attention `sdpa`, cache returned as a legacy tuple.

**Workload temporal contract corrected.** Tool initiation and completion are now
separate events, and the order is
`visit → IO_WAIT(ack) → TOOL_START → [B executes] → TOOL_END → COMPUTE → resume`.
The earlier revision completed retrieval *before* signalling idle, and its tests
enforced that wrong order. Parking is what frees the device, so a tool running
before the ACK would not exercise the workflow at all. `phase_ack_ms` remains
`null`: the owner chooses whether the application waits for the ACK, but the
duration must be measured, not chosen.

Duplicate visit ids, repeated execution of a declared visit, and repeated
production or consumption of a tool-call identity are now rejected. **These are
fixture authoring rules and say nothing about server retry semantics.**

### 2c. Claim scope — narrowed 2026-09-06 (second review)

**What is established.** The production decode function implements the
pending-suffix convention, and CPU component tests exercise the convention and
its serialization through the real normalizer, the real client allowlist, the
real contract builder and the real response serializer.

**What is NOT established, and must not be written as "enforced end to end":**

* The server does **not** enforce that the next client request prepends the
  pending token exactly once. That is a *client obligation* under this contract.
  A client that forgets it gets a silently wrong transcript, and nothing in the
  worker will say so. This is the accepted cost of choosing the convention that
  needs no server lifecycle change.
* `cached_generated_tokens` is computed by the worker as `G-1`. A check that
  compares that field against `G-1` is **circular**. The non-circular check is
  against the worker's *actual* KV length, which `check_suffix_equivalence.py`
  does (`kv_len - prompt_len`) and which the GPU qualification must also do
  against the expected transcript boundary. One unit test asserts the field
  against a stub's synthetic KV length and is correspondingly weaker.
* Nothing here exercises the real client, the real worker, parking, admission,
  restore, or the GPU.

**Batch size one only.** The contract flattens token tensors to a single list
while `generated_token_count` reports a sequence length; for batch > 1 those
diverge and `eos_position` is ambiguous. Requests for the contract with batch > 1
are refused rather than answered ambiguously. No batching redesign was made.

**The independent-reference problem, fixed.** An earlier revision compared
`run_generation_loop` against itself, so a shared decoder defect would have
cancelled. Section B now builds its reference with a separate native greedy
implementation using plain `model()` calls, and additionally covers inserting
real tool-result tokens between generated visits — the case neither the
fixed-transcript check nor a plain continuation reaches.

**Full-suite comparison.** 24 failures against 27 previously, with failing
identities compared and only the known rotating member of
`test_tensor_process_vertical_slice.py` differing (that file passes 15/15
per-file). Reported, not independently established: §8.7 makes the per-file run
the comparison unit precisely because whole-suite counts move on their own.

## 3. Model selection — blocked, with evidence

**[UNSET]** — and it cannot be defaulted. Parsing local configs only (no weights
loaded), the cache contains exactly one GQA model transformers 4.44.2 can
construct:

| Model | `model_type` | Supported by 4.44.2 | ctx | KV/Q heads |
|---|---|---|---|---|
| `TinyLlama-1.1B-Chat-v1.0` | `llama` | **yes** | 2048 | 4/32 |
| `google/gemma-4-12b-it` | `gemma4_unified` | no | — | — |
| `google/gemma-4-31b-it` | `gemma4` | no | — | — |
| `Qwen/Qwen3.5-4B` | `qwen3_5` | no | — | — |

TinyLlama is real GQA and exercises the mechanics — it is what §2a was verified
on — but **2048 tokens is too small for a document bundle plus multi-turn
analysis**, and 1.1B is weak for analysis quality. It must not be silently
substituted as the headline model.

The three ways out are all owner decisions: authorise a download of a supported
GQA instruction model; authorise a dependency upgrade (forbidden to me, and it
would invalidate the S0 environment baseline); or accept TinyLlama as a
**mechanics-only** fixture and defer the application-quality model.

## 4. What is reused versus application-specific

Per §1.5 of the master plan, and stated so C3 is not overclaimed:

| Responsibility | Reused | Application-specific |
|---|---|---|
| Model execution, KV binding | `server.py`, `hybrid_executor.py` | — |
| Phase signalling | `agent_handler.py`, `coordinator.py` | which phase, and when |
| KV placement | `kv_session_manager.py` + `host_swap_pool_v2.py` | — |
| Admission / serialization | `gpu_reservation.py`, `gpu_serialization.py` | — |
| Retrieval tool | — | entirely (client-side, this packet) |
| Transcript assembly, templating | — | entirely |

**The KV store and the explicit-tensor store are not one placement
implementation.** This workflow exercises only the KV path. Non-KV reuse is the
existing activation capture/patch harness and is explicitly *not* in this packet.

## 5. Oracle and task success — two distinct checks

1. **Functional native equivalence [PROPOSED].** The interrupted transcript must
   match an uninterrupted native run on the same checkpoint, precision and
   attention implementation, compared on full logits or full KV at chosen
   boundaries. Tolerance is calibrated independently and approved; never widened
   to accommodate a result. §2a is this check, done on CPU for one model.
2. **Semantic task success [UNSET].** Whether the analysis turn is *correct*
   needs a rule the owner approves. Equivalence does not imply usefulness: a
   model that reproduces native output exactly and answers badly passes (1) and
   fails (2).

## 6. Prospective comparison — [OWNER], recorded §7.2

Shared resident control; one competent interruption-aware incumbent; an
equal-information specialist; native oracle. vLLM supports prefix reuse and
InferCept targets interrupted inference — **their existence does not establish
their behaviour on this configuration**, and no baseline is assumed to discard
context. Quantization is assessed **separately** as an application alternative,
never mixed into the abstraction-overhead comparison.

## 7. Unresolved, in priority order

| # | Decision | Status |
|---|---|---|
| 1 | Application checkpoint (see §3) | **[UNSET]** — blocking; nothing local is adequate |
| 2 | Client-visible response objective, `delta_min`, `tau_max` | **[UNSET]** — owner's; benchmark mode refuses without it |
| 3 | Semantic task-success rule | **[UNSET]** |
| 4 | Document corpus and query provenance | **[UNSET]** — the shipped fixture is synthetic; checkpoint availability is not workload justification |
| 5 | Whether the pilot runs with `stop_on_eos` on or off (§2b) | **[UNSET]** — mechanism exists and EOS is visible either way; default deliberately off so historical token counts are not silently changed |
| 6 | `phase_ack_ms` — is tool start blocked on the ACK? | **[UNSET]**; fixture carries `null` |
| 7 | Staffing and stop date | **[UNSET]** — owner's |

## 8. Status

CPU only. No GPU was used for any result here, no server started. §2a and §2b
required loading model weights and editing `hybrid_executor.py`/`server.py`,
both of which exceed the original preparation write scope and were done on the
owner's explicit instruction — noted so the scope change is visible rather than
assumed. **This does not advance G0, S1, or any scientific claim.**
