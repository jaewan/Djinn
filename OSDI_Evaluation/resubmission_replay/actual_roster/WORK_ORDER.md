# R9-AI — actual original-roster qualification on the local A40

Owner authorizes planning and parallel implementation after the status review.
Starting source: `655ecab8fe017347d7990b74edc53826d0bff534`, from the published
`asplos-resubmission` branch. Work in the clean submission checkout, not the old
evidence worktree. Main owns all GPU launches. No H100/na1 launch, manuscript
edit, broad runtime optimization, full-suite run, or publication repetitions.
The H100 session separately owns actual13B portability/qualification.

## Outcome and sequence

1. Resolve and materialize immutable upstream Llama-2-7B, Mistral-7B-v0.1 and
   Phi-2 snapshots; inspect complete configurations/weight inventories and freeze
   actual per-model P23/G50 and P128 inputs. This is current-build revalidation;
   submitted cloud revisions and prompts remain unrecovered.
2. Define a new actual-checkpoint scope and guarded runner. Do not weaken the
   tiny-only validation in `original_roster/`. Reuse existing native HF oracle,
   competent pinned-host LRU and normal public turnover path. Eliminate any
   new runner dependency on the separately managed manuscript repository;
   historical provenance remains referenced, not falsely re-created.
3. Focused CPU qualification and independent reducer mutation controls precede
   GPU launch. A fresh process per reference/baseline/public arm, sequentially.
   Main checks ports, memory, disk and foreign GPU processes before acquisition
   and throughout it; terminates only its owned process group on failure.
4. First a single-request actual-model public control (all three models still
   undergo the inherited setup/register/retire path), then the predeclared12-request
   roster trace and public P128 per model if controls qualify. Preserve every
   failure. A partial family/role qualification is reported as partial, never
   collapsed into a complete roster PASS.
5. Record exact source, assets, commands, complete outputs, resource observations,
   custody and remaining original-evaluation gates. No comparative speedup or
   publication-ready claim from this functional packet.

## Ownership (disjoint files)

| Lane | Owned files under this package | Responsibilities |
|---|---|---|
| Assets | `assets.py`, `test_assets.py`, `ASSET_HANDOFF.md` | Network metadata, explicit credential use without logging secrets, pinned downloads, SHA256 inventories, actual config and tokenizer-derived inputs. No GPU. |
| Acquisition | `service.py`, `test_service.py`, `SERVICE_HANDOFF.md` | Actual reference/baseline/public G50 bridge plus P128 path; reuse native/runtime seams without changing frozen helpers. No GPU launch until main. |
| Independent evaluation | `reduce.py`, `test_reduce.py`, `REVIEW_HANDOFF.md` | Independent complete-output/scope/resource/lifecycle checks and discriminating mutations. No producer/runtime imports in reader. No GPU. |
| Main | `protocol.py`, `guard.py`, `test_protocol.py`, `test_guard.py`, work order, integration/result/plan records | Scope/API coordination, prospective budgets, source/evidence capture, GPU ownership, acquisition and scientific acceptance. |

Agents use the existing Python3.11/cu128 environment with CUDA hidden and
bytecode/pytest caches disabled. They must not commit or change branch/index.
No agent edits another lane's files without an explicit handoff. Main reviews
combined code and records committed source before final handoff.

## Shared contracts to implement

Asset receipt schema `r9ai-assets/1`: keys `llama7b`, `mistral7b`, `phi2`;
each model records `model_id`, immutable40hex `revision`, absolute `snapshot`,
`checkpoint_manifest` mapping relative file to `{size,sha256}`, actual `config`,
tokenizer identity/construction, `input_ids`(23), `forward_input_ids`(128),
and explicitly observed/derived geometry. Downloads use explicit owner credential
file outside the clean checkout. A receipt must distinguish completion from
payload verification, and preserve failed/incomplete metadata without a ready flag.

Main scope schema `r9ai-actual-roster/2`, profile `actual_roster_a40`, preserves
the existing baseline's `models`, `trace`, `generated_tokens`, `dtype`,
`attention`, `batch`, `stop_on_eos`, `do_sample`, `gpu_weight_budget_bytes`,
`ring_capacity_bytes`, `host_budget_bytes`, `device_limit_bytes`,
`device_headroom_bytes`, `ports`, `worker_environment` names. Per-model fields
include `expected_weight_bytes`, `expected_ring_bytes`, `expected_aux_bytes`,
actual `config`, both input vectors and full checkpoint manifest. Do not assume
one vocabulary across models or tiny BOS/EOS/rotary-buffer values. Main exposes
`load_scope(path, verify_payloads=True)` and `validate_scope(spec, files=False)`.
Scope changes must be shared before producers/readers implement against them.

The qualification trace is the existing12-request sequence from
`original_roster.protocol.TRACE`; no seed/outcome search. Frozen resource
selection is25GiB of unique model weights in both arms, with the ring's required
alignment/padding explicitly charged and actual nonpersistent buffers observed
separately. This is a declared current GiB budget, not recovery of the paper's
ambiguous GB label. The new actual profile fixes Text26GiB, sampled aggregate
GPU allocation36GiB with4GiB free headroom, owned-process-group RSS96GiB with
16GiB host-available headroom, and1800s per role. VMU Text/Data/Stack ratios are
0.90/0.067/0.033, with2GiB OS reserve and1GiB safety margin. Limits are sampled,
not hard memory reservations; model buffers and the complete device context
remain charged outside the25GiB weight budget. The small4GiB guard and
320KiB ring do not apply. Each model must fit individually; never silently stream
one arm or exceed a budget to turn a refusal into a PASS.

G50: greedy batch1 FP16/eager, fixed50 new tokens, no EOS stopping; every returned
ID and the full raw final-step FP32 logits must match repeated independent HF
`generate` references. P128: full128-position FP32 logits; same input/cache/mask/
position/output contract across native and public, independently inspected.
Initial numerical policy is exact full equality. A failure stays a failure;
no fitted tolerance, output projection or regenerated favorable fixture.

Reference/baseline result structure should retain the existing `reference.json`
and `result.json` layouts wherever correct. Public G50 should retain the
qualified `switching_pilot` append-only observation ledger. The new reader
handles actual vocabulary/weight/buffer geometry and observed physical ring
intervals; it does not infer them from success flags. P128 results are separately
named and cannot silently count toward G50 completion.

## Prospective monitor revision after two preserved failures

The first full public G50 acquisition and its one bounded unchanged confirmation
both completed the request body but failed the inherited3-second GPU-summary
query during shutdown/finalization. Neither has a final service seal; neither
qualifies. Original `/1` scopes and all captures remain unchanged. Their native,
baseline, short control and separate P128 results retain only their original
scope/source standing; they will not be mixed into `/2` cross-arm qualification.

The `/2` profile declares `monitor_query_timeout_s=30` and
`monitor_nominal_period_s=1.0`. This is a finite prospective functional-monitor
policy, not a numerical tolerance or a measured service budget. Local guard
code records start/end and duration for the GPU-summary query, process query
and whole snapshot, plus actual intervals between completed observations.
The two queries are sequential, not an atomic snapshot; two30-second deadlines
can permit a60-second observation window. Nominal1-second polling does not
establish a1-second maximum gap. Timeout/query failure still invalidates the
acquisition; no interval is silently omitted or counted as zero usage. Resource
limits remain sampled and this packet still cannot establish timing advantage.

No change to the numerical, workload, checkpoint or memory contract is selected.
Focused monitor/reader failure controls and independent review must pass before
fresh scopes and **fresh reference/baseline/public/P128 roles** are acquired
under the same revised source. Query durations will test whether the former
deadline was insufficient; the underlying reason for a slow driver query is not
assumed. No H100/shared-guard or production runtime edit is authorized.

For efficiency, the first `/2` role is the already numerically exercised full
public trace, now a bounded monitor/teardown diagnostic. Exactly one attempt is
selected before observing its result; no further deadline escalation follows a
failure. If it succeeds, preserve it as the new public capture and acquire fresh
native, baseline and P128 roles under the identical source before final paired
acceptance. This ordering avoids repeating every role before testing the known
finalization failure. Distinguish long observation windows during work from
those after the last response/close; a clean final census does not repair a
missing active observation.

The baseline is the existing capable pinned-host LRU, not mandatory reloads.
Native-worker versus public-wire endpoints remain labeled; this packet is
functional qualification, not a latency-ratio claim. Hashing/source copies and
diagnostics are not inference cost. No saved result is accepted solely because
the acquisition reports success. Publication campaigns remain a later gate.
