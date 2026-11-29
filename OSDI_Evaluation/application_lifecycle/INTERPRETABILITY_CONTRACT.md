# Interpretability application lifetime contract

## Decision

The smallest existing workload that can support a genuine result-guided state
lifetime is one frozen GPT-2 head-patching case with one discovery result and one
later dependent intervention. It is suitable for a bounded lifecycle measurement,
not a session-density flagship. The measured retained state in the completed
study is only **58,424--79,928 bytes per case**, with one case live at a time
([`R9J_C3_REUSE_ASSESSMENT.md:57-67`](../resubmission_continuation/R9J_C3_REUSE_ASSESSMENT.md#L57)).
That evidence demonstrates neither memory pressure nor useful density gain. Do
not multiply these small records, add idle delays, or infer a capacity result.
The prior assessment explicitly rejects those moves and requires a new native
task/precision screen before a larger-model extension
([`R9J_C3_REUSE_ASSESSMENT.md:69-79`](../resubmission_continuation/R9J_C3_REUSE_ASSESSMENT.md#L69)).

## Available native task and assets

The frozen task is the existing controlled IOI-shaped head intervention. Its
protocol pins local GPT-2 revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, 12 layers, 12 heads, FP32 eager
execution and `use_cache=false`
([`head_patching_protocol.json:1-11`](../resubmission_continuation/head_patching_protocol.json#L1)).
It defines disjoint development and confirmation names/templates, preserves both
name orders, and specifies the intervention and signed logit-margin effect
([`head_patching_protocol.json:12-23`](../resubmission_continuation/head_patching_protocol.json#L12)).
The local model and tokenizer are present at:

```text
/home/anna_yoon/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
```

The completed native screen is legitimate application evidence: it includes all
24 development and 24 held-out confirmation cases, deterministic selection, all
held-out interventions and controls, and no removed failed native case
([`R9J_C3_REUSE_ASSESSMENT.md:43-49`](../resubmission_continuation/R9J_C3_REUSE_ASSESSMENT.md#L43)).
It is not a complete IOI circuit result.

Reusable implementation assets are:

- `head_patching_screen.py`: cohort preparation, native capture/patch, scoring,
  and deterministic selection.
- `head_patching_reference.py`: independent cold full-forward capture and replay.
- `head_service.py`: Djinn and capable NNsight service client/worker paths.
- `head_nnsight_backend.py`: owner-scoped retained state and independent resume.
- `head_service_audit.py`: immutable-original, placement, restore, close, and
  execution checks. In particular, it checks physically parked entries,
  immutable retained tensors, released borrows, exact close, and zero NNsight
  records/bytes ([`head_service_audit.py:172-228`](../resubmission_continuation/head_service_audit.py#L172)).

The factoring result does not add a density claim. It establishes shared owner
lookup/reference ownership/close in the capable comparator, while its storage
union is explicitly neither RSS nor exact physical residency
([`C3_FACTORED_ASSESSMENT_20260914.md:3-17`](../resubmission_continuation/C3_FACTORED_ASSESSMENT_20260914.md#L3)).
Physical pressure and asynchronous lifetime stress remain separate evidence
scopes ([`C3_FACTORED_ASSESSMENT_20260914.md:50-55`](../resubmission_continuation/C3_FACTORED_ASSESSMENT_20260914.md#L50)).

## Minimal measurement episode

Freeze one development case ID before execution and perform exactly this episode:

1. Capture the clean donor and corrupt recipient once under one owner. Retain the
   donor head slices and recipient checkpoints. Record `t_capture_complete`,
   owner record count, tensor bytes by host/device placement, process RSS and CUDA
   allocator values.
2. Execute the fixed 144-way single-head exploration as one batch and return only
   the two answer logits for every layer/head candidate. Record
   `t_exploration_result` and the same state/resource observations.
3. On the GPU-free client, compute signed effects and select exactly three heads
   by descending effect with lexicographic ties. Persist the input-result digest,
   selected heads and `t_decision_submitted`.
4. Submit a **new** composite top-three patch request against the same retained
   donor and recipient. Return the two answer logits and record
   `t_selected_result` plus state/resource observations.
5. Close the owner. Record `t_close_complete` and prove zero live records, host
   state bytes, device state bytes and borrows.

The primary state lifetime is `t_close_complete - t_capture_complete`. Also report
capture-to-exploration-result, result-to-dependent-submission, dependent-request
service, and close spans. The result-to-submission interval contains only actual
client selection and transport. Do not sleep or introduce simulated analyst time.

The composite output cannot be derived from the 144 individual output scores, so
step 4 is a real result-dependent computation. The capable comparator receives
the same batched exploration, retained originals, placement choice and dependent
request. Unknown later input prevents advance selection in both systems and does
not by itself favor Djinn
([`R9N_VALUE_REVIEW_20260908.md:60-64`](../resubmission_continuation/R9N_VALUE_REVIEW_20260908.md#L60)).

## Fixed grid versus result-guided work

The existing development schedule constructs the full 12-by-12 candidate set
before seeing any result; `head_service.groups` packages it serially, by layer,
or as a single all-head batch
([`head_service.py:28-35`](../resubmission_continuation/head_service.py#L28)).
The current NNsight `case` command then captures, executes every supplied group,
and closes inside one known sequence
([`head_service.py:123-135`](../resubmission_continuation/head_service.py#L123)).
That driver is a **fixed intervention-grid driver**, even though its selection was
scientifically determined elsewhere. The earlier review likewise says that a
fixed synthetic interleaving is not an observed external-decision workload
([`R9N_VALUE_REVIEW_20260908.md:15-22`](../resubmission_continuation/R9N_VALUE_REVIEW_20260908.md#L15)).

The proposed driver must expose two separate client-visible requests after
capture: `explore` returns the complete candidate score vector while preserving
the owner, and `apply_selected` accepts only a selection whose provenance binds
to that returned vector. Only `apply_selected` is result-guided. The exploration
remains a fixed grid and must be reported as such. This proposed driver does not
exist in the current files; the present report is a contract, not evidence that
the episode ran.

## Reproduction commands for existing evidence

These commands are local templates. Every output must be a new directory. The
GPU command is documented only; it was not run during this review.

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' ../.venv-a40-py311/bin/python \
  OSDI_Evaluation/resubmission_continuation/head_patching_screen.py prepare \
  --protocol OSDI_Evaluation/resubmission_continuation/head_patching_protocol.json \
  --out NEW_SCOPE

PYTHONDONTWRITEBYTECODE=1 ../.venv-a40-py311/bin/python \
  OSDI_Evaluation/resubmission_pilot/run_guarded.py --exclusive-host --timeout 1200 \
  --log NEW_GUARD_LOG -- \
  /home/anna_yoon/.venv-a40-py311/bin/python \
  OSDI_Evaluation/resubmission_continuation/head_patching_screen.py run \
  --scope NEW_SCOPE --out NEW_CAPTURE

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' ../.venv-a40-py311/bin/python \
  OSDI_Evaluation/resubmission_continuation/head_patching_audit.py \
  --capture NEW_CAPTURE --guard NEW_GUARD_LOG.status.json --out NEW_AUDIT
```

These reproduce the existing native screen and audit. They do not reproduce the
proposed result-guided lifetime episode. That episode requires a new bounded
driver and frozen protocol, without changes to the runtime implementations.

## Go/no-go conditions

Proceed with a bounded lifecycle measurement only after freezing the case ID,
selection/tie rule, returned score fields, FP32 numerical resolution, state
placement, resource ceilings, clock boundaries, failure handling, and independent
composite replay. Both systems must receive the same exploration batching,
capture reuse and placement opportunity. Preserve immutable originals and require
zero state after close.

Do not promote this episode to a density or capacity flagship. The retained
58--80 KiB states do not create meaningful pressure, and scaling their count would
manufacture demand rather than establish application value. A larger model or
larger state is admissible only after a fresh native task and precision screen
shows that the application actually needs those retained intermediates. Also stop
if the implementation bundles selection with exploration, confirmation data
enters selection, artificial delay supplies the lifetime, physical residency is
inferred from logical tensor bytes, or unmatched precision/version/resource
limits make the providers incomparable.
