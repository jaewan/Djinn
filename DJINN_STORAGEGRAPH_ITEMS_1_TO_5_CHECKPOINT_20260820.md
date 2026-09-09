# Djinn StorageGraph items 1--5 checkpoint

Date: 2026-08-20 · **banner 2026-08-21:** the remaining “derive storage/effect
closure” hypothesis failed the predeclared census gate
(`KILL_EFFECTS_NOVELTY`). This checkpoint remains evidence of local
transaction mechanism, not an ASPLOS core.
See `experiments/asplos_osdi_salvage_inventory_v1.md`.

Date: 2026-08-20  
Scope: the bounded StorageGraph/transaction path, not the complete historical
Djinn vision.

## Executive decision

Items 1, 2, 4, and 5 are implemented and evaluated. Item 3 reached its frozen
coverage gate and was refused before timing. The work establishes a sound,
efficient local transaction mechanism and identifies Djinn's remaining
semantic differential, but it does **not** yet establish an ASPLOS-level
application benefit.

The strongest result is no longer "Ray cannot do this." Ray can reproduce
resident storage handles, version fencing, alias-aware staging, retry receipts,
and competitive P2 performance when given explicit writable-handle metadata.
Djinn's remaining systems hypothesis is narrower and more defensible:

> PyTorch can derive the authoritative storage/effect closure of ordinary
> tensor programs and transact only that closure, while a substrate-level actor
> requires the application or adapter to declare it.

That hypothesis was the remaining local differential on 2026-08-20. The
2026-08-21 torchvision census killed it as an investment (`KILL_EFFECTS_NOVELTY`);
EI-all-buffers independently falsified AdaBN density (`ALL_BUFFERS_TIE`). Do
not resume seam-closing, an effect scheduler, or two-host from this
checkpoint. See `experiments/asplos_osdi_salvage_inventory_v1.md`.

## 1. Causal old/new transaction ablation -- complete

Protocol and result:

- `experiments/asplos_storage_native_causal_ablation_protocol_v1_1.md`
- `experiments/asplos_storage_native_causal_ablation_results_v1.md`
- `artifacts/asplos/storage_native_causal_ablation_v1_20260820_040882c`

Verdict: `CAUSAL_TRANSACTION_IMPROVEMENT`.

On A40 P2, digesting only authoritative backing storages and taking one
authority snapshot reduced the median of five run-level medians by 6.23% near
1 MiB and 19.04% near 4 MiB; all ten load-bearing repetitions improved. This is
a real causal mechanism effect, but it explains only part of the earlier
57--78% canonical-versus-storage-native difference. It is not an application
or Ray result.

## 2. Equal-information Ray resident-handle comparison -- complete

Strongest protocol and result:

- `experiments/asplos_equal_information_ray_p2_protocol_v2.md`
- `experiments/asplos_equal_information_ray_p2_results_v2.md`
- `artifacts/asplos/equal_information_ray_p2_v2_20260820_27bfc4a`

Verdict: `PRACTICALLY_INCONCLUSIVE`.

The direct-storage Ray baseline and Djinn were correct in five independent A40
runs at each size, with distinct worker, actor, client, and provisioner
processes and CUDA-hidden clients. Ray/Djinn median boundary ratios were 1.306
at 512x512 and 0.740 at 1024x1024: the ordering reverses with size. Therefore
Djinn has no generic P2 performance-exclusivity claim.

The comparison isolates the real differential. Ray receives an explicit
writable-handle set and implements bespoke actor machinery; Djinn derives the
write closure from its registered ATen graph. A paper must demonstrate that
this automation changes correctness, integration cost, or application-level
performance. Merely implementing the same state machine inside Djinn is not a
novelty result.

## 3. End-to-end real application -- coverage refused

Protocol and result:

- `experiments/asplos_word_lm_storagegraph_application_protocol_v1.md`
- `experiments/asplos_word_lm_storagegraph_application_results_v1.md`
- `artifacts/asplos/word_lm_storagegraph_v1_20260820_9f82a36`

Verdict: `REFUSED_COVERAGE`; no timing result exists.

The functional word-LM forward, autograd, gradient clipping, and update capture
on CPU. The required A40/cuDNN LSTM path passes backend-owned
`torch.storage.UntypedStorage` through `_VF.lstm`, which `make_fx` cannot
represent. This was encountered at the first frozen seed before either
publication arm existed. Disabling cuDNN would substitute a different deployed
application and is correctly forbidden.

This is the load-bearing gap. A general PyTorch-level system cannot require all
consequential execution to flatten into a pure make_fx tensor graph. It needs a
version-pinned seam that can preserve opaque backend artifact identity and a
conservative effect summary around calls such as cuDNN LSTM. Until that exists,
the current StorageGraph path cannot support an ASPLOS real-application claim.

## 4. Automatic heartbeat and explicit close -- complete

The lifecycle is no longer test-driven-only:

- the worker exposes heartbeat and close RPCs;
- heartbeats and closes carry the expected session epoch;
- stale incarnations cannot renew or close a newer session;
- the client has optional automatic heartbeat, explicit `close`, and context
  manager support;
- loss of heartbeat still triggers lease cleanup.

Tests cover long-lived renewal, missing-heartbeat reclamation, and stale
heartbeat/close refusal. These are correctness and operability mechanisms, not
evidence that lifecycle management alone differentiates Djinn from Ray.

## 5. CPU metadata authority ledger -- complete

Version authority, CAS state, and receipts now live in a CPU
`PersistentStateStore`; authoritative tensor Data remains resident on the GPU.
The worker validates and publishes storage versions through this ledger, and
descriptions/receipts expose `authority_device=cpu`. A post-change A40 smoke
remained correct, but it is development evidence and creates no new performance
claim.

This separation is architecturally important: the scarce GPU holds Data and
execution state, not control-plane authority. It also clarifies failure scope:
the current ledger is process-resident and does not claim crash-durable
recovery.

## Wire-contract correction discovered during integration

Preserving tensor `requires_grad` is necessary for training state, but adding
it silently to frozen continuation v3 was a protocol violation caught by the
broad regression suite. The fix is an explicit `djinn.continuation/v4` schema:

- v4 requires a Boolean `requires_grad` for every tensor view;
- v3 remains readable and defaults the absent field to false;
- v4 refuses a missing field and v3 refuses the undeclared extension;
- the frozen API test and contract document were updated in the same commit.

This is evidence that the freeze machinery is useful: compatibility is now an
intentional versioned decision rather than an accidental wire mutation.

## What is established, and what is not

Established:

1. P1--P3 have a bounded registered-ATen StorageGraph path with alias/effect
   tracking, versioned publication, replay identity, fenced lifecycle, and
   CPU-side authority.
2. Transaction-native hashing/snapshotting causes a 6--19% improvement on the
   frozen local GPU endpoint.
3. Ray/PyTorch can reproduce the resident transactional mechanism with explicit
   effects and is performance-competitive.
4. Automatic derivation of the write closure is Djinn's surviving differential
   on the bounded programs.
5. The current make_fx seam does not cover a normal cuDNN LSTM application.

Not established:

- real-application speedup, SLO, density, or engineering-cost benefit;
- a physical two-host network result;
- arbitrary PyTorch or Python transparency;
- crash-durable transactions or external-effect exactly-once;
- a generic advantage over Ray, vLLM/SGLang, or specialized systems;
- an ASPLOS-ready end-to-end result.

## Next gate: opaque backend effects, then the same application

Do not select a replacement application and do not disable cuDNN. The next
milestone is a narrow compiler/runtime integration gate:

1. Represent an opaque backend call with exact callable/operator, torch/cuDNN,
   device, dtype, layout, weight-storage, and configuration identities.
2. Obtain a conservative read/write/alias effect boundary using the strongest
   stable PyTorch seam available (Dynamo/AOTAutograd/dispatcher metadata where
   possible), with `Unknown` and refusal when the effect cannot be justified.
3. Bind the opaque-call identity and effect summary into registered-program,
   request, and receipt identities.
4. Plant wrong-artifact, stale-weight, omitted-write, hidden-alias, backend
   version, and Unknown-effect defects before accepting the seam.
5. Re-run the frozen word-LM gate unchanged. Only if coverage and native
   correctness pass should timing, Ray comparison, physical-network execution,
   and application endpoints be authorized.

The kill condition is equally important: if the only sound interface requires
application-authored effects equivalent to the Ray writable-handle declaration,
or if opaque coverage is too narrow/private/version-fragile, Djinn has not
demonstrated a PyTorch-derived semantic advantage and this paper direction must
be narrowed again.
