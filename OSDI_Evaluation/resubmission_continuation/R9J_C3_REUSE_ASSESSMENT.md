# R9-J: what the new producer actually reuses

This is an implementation responsibility map, not an LOC win or automatic
classification claim. The head study is a genuine additional analysis operation;
it does not establish a system-level reuse or capacity advantage by itself.

## Shared and specialized responsibilities

| Responsibility | Existing residual continuation and new head continuation | Evidence / limit |
|---|---|---|
| Public request, GPU-free client, tensor response | Same `ModelExecutionSerializer` continuation allowlist and ordinary model execution wire | Both public qualifications; no new head-specific transport or tensor-bearing client handle |
| Model identity and supported execution closure | `ContinuationExecutor`, `SuffixAdapter`, `_get` checks model object, fingerprint, configuration/precision signature and role | Head producer supports named eager GPT-2 only; the older suffix adapter also supports named OPT/Llama. This is not arbitrary-model certification |
| Owner-private metadata | Same `Record`, opaque handle table, owner/role validation and session metadata release | New roles `head_donor` / `head_recipient`; new capture tree is genuinely specialized |
| Immutable tensor backing and versions | Same `PersistentStateStore.persist` and `TensorMember` references; no second head tensor store | Public captured prefixes/donors match independent native tensors; changing versions/owners is rejected by CPU tests |
| Physical park and selected restore | Same `park_session` and `borrow_many_for_execution` | Public qualification observes host-only parked members, reusable device bytes, selected prefix restoration and unmodified originals. Timed immediate-use analysis does not artificially park |
| Working-copy admission | Same `device_allocation_preflight`; batched hidden states charged before cloning | Tested refusal and released borrows. Does not make PyTorch tensors allocations from VMU Data/Stack arenas |
| Execution and issue completion | Same outer server GPU guard and HybridExecutor completion/lifetime handling; same named `execution_region`/suffix executor | No second scheduler/lock/region implementation. New head study is resident; region-streamed OPT is separately requalified using the older operation |
| Owner cleanup | Existing server close path releases shared persistent backing and continuation metadata under its existing fence | Public closes and CPU old/new-producer owner-isolation test. This packet does not establish arbitrary cancellation/expiry behavior for every other subsystem |
| Scientific operation | New `head_continuation.py`: observe block inputs and pre-output-projection head slices, choose needed members, apply independent patches as batch rows, return requested scores | This adapter work is not free or automatic. It includes a specialized capture encoder similar to the old producer's encoder |
| Precision policy | Explicit fixed worker registration precision; default historical behavior preserved | fp16 mechanism correctness did not satisfy the task resolution. fp32 is a separate measured configuration, not a relabeling of old results |

The CPU test `test_old_and_new_producers_share_store_without_cross_owner_cleanup`
creates old and new producer records in the same store, parks them, closes the old
owner, and verifies that the head owner's originals remain usable and unchanged.
This is a code/lifecycle reuse check, not a throughput or pressure experiment.

## Do not conflate KV and continuation backing

The actual KV implementation is `multi_tenant/kv_session_manager.py`, using its
own session/cache structure and `host_swap_pool_v2`. It does not use the new head
record tree or `PersistentStateStore` as its KV backing. The public server shares
GPU serialization, reservation concepts and the owner-close orchestration across
these paths, but closes KV and persistent state through distinct adapters.
The existing 13-obligation KV regression demonstrates continued behavior on the
recorded build; it is not proof that all three state kinds use one store.

`activation_hooks.py` and `handlers/agent_handler.py` are additional consumers of
the persistent store in source. Do not count their entire behavior as newly
exercised by this head study. Nor did this work certify the arbitrary-operator
census, revive automatic SRG/effect inference, or establish autograd/compile/
CUDA-graph compatibility.

## Application value and the strongest counterfactual

The independent FP32 screen passes a nontrivial component-intervention criterion
on all 24 held-out cases; the complete-service study includes all 24 development
cases, deterministic selection, all held-out interventions/controls, and closes.
No failed native case is removed. This is useful analysis, not a complete or new
IOI circuit claim.

The capable NNsight wrapper also retains originals, can keep them on the GPU,
skips prefixes, batches interventions and bundles known per-case work into one
socket request. Those capabilities must not be described as unavailable to it.
Its head adapter is small; comparing its file length to Djinn's adapter would not
measure a common set of platform responsibilities or developer effort.

Both arms chose a single 144-way development batch. It starts at block zero;
the timed study needs only an initial recipient prefix. Actual retained state is
58,424–79,928 bytes per case, with one case live at a time. Thus:

- There is no demonstrated memory pressure or useful session-density gain.
- Deep-prefix retention/selective restore works in qualification but is not the
  winning algorithm for this complete application.
- Batching and capture reuse are competent common algorithms, not a Djinn-only
  advantage. An informed ordinary actor remains a legitimate counterfactual.
- A framework comparison may honestly report the cost of these capabilities;
  code reuse alone is not a systems novelty result.

## Scientific next decision

Keep this study as a qualified application/precision result and a real consumer
of shared lifecycle code. Keep the oversized OPT mechanism evidence separately.
Do not multiply small states or inject delays solely to produce a capacity win.

A larger-model extension requires its own native task/precision screen before
adapter work or performance claims. A deeper/adaptive analysis must justify why
the task actually needs the retained intermediate states, and give the incumbent
the same legal batching, capture reuse and placement. Simply combining working
features or scaling this known-in-advance map does not supply that distinction.

Current disposition: **limited producer reuse established; system-level C2/C3
advantage remains unestablished**. This narrows the paper honestly while leaving
a tested application and implementation that can support a better-motivated next
experiment. It is not a recommendation to restore withdrawn abstract claims.
