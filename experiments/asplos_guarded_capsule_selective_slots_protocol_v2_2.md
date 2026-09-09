# Compiler-authorized selective slots protocol v2.2 safety amendment

Date drafted: 2026-08-21. Status: **PROSPECTIVE; NO RESULT**.

This amendment supersedes v2.1's safety clauses before any confirmatory run.
V2.1 correctly replaced observed-write authorization with decomposed-export
authority, but implementation red-team found two capabilities that also cross
the pre-write boundary. The development implementation and plants existed when
this amendment was drafted; no application result, benchmark, or confirmatory
summary existed.

## 1. Loss and output capabilities

Arbitrary Python loss callbacks are not admitted. The frozen candidate accepts
only a registered, identity-bound, pure mean cross-entropy loss. Before the
loss runs, every tensor model output must be physically disjoint from every
authoritative state storage. Outputs are then cloned through differentiable
`clone` operations before entering the loss. An output alias to `R` or `D`
refuses before loss execution and publication.

The mandatory plant returns a frozen-state view as a second model output. A
malicious callback that applies `add_` to that view demonstrated the original
hole. The registered-loss interface must reject the callback, and the output
alias check must refuse while preserving state, versions and certificate.

## 2. Live compiler authority

Every execution recomputes and checks the bound input-and-target guard, graph
code/IR digest, exact input/output signature, output pytree specification,
runtime, loss, optimizer, logical topology and physical slot storage identity.
Only exact built-in `torch.Tensor` inputs and targets are admitted; tensor
subclasses cannot interpose custom dispatch at certification or execution.
All graph nodes other than placeholders, output, exact ATen `call_function`
targets and the required `operator.getitem` are refused. Replacing the live
graph, signature, output spec, guard or state storage after certification must
refuse before graph execution.

Before the capsule becomes usable, registration performs one native shadow
step on the bound example and target and one unbound functional step from the
same seed and RNG state. Mean loss and every post-step state tensor must agree
at the prospectively fixed tolerance `rtol=1e-7, atol=1e-8`, and topology must
agree exactly. Failure refuses registration. RNG is restored, the shadow is
deleted, and it never participates in a live request. The immutable certificate
also binds the initial state-content digest.

Construction transiently holds the owned native shadow plus two private slot
clones (three logical copies, allocator effects reported separately). After
registration it holds two full slots until the first successful transaction;
after compaction, steady authoritative state is exactly `R + 2D`. A paper must
not describe the construction or first-transaction peak as `R + 2D`.

## 3. Alias and optimizer boundary

Alias groups still close from any direct writable name across the entire
storage. The capsule must reconstruct its owned state with the source alias
partition intact. However, two independently declared direct updates to one
storage (for example two trainable Parameter views) are not admitted until an
alias-aware gradient/update composition rule exists. This is a prospective
scope restriction, not a claim that tied writable parameters are supported.

## 4. Request and receipt identity

Request IDs are nonempty exact strings. Replay identity is held only in
internal immutable-by-convention records and is not derived from a receipt
mapping returned to a caller. Mutating a returned receipt cannot change replay
or conflict decisions. The request-content digest, original pre-state versions
and certificate bind a retry; post-commit current versions do not make a
genuine retry conflict.

The constructor also requires the exact attestations
`certified_no_external_effects=True` and
`certified_worker_owned_inputs=True`. The first is a trusted deployment premise:
strict export and the one-time native registration shadow may execute Python,
and this mechanism does not detect file, network, global or other external
effects. Live requests execute only the validated functional graph, but no
external-effect exactly-once claim is made. The second requires request tensors
to be newly worker-owned and immutable for the request lifetime. Hashing and
running arbitrary caller-owned tensors concurrently mutated from another
thread is outside scope; RPC integration must establish ownership before this
API is invoked. Missing, false or non-boolean attestations refuse.

All v2.1 plants and stop rules remain in force except where this amendment
narrows them. No confirmatory campaign is authorized until this amendment,
implementation and plants are independently reviewed and committed.
