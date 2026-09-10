# Owning response integration: qualification, not timing

2026-09-10. Legacy retirement scope/reader/captures remain unchanged. The merged
client's OwnedModelResponse cannot enter either the old byte decoder in the
shared switching client or the original retirement raw-byte recorder.

`owned_capture.owned_responses` is an explicit process-local adapter for both
boundaries. It retains views of the buffers actually filled by `_BodyReader`,
including original framing and metadata. It does not serialize decoded tensors
to invent wire evidence. The receive path hashes the logical body with its
single length prefix. Post-close persistence rechecks that digest and fails on
changed storage, then writes the original received sequence. The independent
`owned_reduce.owned_wire_loader` verifies capture completeness, hashes, timing
window, file containment and native tensor geometry using the existing separate
wire parser. The schema is `r9ak-owned-wire-capture/2`, never the legacy schema.

This adapter enables hashing during receipt and retains receive owners through
post-close capture. It is a serialized, instrumented qualification observer, not
a production optimization or lean performance path. Comparisons must declare
these costs prospectively; old and new timings cannot be joined as one campaign.
Concurrency is refused. Partial/cancelled responses cannot qualify. Client
mutation before persistence is rejected. File hashes/read-side verification
remain required; digest checking is not a replacement for full output checks.

CPU result: 240 focused tests pass, including 25 new adapter/reader cases,
the 250MiB complete body, buffer mutation, partial EOF, cancellation/concurrent
refusal, adapter restoration and 13 evidence mutations. JUnit capture:
`/tmp/djinn-owning-capture-20260910.xml` (temporary local diagnostic record).
No runtime source file changed.

Remaining before retirement GPU acquisition: integrate an explicitly versioned
experiment scope/entrypoint and source manifest, require this reader in that
scope, and test command/admission bindings. Do not install the adapter under
the unchanged legacy scope or relabel old captures. The adapter is CPU-qualified,
not a completed retirement experiment migration.

In parallel sequence, the merged actual13B harness already supports owning
responses. Select fresh A40 native/public cut10 qualification using the existing
pinned 13B checkpoint/input policy, exclusive guard and fresh references. Only
after independent acceptance proceed to five cuts. Missing historical H100
captures do not block this fresh experiment; they only prevent independent
verification/reuse of the historical H100 reported results. No performance
campaign or original-L4 claim is selected by this work order.
