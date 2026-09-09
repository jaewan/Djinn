# Paired selective capsule v2.4 registration-safety amendment

Date frozen: 2026-08-21. Status: **PROSPECTIVE; NO RESULT**.

This amendment supersedes v2.3's affected safety clauses before any campaign,
benchmark or confirmatory outcome. Paired-executor code and plants were still
development-only and uncommitted. The fresh-storage-token check described
below had been implemented as a red-team repair before this document; the
registration, signature, code-identity and CUDA-publication requirements were
frozen here before their implementation.

## 1. Disposable registration authority

The raw registration execution uses a fully private disposable destination
slot. Before that slot can be reset or the capsule can become usable, every
alias-group backing byte classified as `R` must equal the corresponding source
slot byte-for-byte. Any difference means decomposed mutation authority was
incomplete and registration refuses; `D` is never widened from this observation.

The mandatory omission plant removes `bn.running_mean` consistently from the
decomposed mutation-target extractor before certificate construction. The raw
graph retains its hidden BatchNorm update. Constructor registration must detect
the changed candidate-`R` bytes and refuse. Merely tampering with an already
sealed certificate is not a substitute for this plant.

## 2. Paired lifted-input correspondence

Before certification, raw and decomposed signatures must have identical lifted
parameter/buffer target sets and kinds. Their user-input leaf count, ordering
and correspondence must agree. Missing, additional, reordered or kind-changed
lifted state and user-input disagreement refuse. Whole-signature hashes remain
necessary but are not a semantic correspondence check.

## 3. Registered policy implementation identity

The certificate binds both registered policy values and the implementation
digests of `FunctionalCrossEntropy.__call__` and `FunctionalSGD.apply`.
Execution recomputes both code digests. Monkeypatching either class method after
certification refuses before raw execution, even when exact policy object types
and value identities remain unchanged.

## 4. CUDA publication barrier

For CUDA execution, the current stream is synchronized after raw forward,
backward, functional candidate application and output/replay snapshot, and
before any version increment, active-root flip or receipt publication. A CUDA
error at synchronization is inside the transaction failure region and triggers
RNG restoration plus inactive-slot reconstruction. Host-side enqueue completion
is not publication completion.

## 5. Exact destination physical identity

Before publication, every staged name's `(device, storage token)` must equal
the token recorded for that exact inactive destination slot before execution.
Normalized topology and D/R disjointness are insufficient: `set_` can rebind D
to a fresh storage with identical shape, stride and extent. A planted fresh
same-layout rebind must refuse before publication and rebuild private staging;
state and versions remain unchanged.

All v2.3 stop rules, trust premises, native oracle tolerances and claim limits
remain in force. No campaign is authorized until v2.4, implementation and all
plants are independently reviewed and committed. Multi-session shared `R` is a
separate later architecture milestone and is not claimed by this mechanism.
