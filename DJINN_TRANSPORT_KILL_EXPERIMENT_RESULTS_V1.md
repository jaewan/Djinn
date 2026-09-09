# Transport kill experiment — results

Date: 2026-08-16. Protocol:
`experiments/djinn_transport_kill_experiment_v1.md`, frozen at `059d3c1`
**before any optimization was written**.
Artifact: `artifacts/asplos/transport_kill_experiment_20260816_0916014`.

## Verdict: AMBIGUOUS

| | Before | After | Threshold |
|---|---|---|---|
| per-boundary transport overhead | 56.77 ms | **41.06 ms** | — |
| as a fraction of the 123.6 ms idle interval | 45.9% | **33.2%** | PROCEED ≤ 25%, STOP > 50% |
| compute + transport vs the 160 ms real-time budget | 57% | **48%** | ≤ 80% |

The frozen rule places 33.2% in the **AMBIGUOUS** band: *"do not proceed to Ray
on this candidate; narrow, and re-examine whether any workload has a larger
idle-to-state ratio."* That is the outcome, and it is recorded as such.

All five correctness gates hold: both suites pass (952 CPU / 24 GPU), F10 matches
on all six axes, the Section 9 probe reports 4/4, the alias falsifiers are
unchanged, and the republished v3 gate summary digest is **byte-identical** at
`9fdf5e36…`, so no workload verdict moved.

## Correction to the protocol's before-state

The protocol quoted ~84 ms of overhead, 68% of idle. That figure came from the
earliest F10 run (`74c0c7a`), which was noisier and whose *native* arm was also
slower. The correct before-state, taken from the sealed `_1b52591` artifact under
the same conditions as the after-run, is **56.77 ms / 45.9%**. The comparison
above uses the sealed value. This does not change the band the result lands in.

## The hypothesis was wrong, and that is the main finding (O)

The protocol targeted **six full-copy sites**. Direct attribution on this machine,
for a 5 MiB payload:

| Operation | ms | Throughput |
|---|---|---|
| **SHA-256** | **3.80** | **1.3 GB/s** |
| bytes copy | 0.23 | 21.8 GB/s |
| device → host | 0.80 | 6.2 GB/s |
| host → device | 0.51 | 9.8 GB/s |
| device → device | 0.02 | 232 GB/s |

**Copies account for roughly 2 ms of the bulk cost. Hashing accounts for ~70%.**
The payload is hashed **four times per boundary** in the execution path: a
per-storage checksum and a whole-bundle digest, at both build and join.

A scaling probe confirms the shape. Holding total bytes at 5 MiB and collapsing
144 storages to 1 reduced the round trip only 1.57× (51.9 → 32.9 ms), so
per-storage Python overhead is real but secondary; the residue is bulk work over
the bytes, and that work is dominated by SHA-256.

The synthetic profiler showed the permitted copy optimizations as **noise**
(54.57 → 52.77 ms, every stage within spread). The end-to-end gain came almost
entirely from the sixth permitted item — removing the duplicated validation,
which deletes two of the four hash passes from the execution path. The synthetic
profiler could not see it, because it measures the stages as independent calls.

## What is left, and why it was not done here

The remaining 41 ms is now attributable, and the largest remaining item is
reducible in principle:

1. **Two of the four hash passes are structurally redundant.** The whole-bundle
   digest is `sha256(header + payload)`, but the header already contains every
   per-storage checksum, so hashing the header alone would bind the payload
   transitively. That would halve the passes.
2. **SHA-256 is not the only sound choice.** `blake2b(digest_size=32)` is
   already used in this repository for weight digests and is roughly twice as
   fast.

**Neither was done, deliberately.** Both change the digest construction, which
is not in the protocol's permitted list (§4 permits copy-path changes only) and
would require a `CONTINUATION_SCHEMA` version bump under the frozen API rules.
Widening the allowed set after seeing that the frozen set aimed at the wrong
bottleneck would be an outcome-informed change — the exact move refused for the
SD1.5 scheduler. A follow-up experiment must freeze the wider set prospectively.

Arithmetic, offered as a **prediction and not a result**: removing two passes
saves ~7.6 ms and halving the cost of the rest saves ~3.8 ms, giving ~30 ms,
which would sit just at the 30.9 ms PROCEED boundary. That is close enough that
the follow-up is worth running and far too close to assume.

## Interpretation (I)

I1. The candidate is not obviously killed and not obviously viable. Transport
fell from 46% to 33% of the idle window under a restricted change set, and the
dominant remaining cost is understood rather than mysterious.

I2. **The bottleneck was never bandwidth.** Djinn's continuation transport is
integrity-bound, not memory-bound. That reframes the engineering: the interesting
question is how much hashing a transactional continuation contract actually
needs, not how many memcpys it performs.

I3. Even a PROCEED would not establish value. Emformer must still show natural
idle in a real deployment rather than a synthetic chunk loop, HBM pressure that
reclaiming ~5 MiB relieves, and additional SLO-qualified work admitted by that
reclamation.

## Standing authorization

- Ray baseline work: **still gated** — the rule says do not proceed on this
  candidate from the AMBIGUOUS band.
- Follow-up transport experiment with a prospectively frozen wider allowed set
  (digest construction + schema bump): **authorized to be designed**, not yet run.
- Paper claims: unchanged and frozen. No performance claim is made here.
