# Djinn matched network-actor results v1

Date: 2026-08-15 UTC. Decision:
**`A2_correct_no_djinn_differentiated_advantage`**.

## Outcome

Djinn and the matched fixed-function network actor both preserved the complete
transactional and numerical contract, but neither was a universal performance
winner. The actor was faster in all five GRU blocks. Djinn was faster in all
five Kalman blocks and all five conjugate-gradient blocks. Logical tensor bytes
were exactly equal in every pair, while Djinn sent more serialized frame bytes
to carry its general declarative transaction metadata.

The prospective A1 rule required Djinn to strictly reduce both complete-cycle
time and logical client tensor bytes in all 15 pairs. It passed neither the
universal time requirement nor the strict byte requirement; equal logical bytes
are not a strict improvement. The correct decision is A2.

## Authoritative evidence

- Protocol: `experiments/djinn_matched_network_actor_protocol_v1.md`.
- Initial protocol commit: `275cc6c`.
- Resident-parity amendment: `55e3619`.
- Actor implementation: `0d8ef6a`.
- Resident-parity repair: `10082a5`.
- Repaired full-size gate:
  `artifacts/asplos/real_state_actor_gate_r2_20260815_10082a5`.
- Repaired frozen campaign:
  `artifacts/asplos/real_state_actor_frozen_r2_20260815_10082a5`.
- Repaired frozen manifest: 219 covered files, zero missing, extra, or
  mismatched files; artifact read-only.

The original campaign at
`artifacts/asplos/real_state_actor_frozen_20260815_0d8ef6a` is sealed invalid
evidence. It uploaded CG's transition-unused 8,192-byte `target` tensor only in
the actor arm. None of its timings or ratios are included here. Protocol v1.1,
the source repair, complete acceptance, a new gate, and all 30 new trials
preceded this result.

The original gate at
`artifacts/asplos/real_state_actor_gate_20260815_0d8ef6a` is likewise
superseded as authorization evidence. Its six numerical/transactional trials
passed, but it exercised the same unmatched residency and therefore could not
validate baseline parity. It remains immutable diagnostic history; only the
repaired r2 gate authorizes the repaired campaign.

## Denominators and correctness

- 30/30 fresh-worker trials passed; zero exclusions or replacements.
- 4,080/4,080 complete transition-chain links matched.
- 30/30 exact final-output, all-finite, version, constant-state, replay,
  changed-input collision, resource, traffic, and cleanup checks passed.
- All 15 paired comparisons are present.
- Client and server traffic ledgers reconcile exactly in both directions.
- Logical tensor bytes are equal between arms in all 15 pairs.

The independent actor uses a separate worker process, persistent loopback TCP,
the same safe tensor serializer and 1+8-byte framing, fixed workload functions,
full-batch prevalidation, versioned atomic step publication, input-bound replay
receipts, collision rejection, complete chains, and the same four batches and
three 250 ms waits. It does not import Djinn's state store or state-program
executor.

## Performance

| Workload | Djinn median | Actor median | Djinn/actor ratio range | Faster in blocks |
|---|---:|---:|---:|---:|
| GRU | 1539.364 ms | 1318.769 ms | 1.1060–1.1740 | Actor 5/5 |
| Kalman | 1593.425 ms | 1686.692 ms | 0.8943–0.9549 | Djinn 5/5 |
| Conjugate gradient | 1140.849 ms | 1224.116 ms | 0.8756–0.9772 | Djinn 5/5 |

Median paired Djinn/actor time ratios were 1.1640 for GRU, 0.9399 for Kalman,
and 0.9385 for CG. The result is workload-dependent rather than a noisy split
within a workload: every block agrees on direction for each workload.

Logical tensor-byte ratios were exactly 1.0. Serialized application-frame byte
ratios were approximately 1.0171 for GRU, 1.2716 for Kalman, and 1.2063 for CG.
These are application frames, not NIC/TCP/TLS/kernel bytes.

## Scientific interpretation

The v5 claim remains valid against client-publish and client-checkpoint, but it
must not be recast as a general advantage over a specialized network actor.
Once state residency, batching, transaction semantics, tensor movement, and
transport are matched, the result depends on workload execution structure.

GRU demonstrates a real specialization cost: the fixed actor avoids Djinn's
declarative admission and is about 10.6–17.4% faster across blocks. Conversely,
Djinn's admitted executor is about 4.5–10.6% faster for Kalman and 2.3–12.4%
faster for CG despite transmitting more metadata. This may reflect executor or
operation-dispatch differences, but the current experiment was not designed to
identify that cause; causal attribution requires a separate frozen profile.

The system contribution should therefore emphasize a general transactional
resident-state abstraction with competitive, workload-dependent performance,
not universal speed over application-specific actors.

## Acceptance record

At repaired source commit `10082a5`:

- focused actor/runner/state tests: 36 passed;
- full CUDA-hidden suite: 395 passed, 11 skipped, 21 deselected, 2 warnings;
- State Census: 325 passed, 1 skipped, 1 warning;
- targeted A40 state tests: 8 passed, 1 warning;
- repaired full-size gate: 6/6 passed.

## Next gate

The strongest remaining scientific blocker is external validity. A natural,
prospectively selected application must show whether useful independent-input
lookahead exists. Multi-tenant contention and tail latency should follow,
because both Djinn batches and the fixed actor currently serialize a complete
batch per connection and Djinn holds a process-wide GPU guard.

The paper remains unchanged. This result does not establish a natural
application, real-network behavior, multi-tenant fairness, crash durability,
automatic lifecycle discovery, or economic value.
