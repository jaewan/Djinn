# Djinn batch-arrival sensitivity protocol v1

Status: v1 prospectively frozen after the protocol-v5 result and before any
batch-arrival implementation diagnostic or comparative measurement. Amended
prospectively to v1.1 on 2026-08-15 UTC, before any full-size gate or frozen
comparative measurement, to include the pre-existing 64-step Kalman quarter.
The only intervening run was the explicitly non-comparative seven-step GRU
`batch=2`, `interval=2 ms` implementation smoke at
`artifacts/asplos/real_state_sensitivity_gru_impldiag_20260815_7ff163e`;
its timing was not inspected or used to choose the amendment.

## Question and scope

Protocol v5 established that four boundary-aligned resident-continuation
batches can outperform client-publish and client-checkpoint for three frozen
workloads. It did not establish how much lookahead that result requires or
where batching ceases to help when inputs arrive over time.

This study characterizes that boundary. It is not a new application study and
cannot establish natural-workload or closed-loop applicability. The generated
step inputs are mutually independent. Enforcing their release times models a
buffered external stream; only batch size one is legal as a proxy for a stream
whose next input depends on the preceding transition output.

## Frozen fixture and variables

Retain the v5 workload generator, canonical A40 initial states, dimensions,
step counts, workload seed `2026081501`, block seeds `2026081511` through
`2026081515`, deterministic numeric contract, CPU-only evidence client, fresh
worker generation per trial, exact final-output oracle, complete transition
chain, versions, constant-state, replay, collision, traffic, resource, and
cleanup oracles.

The only measured arm is `djinn_state_program_batch`. Cross these variables:

- maximum batch size: `1, 2, 4, 8, 16, 32, 64` steps;
- per-step input release interval: `0, 2, 10` ms.

This produces 21 cells per workload and block, 315 trials total. A batch never
crosses one of the existing quarter boundaries. A short final batch is legal.
Values above a workload's quarter length therefore collapse to the same actual
batch segmentation; those retained duplicate cells expose the boundary cap
rather than silently applying workload-specific size selection.
The three 250 ms boundary waits remain inside `complete_cycle_ns` exactly as in
v5.

At the start of each quarter segment, input zero is released immediately and
input `i` is released at monotonic time `segment_start + i * interval`. The
client may submit a batch only after every input in it has been released. If
execution has already advanced past a release time, the input is immediately
available. Release clocks restart only after the preceding 250 ms boundary
wait; inputs cannot accumulate during that wait.

The existing retry and changed-input collision probes remain charged. They
replay the first actual batch, so their byte and time cost is intentionally a
function of maximum batch size. Per-step result tensors remain disabled. No
background request generation or client/server overlap is introduced.

## Trial order and identity

Within each workload/block pair, deterministically shuffle all 21
`(release_interval_ms, max_batch_steps)` cells using the corresponding frozen
block seed plus a domain-separated workload digest. The exact order emitted by
the implementation must be unit tested and recorded in the campaign artifact.

Each trial identifier binds workload, block seed, release interval, and maximum
batch size. A trial receives a new worker, ports, traffic ledgers, and session.
No failed or timed-out attempt may be replaced under the same identity.

## Acceptance gates

Before a full A40 campaign:

1. unit tests must prove segment construction never exceeds the maximum batch
   size or crosses a quarter boundary;
2. a fake-clock test must prove that submission cannot precede the last input's
   release and that overdue inputs add no sleep;
3. the focused batch contract tests, full CUDA-hidden suite, State Census, and
   targeted A40 state tests must pass;
4. the 21-cell grid must run for every workload in one full-size block (63
   fresh-worker trials) and pass every correctness and traffic oracle before
   the remaining blocks are authorized.

A missing cell, duplicate identity, failed oracle, non-finite tensor,
incomplete chain, traffic mismatch, cleanup leak, process failure, or excluded
attempt classifies the campaign as `S1_incorrect_or_incomplete`. All 315
attempts are retained.

## Analysis and decisions

For every workload, release interval, block, and batch size, report:

- complete-cycle time;
- client-sent and client-received logical tensor bytes;
- serialized application-frame bytes;
- batch count and batch-size vector;
- imposed release-wait time;
- server execution time; and
- all correctness and transaction receipts.

For each workload, interval, block, and size greater than one, compute paired
time and logical-client-tensor-byte ratios against batch size one in the same
workload/interval/block. Report all 270 paired comparisons; do not substitute
pooled transitions for the five independent trials.

Classify a `(workload, interval, batch size)` cell as a robust time improvement
only if its complete-cycle ratio is strictly below one in all five blocks.
Classify it as a robust time-and-byte improvement only if both ratios are
strictly below one in all five blocks. Also report the fastest batch size in
each individual block without elevating that descriptive winner into a
universal claim.

A complete correct campaign is `S2_complete_characterization`. This protocol
does not define a global success label: either a crossover or the absence of
one is useful boundary evidence.

## Claim limits and stop conditions

The result may describe batching sensitivity for these three deterministic
fixtures on one A40 and loopback transport. It may not be called a natural
application, a real network result, a closed-loop result, a throughput or
multi-tenant result, or evidence of automatic lifecycle discovery.

Stop without repairing or relabeling the campaign if the prospective protocol
cannot be implemented without changing transition semantics, traffic scope,
correctness strength, v5 artifacts, or protected user-owned files. The paper
remains unchanged.
