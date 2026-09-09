# Prospective A40 Job 2 sustained-envelope protocol v7

Status: frozen before sustained trials on 2026-08-11 UTC.

This protocol supersedes the calibration-only v6 sequence after the retained
v6/v7 frontier observations.  It does not reuse an A100 threshold or any old
high-concurrency result.

## Fixed platform and workload

- GPU: one NVIDIA A40, selected by the exclusive GPU lock.
- Model: `openai-community/gpt2-xl` at revision
  `15ea56dee5df4983c59b2538573817e1667135e2`, offline fp16 resident worker.
- Per client: 768-token prompt, three turns, four tool-result tokens per turn,
  two one-token reasoning decodes per turn, and one final output.
- Think time: Python `random.Random(client_seed)`, uniform 2--4 seconds.
- Arrival window: five seconds, deterministically derived from the same seed.
- Absolute SLO: 120,000 ms p95 per-turn latency.
- Host KV pool: 64 GiB; maximum swapped sessions: 4096.
- Resident-reference workspace reservation: 678,509,056 bytes.

Every trial uses a fresh supervised worker generation and a fresh 34-client
cohort.  CPU-only clients must report zero CUDA devices.  Every client and all
eleven output checkpoints per client are checked against a resident fp16
reference generated at the exact campaign commit.

## Prospectively declared envelope and trials

The calibration frontier was N=37 clean and N=38 a typed physical-HBM
reservation boundary.  The supported envelope is deliberately narrowed to
**N=34**, the last clean Fibonacci ladder point, rather than advertising the
single-trial edge.

Run exactly 20 independent sustained trials.  Trial `t` (zero based) uses the
non-overlapping seed block

`2026082000 + 34*t` through `2026082000 + 34*t + 33`.

The primary outcome is the per-trial success indicator.  Success requires all
of the following in the sealed summary:

1. classification `clean`, all 34 clients complete, and the SLO holds;
2. all 374 expected output signatures are present and exact;
3. correct one-session-per-client topology and complete idempotent close;
4. no untyped error, crash signature, worker exit, or generation fence;
5. quiescence before shutdown and final session/parked-host counts of zero;
6. complete RNG, model, environment, lock, and checksum provenance.

Any failed condition is retained and counts as a failed trial.  The acceptance
criterion is 20/20 successful trials; a failure stops this campaign and forces
a narrower prospectively versioned envelope.  Report the exact binomial 95%
confidence interval for the success probability, plus latency and resource
distributions across trial units (not pooled client requests).

After 20/20 success, rerun N=38 once at the exact campaign commit to confirm
typed overload, worker survival, and complete cleanup.  Comparative baselines
remain out of scope until this envelope is frozen.
