# Public capacity correctness gate — 2026-09-10

This work adds no production change and makes no timing claim. The existing
native guard gains an explicit `--runner public` route with unchanged locks,
host/swap limits and owned-process cleanup. The public adapter extends the old
capacity worker/client strings at checked insertion points, captures the actual
generation tensor, and preserves executed source copies. No second forward
substitutes for the returned generation logits.

Tiny route qualification: TinyLlama revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, P48/G4, 0.5 GiB ring,
two exact slots, eager FP16, GPU-free ghost client. Full checkpoint rehash.
One public acquisition against the preserved native `tiny_final` capture.
The initial reader passed all 27 checks, including exact IDs and final logits,
physical pinned streamed/resident blocks, actual ring capacity, revision and
cleanup. Evidence: `artifacts/djinn70b_readiness_20260910/tiny_public_v1*`.

Next, frozen before actual70B launch: revision
`3aba440b59558f995867ba6e1f58f21d0336b5bb`, P48/G2, 34 GiB ring,
two exact slots, registration policy with separate aliases, eager FP16. Text/
Data/Stack ratios 0.85/0.10/0.05; require VMU-backed ring, no private fallback.
Use the same host guards and a 3600-second total deadline including checkpoint
rehash. No automatic retry or resource-limit widening after failure.

The v2 reader explicitly compares the first G public IDs and native raw-logit
row G-1 from the preserved `primary36_v2` G50 native history. Native EOS must be
disabled. Exact equality is the prospective rule; a mismatch triggers diagnosis,
not tolerance tuning. This prefix check is valid for deterministic autoregressive
generation without cap-dependent processors. It does not establish G50 execution,
all intermediate public logits, numerical robustness across prompts, or timing.
The tiny capture is also rerun through v2 before actual70B launch.

On a completed short gate, acquire P48/G50 only with a separate work-order
extension. On a resource abort, preserve artifacts and identify the phase and
observed memory categories before selecting further work. Do not call that a
model correctness failure, baseline victory, or general device-capacity limit.

## Causal repair extension after the first G2 attempt

The first actual70B attempt ended after 926.34 seconds overall. The configured
2410-second registration wait was cut off by the owning-transport wrapper's
300-second default. No resource guard fired; no generation occurred; cleanup
completed. The client misleadingly reported the configured budget as elapsed
time. The capture is preserved as `actual70b_g2_v1`, not a capacity failure.

The repair propagates the explicit ghost-registration budget through that
wrapper, only for REGISTER_MODEL. Other operations keep their default. CPU
tests reproduce the lost-override failure and check default caps, cancellation,
invalid budgets, and measured-versus-configured error reporting.

Before a second actual70B attempt, run one fresh TinyLlama G4 public
qualification with the repaired runtime. If that passes, a single fresh G2
attempt is authorized by this work order with the same checkpoint, input,
34 GiB ring, slots, exact oracle, 3600-second deadline and resource guards.
This is a changed-source causal check, not another unchanged trial. No further
attempt, resource widening, or G50 extension is included.
