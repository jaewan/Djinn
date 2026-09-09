# Djinn real state-workload protocol v4

Status: prospectively frozen after v3 negative evidence, before any v4 frozen
comparative outcome. Date: 2026-08-15 UTC.

V3 remains immutable W4 evidence. Its 24-step CG repair stayed finite, but the
CPU-only state-program client initialized `residual_norm` with a CPU reduction,
whereas the independent reference and GPU arms initialized it with a CUDA
reduction. Those scalar bytes differ at width 2048, so both state-program arms
correctly failed every-step chain and final-byte equality. Reduced width-64
tests happened to agree and were insufficient.

V4 retains every v3 workload dimension, seed, arm, randomized block order,
endpoint, decision rule, and correctness/traffic/resource guarantee. The sole
repair is that reference generation serializes the complete canonical initial
state produced on the A40. Every arm, including the CPU-only state-program
client, begins from those same bytes. Workload constants and step inputs already
had byte-identical CPU/GPU generation and remain unchanged.

Before a v4 campaign, the acceptance gate must cover the complete width-2048,
24-step CG sequence through the CPU-client/real-worker wire path, not only the
reduced direct executor. Any mismatch, non-finite value, missing receipt, or
failed transactional/traffic/cleanup oracle yields V4_W4. The strict v3 paired
advantage rule is unchanged. No v2/v3 attempt may be relabeled or removed.
