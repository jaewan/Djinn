# Actual70B Djinn readiness — 2026-09-10

**Updated execution frontier:** the public adapter and TinyLlama route now
qualify (28 checks). A real70B attempt exposed a nested 300-second registration
cap, repaired in `a31a758` with 129 focused CPU tests. The next attempt reached
the unchanged 112 GiB RSS guard while mapped checkpoint state was being read;
worker anonymous memory stayed below 0.5 GB. Neither attempt generated output.
See `RESULTS_DJINN_READINESS_20260910.md` for exact evidence and limits.
The next step is a prospective host-budget/accounting decision and qualified
teardown, followed by another explicitly scoped readiness attempt—not a speed
comparison. The geometry screen below remains a necessary, insufficient check.

This is a CPU geometry screen, not a GPU qualification or capacity result.
The next replay priority remains actual70B correctness and resource readiness.
The completed merged white-box and retirement diagnostics do not qualify this
model or establish a stable baseline speedup.

## Screen result

The meta FP16 Llama model uses the production block partitioner and resident
selection policy. Checkpoint revision is
`3aba440b59558f995867ba6e1f58f21d0336b5bb`; config SHA256 is
`e237c8e5be45db430c592ddd4f854d60ea38693d08eabf50943bcf03e98c2967`.
Weights were not loaded or rehashed by this screen. Total logical weight payload
is 137,953,296,384 bytes, partitioned into 83 blocks.

| Candidate ring | Slots | Resident blocks | Pinned streamed payload (bytes) |
|---|---|---:|---:|
| 15.5 GiB | 3 legacy | 8 | 127,161,139,200 |
| 34 GiB | 2 exact | 21 | 104,914,124,800 |
| 36 GiB | 2 exact | 22 | 103,202,816,000 |

The first candidate's backing alone exceeds the existing 112 GiB owned-RSS
guard. The larger candidates pass only this necessary payload screen. Their
loader and registration peaks remain unknown. These ring capacities are explicit
inputs, not observed VMU reservations: ModelCacheV23 clamps a requested ring to
the Text budget. A launch must verify the actual reservation and backing.

Registration creates a concatenated block and then pins it; resident binding is
installed after registration. Original CPU tensors can remain referenced during
this stage. Their backing may be reclaimable file mappings, so adding tensor
sizes is not proof of a two-copy physical-memory requirement. Observe RSS,
anonymous/file-backed memory, available RAM and swap separately.

Local geometry evidence:
`artifacts/djinn70b_readiness_20260910/layout_v1/readiness.json`.
Nine focused CPU tests pass, including invalid geometry, materialized-weight and
fully-resident refusal. CUDA was not initialized. No production code changed.

## Next bounded execution sequence

1. Add a scoped public qualification adapter that preserves the final generation
   logits as well as generated integer IDs. The older capacity public arm discards
   the generation result tensor; its separate full-forward helper is not the same
   numerical endpoint as cached final-step decode. Keep archived readers intact.
2. CPU-test the adapter/reducer with missing, altered and malformed outputs, then
   qualify the same route on a tiny actual public fractional-streaming model.
   Bind source, full input IDs, G, precision, attention implementation, checkpoint
   identity and cleanup. Preserve final logits before summarizing them.
3. Select and freeze one feasible VMU/Text/exact-slot configuration. Retain the
   existing resource limits and exclusive locks; do not enlarge the guard to
   make the model pass. Extend the guarded runner explicitly: the current guard
   invokes the native `run.py`, not an arbitrary public command.
4. Revalidate checkpoint payload identity, then run one guarded actual70B
   registration and short correctness request. Record phase-specific memory and
   actual resident/streamed bytes. Any resource refusal is a scoped feasibility
   result, not a backend OOM or performance comparison.
5. Only after that gate, run the P48/G50 public endpoint against the preserved
   native IDs and final logits under a prospectively specified numerical rule.
   The native capture retains per-step logits; disclose unequal instrumentation
   before any latency comparison. Do not retry to obtain a favorable result.

Existing native 36 GiB placement completed; the 32 GiB attempt was resource-
aborted. Neither substitutes for public Djinn qualification. A40 evidence does
not reproduce L4 hardware or the draft's different prompt length.
