# OSDI salvage-inventory schema v1

**Date:** 2026-08-21  
**Status:** frozen **before** claim evaluation.  
**Not a paper result. Not an authorization to implement, measure, or submit.**

This file freezes *how* accepted-OSDI claims will be scored. It does not score
them. The filled matrix is
`experiments/asplos_osdi_salvage_inventory_v1.md`.

## Purpose

Ask whether **at least one paper-level causal claim survives**, not whether
Djinn contains interesting mechanisms.

## Unit of a row

One load-bearing assertion from the accepted OSDI manuscript (abstract,
introduction, or evaluation), mapped onto the original thesis axes below.
Do not invent a new thesis in order to fill a KEEP cell.

## Columns (immutable)

| Field | Question |
|---|---|
| Claim | What exactly did the accepted paper assert? |
| Problem | What user/system problem does it solve? |
| Mechanism | Which Djinn component causes the benefit? |
| Current implementation | Is that mechanism genuinely on the measured path? |
| Application | Is there a real workload needing it? |
| Strongest baseline | Ray, NNsight, model server, explicit PyTorch, recompute, offload, etc. |
| Current evidence | Which sealed or labeled artifact supports it? |
| Contradictory evidence | G4, H-LT1, EI-all-buffers, latency, census, Phase-1, ring audit, etc. |
| Status | `KEEP`, `NARROW`, `REMEASURE`, or `WITHDRAW` |
| Repair cost | Documentation, implementation, local measurement, or physical deployment |
| Paper role | Headline, supporting result, motivation only, or omitted |

## Required axes (at least these)

1. Transparent PyTorch programming
2. GPU-free client execution
3. Remote tensor/storage identity
4. Stateful adaptive execution
5. Weight/artifact sharing
6. Parking and reclamation
7. Lifecycle and failure recovery
8. Alias and mutation fidelity
9. Network-request reduction
10. Latency and throughput overhead
11. Application adapter cost
12. Multi-tenant density

OSDI quantitative eval claims (70B/L4, multi-model switching, agent packing,
white-box interactivity) are additional rows, not substitutes for an axis.

## Status vocabulary

- **KEEP** — true at paper scope against the strongest baseline.
- **NARROW** — true only for a declared subset too small to carry the original
  claim, but usable as a supporting sentence if a core exists.
- **REMEASURE** — possibly true, but current evidence is the wrong experiment
  or unsealed; a new frozen protocol would be required.
- **WITHDRAW** — contradicted, unimplemented on the measured path, or an
  incompetent-baseline artifact.

Do not use REMEASURE to reopen a killed branch (effects novelty, two-host
justified by effects, second catalog, Dropout adapters).

## Effects-kill facts this inventory must not reverse

- AdaBN writable-set density: falsified by EI-all-buffers (`ALL_BUFFERS_TIE`).
- Compiler-derived writable sets: **no material opportunity in the frozen
  full-model torchvision transaction frame** (`KILL_EFFECTS_NOVELTY`).
- Automatic compiler effects: not an ASPLOS contribution.
- Tensor Process: retained as architecture.
- AdaBN: mutation/isolation fixture only.
- Shared frozen weights: systems fact, not certificate value.
- `requires_grad`-only partitioning: unsafe control.

Do not write “effects never matter.” Do not report 13/16 unsupported as
“Djinn supports 19% of torchvision.”

## Go / no-go (one core claim must satisfy all)

1. A real application needs it.
2. The implementation exercises the claimed mechanism.
3. The result holds against the strongest competent baseline.
4. The advantage is material (capability, correctness, programmability, or
   performance).
5. The claim survives G4, H-LT1, EI-all-buffers, and the torchvision census.
6. The scope is broad enough to matter and narrow enough to be true.
7. Supporting experiments can finish before the submission deadline.

**Outputs (exactly one):**

- `ASPLOS_CORE_SURVIVES` — name exactly one thesis; freeze it before any new
  implementation or GPU experiment.
- `NO_DEFENSIBLE_ASPLOS_CORE` — no ASPLOS submission from this tree.

Venue R0 (official OSDI retraction artifact in-repo) remains independently
blocking for any manuscript.
