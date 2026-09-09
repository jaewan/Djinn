# ASPLOS scripts — what each one is for

Everything here is CPU-visible-to-git evidence for a specific ASPLOS claim.
For "which artifact directory backs which reported number," see
`artifacts/asplos/RESULTS_INDEX.md` — this file is about the *scripts*, that
one is about the *runs*.

## The current hero harness

**`asplos_fleet_fanout.py`** — the one actively-used, currently-maintained
harness. Runs N CPU-only ReAct-loop clients against a persistent Djinn server
and sweeps N, measuring per-N success rate against an SLO. Three arms:

| `--arms` value | Behavior |
|---|---|
| `djinn` | Each session parks its KV to host on `IO_WAIT` (tool-call pause), restores on `COMPUTE`. |
| `pinned` | KV stays resident on GPU for the whole session — the naive/no-parking baseline. |
| `discard` | Each turn is its own finalized session; KV is freed on every pause and the full accumulated context is re-prefilled from scratch on resume. A labeled simulation of InferCept's Discard baseline policy — see `ASPLOS_HERO_RESULTS.md` §Run G for what this is/isn't. |

Key flags: `--n-list` (comma-separated N values to sweep), `--turns`,
`--reason-tokens`/`--tool-tokens`/`--prompt-tokens` (per-turn token shape),
`--think-min`/`--think-max` (simulated tool-call duration, seconds),
`--arrival-window-s` (stagger client start times over this window instead of
a synchronized burst — the realistic steady-state regime), `--slo-ms`
(per-turn p95 SLO), `--host-pool-gb` (djinn's host KV-swap pool size),
`--server-hold-s` (server self-stop timer — **must exceed the full sweep's
wall time or the server silently kills itself mid-run**, see
`ASPLOS_FLEET_FANOUT_FINDINGS.md` update 2026-08-04 for what that looks like
if you get it wrong), `--server-cuda` (GPU index).

Must run under the repo's GPU-lock protocol (shared box): `flock -s
host-performance.lock` + `flock -x gpuN.lock`, see `RESULTS_INDEX.md` for the
exact invocation.

## M0/M1 correctness gates (completed, results committed)

One-shot oracles for specific paper requirements, each already run to a
verdict with results committed under `artifacts/asplos/<name>_202608XX/`.
Not part of the ongoing measurement loop — re-run only if a requirement's
correctness needs re-verifying (e.g. after a frozen-file change).

- `asplos_m0_gate.py` — runs every M0 requirement's oracle in one sitting and reports the overall gate verdict.
- `asplos_m0_real_worker.py` — M0 north-star: does the REAL production worker (not a stub) round-trip correctly.
- `asplos_m0_checkpoint_identity.py` — two real checkpoints under one public model name must not alias.
- `asplos_m0_client_death_cleanup.py` — lease renewal + cleanup-on-client-death.
- `asplos_m0_two_client_interleave.py` — two independently-owned clients interleaving on one worker.
- `asplos_m0_persistent_parking.py` — explicit persistent-state parking, real worker.
- `asplos_m0_activation_patching.py` — M0 requirement 4, activation patching on a real model.
- `asplos_m1_ring_correctness.py` — M1: ring-buffer streamed output bit-exact vs. a resident reference.

## Diagnostic probes (answered a specific yes/no question, then done)

- `kv_park_probe.py`, `kv_park_probe_phased.py`, `kv_park_probe_positive.py` —
  three iterations answering "does `signal_phase(IO_WAIT)` really park a
  real model's per-session KV off-GPU end to end?" (positive is the final,
  passing version — see `ASPLOS_NEXT_SESSION.md` history for why there are three).
- `asplos_prefill_spike_probe.py` — is the ~13 GB per-prefill VRAM figure
  real or a meta-simulator planning artifact? (Answer: artifact — real spike
  is ~2 GB; this is Run D in `ASPLOS_HERO_RESULTS.md`.)
- `op_support_probe.py` — per-op classification (OK / refused / silently
  wrong / hang) for the client-materialize → worker-subgraph path; root-caused
  a reported "hang" as a stale finding (`docs/archive/HANG_ROOT_CAUSE.md`).

## Other measurement scripts

- `asplos_profile_request_path.py` — first-ever client→worker request-path profile.
- `asplos_last_token_logits.py` — measures the opt-in last-token-logits response contract (14.7× at 512 tokens).
- `asplos_state_baselines.py` — first comparison of state-management mechanisms.
- `asplos_cpu_only_client.sh` — shell wrapper enforcing the CPU-only-wheel client boundary for CI.

## `a100_pipeline/`
Separate capacity-rebase pipeline (OPT-30B/66B vs. FlexGen/HF Accelerate,
folded in from the `pillar2-wire` branch — see `DIRECTION_MEMO.md` §3
"Capacity rebase"). Not part of the fleet-fanout density/robustness
measurement; self-contained, see its own scripts for usage.
