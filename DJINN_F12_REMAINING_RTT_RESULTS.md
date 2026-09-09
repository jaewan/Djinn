# F12 — the four remaining workloads under RTT: results

Date: 2026-08-17. Protocol: `experiments/djinn_f12_remaining_rtt_v1.md`, frozen
before any probe was written. Phase A of `DJINN_IMPROVEMENT_PLAN.md`.
Artifact: `artifacts/asplos/f12_remaining_rtt_20260817`.

> **SCOPE CORRECTION, added after self-audit.** This memo overstates two things
> and they are corrected here rather than edited away.
>
> 1. **F12 tested state *representation*, not *execution*.** For DQN and BoTorch a
>    continuation was built and validated; **no registered transition was ever
>    run for either workload.** F10 and F11 ran ten boundaries end-to-end through
>    `execute_registered_transition` with a six-axis comparison; F12 ran none. The
>    rows below are therefore **not equivalent in evidential weight**, and the
>    table originally presented them as if they were.
> 2. **"RNG carriage is the only thing between the RTT contract and 4 of 4
>    testable workloads" is not established.** The supported claim is: *RNG is the
>    only **known** blocker on the evidence of state expressibility.* An
>    executability blocker could exist behind it — for instance, whether a
>    transition can reconstruct a live CartPole env from the metadata floats
>    carried in T1 is plausible but untested.
> 3. **`sd15_ddim` and `pyg_tgn` were classified too broadly.** The precondition
>    (no passing native arm) blocks T3 and the six-axis oracle, but **not T1** —
>    expressibility needs no reference. Their state carryability is simply
>    untested, not untestable.
>
> Phase A of the plan specified "build RTT adapters and run each against the same
> six-axis oracle as F10/F11". That was substituted for a three-part probe without
> the deviation being flagged. Closing it means building the DQN RTT adapter and
> running it, which is tracked as Phase A-2.

## The complete admission picture

| workload | StateProgram | RTT | mechanism |
|---|---|---|---|
| `emformer_online_asr` | refused | **ADMITTED** (F10) | — |
| `rnn_word_lm` | refused | **ADMITTED** (F11) | — |
| `dqn_cartpole` | refused | **refused** | `rng_not_carried` |
| `botorch_closed_loop` | refused | **refused** | `rng_not_carried` |
| `sd15_ddim` | refused | *untestable* | native oracle fails |
| `pyg_tgn` | refused | *untestable* | cannot run deterministically |

**StateProgram: 0/6. RTT: 2 admitted, 2 refused, 2 untestable by precondition.**

Those are two different contracts and the counts must never be merged.

## The headline: the gap reduces to exactly one design decision

For **both** refused workloads, everything except RNG is expressible, and the RNG
exclusion is empirically load-bearing.

| | DQN | BoTorch |
|---|---|---|
| **T1** state expressible | **yes** — 0.34 MiB, 548 tensors, 424 storages, **124 aliased pairs preserved** | **yes** — 560 B, 2 tensors |
| **T2** refusal fires | yes, **both** sites (validate + admit) | yes |
| **T3** control reproduces | yes | yes |
| **T3** diverges without RNG | **yes, at boundary 0** | **yes, at boundary 0**, max deviation 0.4817 |
| verdict | `refused: rng_not_carried` | `refused: rng_not_carried` |

So the RTT contract's expressiveness gap for these workloads is **not diffuse
weakness. It is one deliberate exclusion** — DDR §7 D4, "RNG is not carried by
this contract, and a transition that needs it must fail closed rather than run
silently without it."

T3 turns that from a design preference into a measured claim. **Refusing is
correct**: a restore without RNG produces a *different trajectory*, immediately,
in both workloads. The contract refusing is the difference between a wrong answer
and no answer.

## What T1 establishes, which is more than expected

DQN was the hardest expressibility case in the set and it passed cleanly. The
continuation carries policy and target parameters, **AdamW moment tensors**, the
replay buffer with `None` for terminal `next_state` (carried as a metadata null
rather than an invented tensor), the current state, `steps_done`, and the
CartPole simulator's internal floats — and it **preserved 124 aliased pairs**,
the `memory[i].next_state is memory[i+1].state` sharing that two earlier adapters
destroyed with a stray `.clone()`.

BoTorch turned out to be the *easiest* in the set, which is worth recording
because its StateProgram refusal reason reads as though it were hard: "SciPy-backed
acquisition optimization, GP refitting, and QMC sampler state are Python control
flow". **The GP and the sampler are rebuilt from scratch every iteration**, so
neither is inter-boundary state. The only thing crossing a boundary is
`(train_x, train_y)` — 560 bytes. RTT executes arbitrary Python, so the SciPy
optimisation and the refitting were never blockers at all.

The lesson: **a StateProgram refusal reason is not a reliable guide to RTT
difficulty.** Two of them named "Python control flow" as the obstacle, which is
precisely the thing RTT does.

## A distinction the probe surfaced

There are **three** generators in DQN and they are not equivalent:

- Python's `random` and torch's are **process-global**;
- the gym environment's `np_random` is **object-local**.

The env's generator was carried successfully as ordinary metadata in T1. Only the
global ones are refused. That suggests a middle path the DDR did not consider:
**carry object-local generator state, continue refusing process-global state.**
Not proposed here — it needs its own DDR — but recorded, because it changes the
shape of the RNG question from binary to a boundary question.

## The actionable design finding

**RNG carriage is the highest-value contract extension identified so far.** The
supported form of the claim, after the scope correction above: RNG is the only
**known** blocker for these two workloads, on the evidence of *state
expressibility*. Whether the RTT path can *execute* them once RNG is carried is
untested — that requires the adapters Phase A specified and did not build.

That is not a recommendation to build it. Carrying RNG raises questions this
experiment does not touch — which generators, whether restore reproducibility
across processes and devices is achievable at all, and what happens when a
transition consumes a generator it did not declare. It would need its own DDR,
its own falsifiers, and an argument that declared-and-carried is safer than
declared-and-refused. What has changed is that the cost of *not* doing it is now
measured: two of four testable workloads, for one reason.

## Two precondition cases, recorded as such

`sd15_ddim` fails its own native oracle; `pyg_tgn` cannot be run
deterministically at all. **Neither is a contract refusal.** With no passing
native arm there is no reference for an RTT arm to be compared against, and any
"match" would be comparing two unreliable things. Reporting them as refusals
would credit the contract with a result the evidence does not support.

## Bugs found in my own probes, both by the system refusing me

1. **The registry refused a nested function** — `'noop' is defined inside another
   scope; a registered transition must be a module-level function`. Correct: a
   closure's qualname is not a stable identity. The identity contract working.
2. **My T3 control did not reproduce on the first run**, because
   `opt.state_dict()` hands out AdamW's moment tensors **by reference**, so the
   native arm's `opt.step()` mutated my "snapshot" in place. Fixed with a
   deepcopy. This is the same class of defect — snapshot-by-reference — that the
   DQN and word-LM adapters hit before, and the control-reproduces check is what
   caught it. **A test arm that cannot reproduce its own control is worthless**,
   and this is the third time that check has earned its place.

## Correctness gates

CPU 1078 passed (same 5 pre-existing failures); v3 gate summary digest
byte-identical at `9fdf5e36…`; Section 9 probe 4/4.

## What this does not establish

Admission is not value — the screen places all four of these far outside the
parking value case, and BoTorch's entire state is 560 bytes. This is an
expressiveness measurement only, and no performance claim is made or authorised.
