# Arm adapter contract

The designs say what each arm *is*. This says what the harness *calls*, and it
exists because one metric -- `state_survival` -- is learned from a different
place in every arm, and four incomparable definitions would make the headline
number meaningless.

## 1. The interface

```python
class Arm(Protocol):
    name: str

    def setup(self, work: Workload) -> None:
        """Bring the arm up for this workload. Raise to fail the cell."""

    def open_session(self, session: int) -> SessionHandle: ...

    def turn(self, handle: SessionHandle, turn: int, prompt_ids: list[int]) -> TurnOutcome:
        """One request. Returns generated ids and whether prior state was reused."""

    def go_idle(self, handle: SessionHandle, expected_seconds: float) -> None:
        """Called before each think period. Most arms do nothing."""

    def idle_gpu_bytes(self) -> int:
        """Device bytes attributable to this arm while all sessions are idle."""

    def teardown(self) -> dict:
        """Release, and return arm-specific counters for the record."""
```

`go_idle` is where the arms differ and must not be silently equalised: **C** calls
`signal_phase("IO_WAIT")`, **C'** does nothing and lets the idle detector fire,
**A/A'/B/B'** do nothing because they have no interface to accept the
declaration. That asymmetry is the thing under test, so it lives in one named
method rather than being scattered through the driver.

## 2. `state_survival`, defined once

**Definition: a turn reused state if the tokens of its prefix that were present
in the previous turn did not have to be recomputed by the engine on this turn.**

Reduced per arm to that definition:

| arm | source | reduction |
|---|---|---|
| A, A' | none needed | `True` by construction -- the KV never left the process. Record it as `True` and say so; it is not evidence of a mechanism, it is what one process per session buys at N=3. |
| B | `usage.prompt_tokens_details.cached_tokens` | `cached_tokens >= len(previous_prefix)`. A partial hit is **not** a reuse: if any of the prior prefix was recomputed, the turn paid prefill for it. |
| B' | the same field, plus the connector's hit counter | same rule. Cross-check the two: if `cached_tokens` says hit and the connector says miss, **record the disagreement and fail the cell** rather than picking the flattering one. |
| C, C' | the restore receipt for the session | reused iff a restore completed and no prefill of the prior prefix was issued. |

**Turn 0 is excluded everywhere** -- it has nothing to resume, and counting it
would flatter every arm equally while hiding the difference this measures.

### Two gaps found while building arm C

**Djinn's `COMPUTE` response conflates two states.** `kv_action` is one of
`restored`, `no_kv_state`, or `already_resident_or_empty` -- and that third
label covers both "KV still on the device" (a genuine reuse) and "no KV at all"
(the session lost its state). Those are opposite answers to the question this
experiment asks. The adapter records it as **unknown**, because calling it a
reuse would let a lost session count as evidence for the mechanism under test.
**Fixed at the source.** `KVSessionManager.session_residency()` answers
`resident` / `swapped` / `absent`, and the handler now reports
`already_resident`, `no_kv_state` or `swapped_not_restored` instead of one label
for two outcomes. The adapter still maps the old ambiguous label to unknown, so
a pre-fix worker is read honestly rather than guessed at.

**Arm C' cannot report reuse at all.** Inferred dormancy has no `COMPUTE`
response to read, so `state_survival` is `None` for every turn. C' can still be
scored on `N_max`, latency and idle GPU bytes -- but the headline metric is
unavailable for it, which means **the value of the declaration cannot be
measured as a reuse difference**, only as a capacity or latency difference. The
same fix applies: if the execute path reported reuse in its metrics rather than
only the phase handler, both arms would be scoreable on the same metric.

**If an arm cannot report it, the cell records `None`, not `False`.** An unknown
must never become evidence for the mechanism under test.

## 3. `idle_gpu_bytes`, defined once

Sampled while **every** session is inside its think period, from
`nvidia-smi --query-compute-apps=pid,used_memory` summed over the arm's
processes -- *not* from the arm's own accounting, which measures different
things in each system (vLLM reports its KV pool, Djinn its segments, a bare
process nothing).

The arm's own numbers are recorded alongside as `notes`, never substituted.

## 4. Fairness rules the adapters must enforce, not assume

- identical `prompt_ids` per turn across arms, from the frozen fixture
- identical generated-token count; reject a response that generated a different
  number rather than truncating it
- the same declared host budget for any arm that offloads
- `setup()` asserts the device is otherwise empty and raises if not; a cell that
  shared the GPU is not a capacity measurement
- every arm's failure at `N_max + 1` is recorded verbatim

## 5. Build order

1. **C (Djinn)** -- the reference implementation, and the only arm whose restore
   receipt already exists in-tree.
2. **B (vLLM stock)** -- establishes the `cached_tokens` reduction against a real
   engine before the connector adds a second source.
3. **A** -- trivial, and it calibrates what "failure at N=3" looks like.
4. **B'** -- the connector, which is the arm most likely to surprise us and the
   one whose configuration decides whether the headline claim survives.
5. **C'**, **A'** -- variants of 1 and 3.

Build 1 and 2 first and run a two-arm pilot at one `T`. If the
`state_survival` reduction does not separate them there, no amount of additional
arms will help and the definition needs revisiting before more code is written.
