# Test-suite order dependence: mechanism identified and fixed

**Status:** root cause found and repaired 2026-09-05. A residual pre-existing
failure set remains and is unrelated to this cause.

## Symptom as first seen

Tests failed in a full `pytest tests/` run and passed alone or per-file. Adding
`tests/test_kv_restore_oom_fails_closed.py` moved five previously-passing tests
into the failing set:

- `test_tensor_process_vertical_slice.py::test_plant_11_crash_cuts`
- `test_registered_transition_fencing.py` (3 tests)
- `test_nsdi_session_epoch.py::test_newer_epoch_is_accepted_and_scoped_per_session`

It was exposure, not causation: the pre-existing
`tests/test_ws1d_kv_swap_cross_stream.py` produced the identical failure and
only escaped notice because pytest orders files alphabetically and `test_ws1d_*`
sorts *after* those victims, while `test_kv_restore_*` sorts before them.

## Root cause

Session identity is tracked in two places with different lifetimes:

1. `SessionManager.sessions`, a per-instance dict that dies with the instance.
2. The VMU's per-session Data arenas, keyed by session id in **process-global**
   state that outlives any manager.

`SessionManager.close()` stopped the lease monitor thread and nothing else, so
every id a manager created stayed allocated in the global VMU. A later manager
in the same process could not recreate that id: `allocate_session_data` raises
`Session <id> already exists` (`unified_vmu.py:628`), which the fence path
returns to the caller as `INVALID_EPOCH` — a code that describes neither the
cause nor the fix.

The order dependence comes from a second hazard. `SessionManager.__init__` does:

```python
self.vmu = vmu or self._try_get_vmu()      # session_manager.py:120
```

so `vmu=None` does not mean "no VMU" — it means "adopt whichever global VMU
exists right now". `_try_get_vmu` peeks `unified_vmu._global_vmus`. A manager
constructed before anything calls `get_vmu()` holds no VMU and leaks nothing;
the same constructor call after any test touches a VMU produces a
VMU-bearing manager that does. **The same line of test code means two different
things depending on execution order.**

Constructing a `HostSwapPool` calls `get_vmu()` to register its host pool, which
is why swap-related tests were the trigger. Bisection confirmed `get_vmu(0)`
alone reproduces it; CUDA context, CUDA streams, `allocate_and_swap`, and
`KVSessionManager` construction all do not.

## Reproducer, independent of pytest

```python
get_vmu(0)                                   # any earlier test that touches a VMU
m1 = SessionManager(vmu=None, ...); fence('tenant-a', epoch=2)   # success
m1.close()
m2 = SessionManager(vmu=None, ...); fence('tenant-a', epoch=2)
#   before fix -> INVALID_EPOCH "Session tenant-a already exists", m2.sessions == []
#   after  fix -> success,                                       m2.sessions == ['tenant-a']
```

## Fix

`SessionManager.close()` now frees the VMU arenas for the sessions it holds
before joining the monitor thread. Covered by
`tests/test_session_manager_vmu_arena_leak.py`, which also pins the `vmu=None`
adoption hazard so that changing it later is a deliberate act. Mutation-checked:
disabling the release reproduces `RuntimeError: Session leak_probe_session
already exists`.

All four ordering reproducers now pass, including the pre-existing `ws1d` one.

## Production exposure: narrow, not zero

The server uses a `get_session_manager()` singleton, one per process, so the
common path constructs one manager and never hits this. Two second-instance
paths exist: `storage_graph_m0.py:613` constructs its own `SessionManager` when
none is passed, and `scripts/asplos_transactional_counterexamples.py` builds two
in sequence. Any process that recreates a manager without restarting would have
permanently rejected previously used session ids with a misleading error code.

## Not fixed, and deliberately so

The `INVALID_EPOCH` code returned for a VMU id collision is wrong — it is not an
epoch problem. Correcting it changes a wire error code, which section 3.8 of the
resubmission plan gates behind engineering-owner approval, so it is reported
rather than changed here.

## Residual

A pre-existing failure set remains in a full-suite run and is **not** explained
by this cause. Those files pass per-file. Until that is separately diagnosed,
section 8.7 of the resubmission plan stands: the per-file run is the comparison
unit, and a whole-suite count is not admissible evidence in either direction.
