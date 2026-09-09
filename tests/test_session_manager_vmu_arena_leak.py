"""A closed SessionManager must not leave its session ids in the global VMU.

Session identity lives in two places: `SessionManager.sessions`, which dies with
the instance, and the VMU's per-session Data arenas, keyed by session id in
process-global state that outlives it. `close()` used to stop only the monitor
thread, so every id a manager created stayed allocated in the VMU. A later
manager in the same process then could not recreate that id --
`allocate_session_data` raises "Session <id> already exists", which the fence
path reports as INVALID_EPOCH, naming neither the cause nor the fix.

Whether an instance is affected is itself order-dependent: `__init__` maps
`vmu=None` onto whichever global VMU exists at construction time, so a manager
constructed before anything calls `get_vmu()` holds no VMU and leaks nothing.
That is why this surfaced as a test-ordering problem
(OSDI_Evaluation/KNOWN_ISSUE_TEST_ISOLATION_20260905.md) rather than as a
straightforward bug: the same constructor call means two different things.
"""
import pytest
import torch

from djinn.server.session_manager import AUTO_VMU, SessionManager

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a real VMU"
)


def _manager():
    # AUTO_VMU is the VMU-bearing case, which is the one that can leak arenas.
    return SessionManager(vmu=AUTO_VMU, heartbeat_timeout_secs=60, monitor_interval_secs=60)


@pytest.fixture
def global_vmu():
    """Ensure a global VMU exists, which is what makes managers VMU-bearing."""
    from djinn.backend.runtime.unified_vmu import get_vmu
    return get_vmu(0)


def test_close_releases_the_vmu_arena_so_the_id_is_reusable(global_vmu):
    sid = "leak_probe_session"

    first = _manager()
    assert first.vmu is not None, "a global VMU exists, so the manager must adopt it"
    assert first.create_session(session_id=sid) == sid
    first.close()

    # The whole point: a brand-new manager in the SAME process must be able to
    # create the same id again.
    second = _manager()
    try:
        assert second.create_session(session_id=sid) == sid, (
            "session id still held by the global VMU after the first manager closed"
        )
        assert second.get_session_info(sid) is not None
    finally:
        second.close()


def test_vmu_argument_distinguishes_auto_from_explicit_none(global_vmu):
    """The hazard this file was written around is now gone by construction.

    Previously `vmu=None` meant "auto-detect", so whether a manager was
    VMU-bearing depended on whether anything earlier in the process had called
    `get_vmu()`. The identical constructor call meant two different things, which
    is what made the suite order-dependent. `AUTO_VMU` now carries that intent
    and `None` means what it says.
    """
    auto = SessionManager(vmu=AUTO_VMU, heartbeat_timeout_secs=60, monitor_interval_secs=60)
    explicit = SessionManager(vmu=None, heartbeat_timeout_secs=60, monitor_interval_secs=60)
    given = SessionManager(vmu=global_vmu, heartbeat_timeout_secs=60, monitor_interval_secs=60)
    try:
        assert auto.vmu is global_vmu, "AUTO_VMU must attach the existing global VMU"
        assert explicit.vmu is None, (
            "vmu=None must mean no VMU; silently adopting the global one is the "
            "order-dependence this replaced")
        assert given.vmu is global_vmu
        # An explicitly VMU-less manager allocates no arenas, so it cannot leak
        # ids into process-global state at all.
        assert explicit._default_session_bytes == 0
    finally:
        for m in (auto, explicit, given):
            m.close()


def test_the_default_is_auto_detect_not_none(global_vmu):
    """Bare `SessionManager()` must keep attaching an existing global VMU.

    Every production call reaches the constructor without naming `vmu`
    (`get_session_manager()` forwards the sentinel), so if the default silently
    became `None` the server would stop allocating and freeing session arenas
    while every explicit-argument test kept passing.
    """
    m = SessionManager(heartbeat_timeout_secs=60, monitor_interval_secs=60)
    try:
        assert m.vmu is global_vmu, (
            "the default must be AUTO_VMU; a None default would silently strip "
            "VMU accounting from every production manager")
    finally:
        m.close()


def test_get_session_manager_forwards_auto_detect(global_vmu, monkeypatch):
    """The singleton factory is how production constructs its manager."""
    import djinn.server.session_manager as smod
    monkeypatch.setattr(smod, "_global_session_manager", None, raising=False)
    m = smod.get_session_manager()
    assert m.vmu is global_vmu


def test_a_vmu_less_manager_never_touches_global_arena_state(global_vmu):
    """The order-dependence is now structurally impossible for such managers."""
    sid = "no_vmu_session"
    for _ in range(2):
        m = SessionManager(vmu=None, heartbeat_timeout_secs=60, monitor_interval_secs=60)
        try:
            # Repeatable with the same id across instances, because nothing was
            # ever registered in the global VMU to collide with.
            assert m.create_session(session_id=sid) == sid
        finally:
            m.close()


def test_close_is_idempotent_and_survives_an_empty_manager(global_vmu):
    m = _manager()
    m.close()
    m.close()
