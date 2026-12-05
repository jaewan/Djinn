from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight import Broker, SessionManager
from native_worker import Session


def test_framework_revoke_and_replacement_fence_current_application_revision():
    session = Session(1, {"cached_features": {0: object()}}, 100)
    worker = SimpleNamespace(incarnation="one", sessions={"sid": session})
    manager = SessionManager(vmu=None, heartbeat_timeout_secs=None)
    try:
        broker = Broker(manager)
        broker.publish(worker, "sid", 1, 0)
        grant, _ = broker.grants["sid"]
        with session.execution_lock:
            assert broker.release(worker, grant) == "busy"
        manager.accept_epoch("sid", 2)
        assert broker.release(worker, grant) == "stale_grant"
        assert session.snapshot.state["cached_features"]
        manager.kill_session("sid", expected_epoch=2)
        manager.create_session(session_id="sid", uses_vmu_arena=False)
        assert broker.release(worker, grant) == "stale_grant"
        assert session.snapshot.state["cached_features"]
        session.epoch = 3
        broker.publish(worker, "sid", 3, 0)
        current, _ = broker.grants["sid"]
        assert broker.release(worker, current) == "released"
        assert broker.release(worker, current) == "empty"
        broker.close("sid", 3)
        assert broker.release(worker, current) == "stale_grant"
    finally:
        manager.close()
