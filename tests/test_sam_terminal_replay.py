"""Exercise terminal receipts through the SAM worker's request entry point."""

from concurrent.futures import ThreadPoolExecutor

from tests.test_sam2_edit_recovery_workers import EDIT, Predictor, request, worker_factory


class TrackingPredictor(Predictor):
    def __init__(self):
        super().__init__()
        self.tracks = 0

    def propagate_in_video(self, state, **_):
        self.tracks += 1
        logits = state["image"].reshape(1, 1, 2, 2)
        for frame in range(2):
            yield frame, state["obj_ids"], logits


def test_closed_track_recovers_same_reply_with_no_generation(worker_factory, monkeypatch):
    worker = worker_factory("djinn", TrackingPredictor())
    opened = request("open", "open", {"video": "alice"})
    assert worker.handle(opened)["revision"] == 0
    assert worker.handle(request("edit", "edit", EDIT))["revision"] == 1
    track = request("track", "track", {"start_frame": 0}, revision=1)
    committed = worker.handle(track)
    assert committed["revision"] == 2 and len(committed["frames"]) == 2
    assert worker.handle(request("close", "close", {}, revision=2))["status"] == "ok"
    assert worker.store.stats()["receipt_entries"] == 0
    assert not worker.store.has_session_entries("alice")
    assert not worker.generation_status()["session_generations"]

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal replay attempted to reacquire GPU state")

    monkeypatch.setattr(worker.generations, "get", forbidden)
    monkeypatch.setattr(worker.manager, "admit_request", forbidden)
    committed["frames"][0]["frame"] = "client mutation"
    replayed = worker.handle(track)
    assert replayed["frames"][0]["frame"] == 0
    assert worker.predictor.tracks == 1
    assert worker.handle(dict(track, worker_incarnation="other"))["code"] == "stale_worker"
    assert worker.handle(dict(track, session_epoch=2))["code"] == "stale_owner"
    assert worker.handle(dict(track, payload_digest="other"))["code"] == "invalid_digest"
    assert worker.handle(dict(track, base_revision=0))["code"] == "attempt_conflict"
    assert worker.handle(request("track", "unknown", {"start_frame": 0}, revision=1))["code"] == "session_closed"


def test_close_ignores_full_terminal_quota_and_cannot_extend_window(worker_factory, monkeypatch):
    import terminal_replay

    now = 10.0
    monkeypatch.setattr(terminal_replay, "monotonic", lambda: now)
    worker = worker_factory("djinn", TrackingPredictor())
    worker.terminal_replay.max_entries = 1
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    edit = request("edit", "edit", EDIT)
    committed = worker.handle(edit)
    assert committed["revision"] == 1
    track = request("track", "track", {"start_frame": 0}, revision=1)
    failure = worker.handle(track)
    assert failure == {
        "status": "error", "code": "terminal_reply_budget_exhausted",
        "message": "the replay window has no reply capacity", "revision": 1,
        "execution_started": False, "committed": False,
    }
    assert worker.predictor.tracks == 0

    now = 20.0
    close = request("close", "close", {}, revision=1)
    assert worker.handle(close)["status"] == "ok"
    assert worker.handle(edit) == committed
    now = 70.0
    assert worker.handle(edit)["code"] == "session_closed"
    assert worker.handle(close)["status"] == "ok"
    # Expired storage is returned to the service, not retained as an active hold.
    opened = dict(request("open", "open", {"video": "alice"}), session_id="bob")
    assert worker.handle(opened)["status"] == "ok"
    assert worker.handle(dict(edit, session_id="bob"))["revision"] == 1


def test_revoke_discards_uncommitted_terminal_reservation(worker_factory):
    worker = worker_factory("djinn", Predictor())
    worker.terminal_replay.max_entries = 1
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    edit = request("edit", "edit", EDIT)
    worker.hooks.arm("alice", "edit", "candidate", "pause")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker.handle, edit)
        try:
            assert worker.hooks.wait_reached("alice", "edit", "candidate", 10)
            revoked = worker.handle(request("revoke", "edit", {}))
            assert revoked["session_epoch"] == 2
        finally:
            worker.hooks.release("alice", "edit", "candidate")
        assert future.result(timeout=10)["code"] == "stale_owner"
    new_edit = request("edit", "edit", EDIT, epoch=2)
    committed = worker.handle(new_edit)
    assert committed["revision"] == 1
    assert worker.handle(request("close", "close", {}, revision=1, epoch=2))["status"] == "ok"
    assert worker.handle(edit)["code"] == "stale_owner"
    assert worker.handle(new_edit) == committed


def test_failure_after_cas_cannot_drop_terminal_reply(worker_factory, monkeypatch):
    import djinn_worker

    worker = worker_factory("djinn", Predictor())
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    execute = djinn_worker.execute_registered_transition

    def commit_then_fail(*args, **kwargs):
        execute(*args, **kwargs)
        raise RuntimeError("failure after successful CAS")

    monkeypatch.setattr(djinn_worker, "execute_registered_transition", commit_then_fail)
    edit = request("edit", "edit", EDIT)
    assert worker.handle(edit)["status"] == "error"
    assert worker.handle(request("close", "close", {}, revision=1))["status"] == "ok"
    assert worker.handle(edit)["revision"] == 1
    assert worker.predictor.edits == 1
