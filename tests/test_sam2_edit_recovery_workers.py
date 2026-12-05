"""Exercise the experiment's public worker entry points with small CPU tensors."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest
import torch


class Predictor:
    def __init__(self):
        self.edits = 0

    def init_state(self, video, **placement):
        return {"num_frames": 2, "video_height": 2, "video_width": 2,
                "obj_ids": [], "image": torch.zeros(2, 2)}

    def add_new_points_or_box(self, state, frame, obj, **points):
        self.edits += 1
        state["obj_ids"] = [obj]
        return frame, [obj], state["image"].reshape(1, 1, 2, 2)


@pytest.fixture
def worker_factory(monkeypatch, tmp_path):
    exp = Path(__file__).resolve().parents[1] / "experiments" / "sam2_edit_recovery"
    monkeypatch.syspath_prepend(str(exp))
    from djinn_worker import DjinnWorker
    from harness_support import Hooks
    from native_worker import NativeWorker

    workers = []

    def create(arm):
        cls = DjinnWorker if arm == "djinn" else NativeWorker
        worker = cls(Predictor(), {"alice": "alice"}, incarnation="worker",
                     reply_budget=1_000_000, hooks=Hooks(tmp_path / "events.jsonl"),
                     device="cpu", offload_video_to_cpu=False, offload_state_to_cpu=False)
        if arm == "djinn":
            workers.append(worker)
        return worker

    yield create

    for worker in workers:
        worker.manager.close()
        worker.loop.call_soon_threadsafe(worker.loop.stop)
        worker.loop_thread.join()
        worker.loop.close()


def request(op, attempt, payload, revision=0, epoch=1):
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {"op": op, "session_id": "alice", "session_epoch": epoch,
            "attempt": attempt, "base_revision": revision, "payload": payload,
            "payload_digest": hashlib.sha256(canonical).hexdigest(),
            "offer_id": str(uuid4()), "worker_incarnation": "worker"}


EDIT = {"frame": 0, "object_id": 2, "points": [[1, 1]], "labels": [1],
        "clear_old_points": True}


def test_djinn_partial_seed_can_retry_and_close(worker_factory, monkeypatch):
    worker = worker_factory("djinn")
    original_copy = worker.store._copy_to_device
    copies = 0

    def fail_second_copy(tensor):
        nonlocal copies
        copies += 1
        if copies == 2:
            raise MemoryError("temporary allocation failure")
        return original_copy(tensor)

    monkeypatch.setattr(worker.store, "_copy_to_device", fail_second_copy)
    opening = request("open", "open", {"video": "alice"})
    assert worker.handle(opening)["code"] == "execution_aborted"
    assert not worker.store.has_session_entries("alice")
    assert "alice" not in worker.manager.sessions
    assert "alice" not in worker.sessions
    assert worker.handle(dict(opening, offer_id=str(uuid4())))["revision"] == 0
    assert worker.handle(request("edit", "edit", EDIT))["revision"] == 1
    assert worker.handle(request("close", "close", {}, 1))["status"] == "ok"


def test_djinn_dispatch_timeout_can_reconcile_a_later_commit(worker_factory, monkeypatch):
    import asyncio
    worker = worker_factory("djinn")
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    worker.hooks.arm("alice", "edit", "candidate", "pause")
    submit = asyncio.run_coroutine_threadsafe

    def submit_with_timeout(coroutine, loop):
        future = submit(coroutine, loop)

        def timeout_while_staged(timeout):
            assert worker.hooks.wait_reached("alice", "edit", "candidate", 10)
            raise TimeoutError()

        future.result = timeout_while_staged
        return future

    edit = request("edit", "edit", EDIT)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "run_coroutine_threadsafe", submit_with_timeout)
            assert worker.handle(edit)["code"] == "outcome_unknown"
    finally:
        worker.hooks.release("alice", "edit", "candidate")

    replay = worker.handle(dict(edit, offer_id=str(uuid4())))
    assert replay["revision"] == 1
    assert replay["mask_b64"]
    assert worker.predictor.edits == 1


def test_unclosed_djinn_session_keeps_a_committed_reply(worker_factory):
    worker = worker_factory("djinn")
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    edit = request("edit", "edit", EDIT)
    committed = worker.handle(edit)
    assert committed["revision"] == 1
    with worker.manager.lock:
        worker.manager.sessions["alice"].last_heartbeat_monotonic -= 7200
    worker.manager.kill_session("alice", only_if_expired=True)
    assert worker.handle(dict(edit, offer_id=str(uuid4()))) == committed
    assert worker.predictor.edits == 1
    close = request("close", "close", {}, 1)
    assert worker.handle(close)["status"] == "ok"
    assert not worker.store.has_session_entries("alice")
    assert worker.store.stats()["receipt_entries"] == 0


@pytest.mark.parametrize("arm", ["native", "djinn"])
def test_delayed_revoke_cannot_fence_another_attempt_or_close(worker_factory, arm):
    worker = worker_factory(arm)
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    assert worker.handle(request("edit", "old", EDIT))["revision"] == 1
    late_control = request("revoke", "old", {}, 0)
    worker.hooks.arm("alice", "new", "candidate", "pause")
    with ThreadPoolExecutor(1) as pool:
        staged = pool.submit(worker.handle, request("edit", "new", EDIT, 1))
        try:
            assert worker.hooks.wait_reached("alice", "new", "candidate", 10)
            assert worker.handle(late_control)["code"] == "invalid_request"
        finally:
            worker.hooks.release("alice", "new", "candidate")
        assert staged.result(timeout=10)["revision"] == 2
    close = request("close", "close", {}, 2)
    answer = worker.handle(close)
    assert answer["status"] == "ok"
    assert worker.handle(dict(late_control, offer_id=str(uuid4())))["code"] == "invalid_request"
    assert worker.handle(dict(close, offer_id=str(uuid4()))) == answer


@pytest.mark.parametrize("arm", ["native", "djinn"])
def test_discarded_staging_releases_tensor_without_cyclic_collection(monkeypatch, arm):
    import gc
    import weakref

    exp = Path(__file__).resolve().parents[1] / "experiments" / "sam2_edit_recovery"
    monkeypatch.syspath_prepend(str(exp))
    from djinn_worker import _pack
    from native_worker import _copy_containers

    stage = _pack if arm == "djinn" else _copy_containers
    tensor = torch.ones(1)
    handle = weakref.ref(tensor)
    was_enabled = gc.isenabled()
    try:
        gc.disable()
        snapshot = stage({"tensor": tensor})
        del snapshot, tensor
        assert handle() is None
    finally:
        if was_enabled:
            gc.enable()


def test_cache_grant_fences_revisions_replacement_and_close(worker_factory):
    from dataclasses import replace
    from experiments.sam2_edit_recovery.reclaim_study.cache_reclaim import CacheGrant, release_cached_features

    worker = worker_factory("native")
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    edit = request("edit", "edit", EDIT)
    reply = worker.handle(edit)
    session = worker.sessions["alice"]
    committed = session.snapshot
    committed.state["cached_features"] = {0: torch.ones(1)}
    grant = CacheGrant("worker", "alice", 1, 1)

    assert release_cached_features(worker, replace(grant, worker_incarnation="prior")) == "stale_worker"
    assert release_cached_features(worker, replace(grant, session_id="missing")) == "unknown_session"
    assert release_cached_features(worker, replace(grant, revision=0)) == "stale_revision"
    assert committed.state["cached_features"]
    assert release_cached_features(worker, grant) == "released"
    assert release_cached_features(worker, grant) == "empty"
    assert session.snapshot is committed
    assert worker.handle(edit) == reply
    assert worker.handle(request("edit", "later", EDIT, 1))["revision"] == 2
    session.snapshot.state["cached_features"][1] = torch.ones(1)
    assert release_cached_features(worker, grant) == "stale_revision"
    assert session.snapshot.state["cached_features"]
    assert worker.handle(request("close", "close", {}, 2))["status"] == "ok"
    assert release_cached_features(worker, replace(grant, revision=2)) == "closed"


def test_reclaim_racing_edit_and_revocation(worker_factory):
    from experiments.sam2_edit_recovery.reclaim_study.cache_reclaim import CacheGrant, release_cached_features

    worker = worker_factory("native")
    assert worker.handle(request("open", "open", {"video": "alice"}))["status"] == "ok"
    session = worker.sessions["alice"]
    session.snapshot.state["cached_features"] = {0: torch.ones(1)}
    grant = CacheGrant("worker", "alice", 1, 0)
    worker.hooks.arm("alice", "edit", "candidate", "pause")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(worker.handle, request("edit", "edit", EDIT))
        try:
            assert worker.hooks.wait_reached("alice", "edit", "candidate", 10)
            assert release_cached_features(worker, grant) == "busy"
            assert worker.handle(request("revoke", "edit", {}))["session_epoch"] == 2
        finally:
            worker.hooks.release("alice", "edit", "candidate")
        assert pending.result(timeout=10)["code"] == "stale_owner"
    assert release_cached_features(worker, grant) == "stale_owner"
    assert session.snapshot.state["cached_features"]
    assert release_cached_features(worker, CacheGrant("worker", "alice", 2, 0)) == "released"
