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
    from djinn.server import gpu_serialization

    # The worker loop is local to this test, so its contended guard must be too.
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    exp = Path(__file__).resolve().parents[1] / "experiments" / "sam2_edit_recovery"
    monkeypatch.syspath_prepend(str(exp))
    from djinn_worker import DjinnWorker
    from harness_support import Hooks
    from native_worker import NativeWorker

    workers = []

    def create(arm, predictor=None, positions=None, *, device="cpu", **kwargs):
        cls = DjinnWorker if arm == "djinn" else NativeWorker
        options = {"positions": positions}
        worker = cls(predictor or Predictor(), {"alice": "alice"}, incarnation="worker",
                     reply_budget=1_000_000, hooks=Hooks(tmp_path / "events.jsonl"),
                     device=device, offload_video_to_cpu=False, offload_state_to_cpu=False,
                     **options, **kwargs)
        if arm == "djinn":
            workers.append(worker)
        return worker

    yield create

    for worker in workers:
        worker.manager.close()
        if worker.loop is not None:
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


def test_frame_reference_checks_cached_view_and_other_aliases(worker_factory):
    from frame_references import project_frames
    from model_positions import PositionSchemaError

    frames = torch.arange(16, dtype=torch.float32).view(2, 2, 2, 2)
    state = {"images": frames, "cached_features": {1: (frames[1:2], {})}}
    stripped = project_frames(state, frames, restore=False)
    assert stripped["images"] is None and stripped["cached_features"] == {1: (None, {})}
    private = frames.clone()
    restored = project_frames(stripped, private, restore=True)
    restored["cached_features"][1][0].zero_()
    assert not private[1].count_nonzero() and frames[1].count_nonzero()

    with pytest.raises(PositionSchemaError, match="exact normalized frame view"):
        project_frames(dict(state, cached_features={1: (frames[:1], {})}), frames, restore=False)
    with pytest.raises(PositionSchemaError, match="aliases normalized frames"):
        project_frames(dict(state, unexpected=torch.from_dlpack(frames[1])), frames, restore=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA frame storage")
def test_frame_reference_store_keeps_exact_frames_across_park(worker_factory):
    from time import monotonic
    from types import SimpleNamespace
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server.session_manager import SessionManager
    from frame_references import FRAME_BYTES, FRAME_SHAPE, FrameReferences
    from model_positions import PositionSchemaError

    manager = SessionManager(vmu=None, heartbeat_timeout_secs=None)
    budget = HostMemoryBudget(FRAME_BYTES)
    bank = FrameReferences("cuda:0", manager, budget, SimpleNamespace(event=lambda *args: None))
    positions = SimpleNamespace(omit_cached_positions=True, scope="predictor-a")
    frames = torch.zeros(FRAME_SHAPE, device="cuda")
    state = {"images": frames, "cached_features": {0: (frames[:1], {})}}
    try:
        manager.create_session(session_id="a", uses_vmu_arena=False)
        manager.accept_epoch("a", 1)
        hold = manager.admit_request("a", 1, "open", monotonic() + 30, uses_vmu_arena=False)
        manager.grant_request_started(hold)
        try:
            stripped, reference = bank.pack(state, positions, hold, seed=True)
            private = bank.restore(stripped, reference, positions, hold)
            private["images"].add_(1)
            with pytest.raises(PositionSchemaError, match="modified immutable"):
                bank.pack(private, positions, hold)
            with pytest.raises(PositionSchemaError, match="does not belong"):
                bank.restore(stripped, dict(reference, session="b"), positions, hold)
            with pytest.raises(PositionSchemaError, match="does not belong"):
                bank.restore(stripped, reference, SimpleNamespace(omit_cached_positions=True, scope="b"), hold)
        finally:
            manager.release_request_hold(hold)

        bank.park_all()
        assert bank.parked_bytes("a") == FRAME_BYTES
        assert budget.snapshot()["reserved_bytes"] == FRAME_BYTES
        hold = manager.admit_request("a", 1, "track", monotonic() + 30, uses_vmu_arena=False)
        manager.grant_request_started(hold)
        try:
            restored = bank.restore(stripped, reference, positions, hold)
            assert torch.equal(restored["images"], frames)
            assert bank.parked_bytes("a") == 0
        finally:
            manager.release_request_hold(hold)
        manager.kill_session("a")
        assert bank.store.inventory() == []
        assert budget.snapshot()["reserved_bytes"] == 0
    finally:
        manager.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backbone cache")
def test_backbone_cache_never_exposes_canonical_maps_or_reuses_an_uncommitted_token(worker_factory):
    from types import SimpleNamespace
    from backbone_cache import BackboneCache, FEATURE_BYTES, FEATURE_SHAPES
    from model_positions import PositionSchemaError

    cleanups = []
    observed = []
    cache = BackboneCache(SimpleNamespace(register_cleanup_callback=cleanups.append),
                          SimpleNamespace(event=observed.append), retain=True)
    grids = [object(), object(), object()]
    positions = SimpleNamespace(scope="a", cached_grids=lambda _: grids)
    maps = [torch.full(shape, index + 1, device="cuda", dtype=torch.float32).contiguous(memory_format=torch.channels_last)
            for index, shape in enumerate(FEATURE_SHAPES)]
    source = {"cached_features": {0: (None, {
        "vision_features": maps[-1], "backbone_fpn": maps, "vision_pos_enc": grids,
    })}}

    stripped, reference = cache.pack(source, positions, "sam")
    assert stripped["cached_features"] == {} and cache.resident_bytes("sam") == FEATURE_BYTES
    private = dict(stripped, images=torch.empty(2, 1, device="cuda"))
    restored = cache.restore(private, reference, positions, "sam")["cached_features"][0][1]
    assert restored["vision_features"] is restored["backbone_fpn"][-1]
    assert restored["backbone_fpn"][0].stride() == maps[0].stride()
    restored["backbone_fpn"][0].zero_()
    retried = cache.restore(private, reference, positions, "sam")["cached_features"][0][1]
    assert torch.equal(retried["backbone_fpn"][0], maps[0])

    with pytest.raises(PositionSchemaError, match="does not belong"):
        cache.restore(private, reference, SimpleNamespace(scope="b"), "sam")
    with pytest.raises(PositionSchemaError, match="aliases backbone features"):
        cache.pack(dict(source, escaped=maps[1][:, :, :1, :1]), positions, "sam")

    # Publishing a new backing token is independent of the state's CAS.
    # An aborted candidate must never become the prior revision's cache.
    _, candidate = cache.pack(source, positions, "sam")
    assert candidate != reference and cache.restore(private, reference, positions, "sam") is private
    assert cleanups[0]("sam") == FEATURE_BYTES
    assert cache.restore(private, candidate, positions, "sam") is private
    assert observed.count("feature_cache_miss") == 2


def test_mixed_sam_bounded_session_slots_and_close_replay(worker_factory):
    from djinn_worker import Refusal

    now = 0
    worker = worker_factory("djinn", session_limit=64, clock=lambda: now)
    first = worker.issue_session_id()
    other_ids = [worker.issue_session_id() for _ in range(63)]
    opening = dict(request("open", "open", {"video": "alice"}), session_id=first)
    assert worker.handle(opening)["status"] == "ok"
    edit = dict(request("edit", "edit", EDIT), session_id=first)
    reply = worker.handle(edit)
    assert reply["revision"] == 1
    close = dict(request("close", "close", {}, 1), session_id=first)
    closed = worker.handle(close)
    assert closed["status"] == "ok"
    with pytest.raises(Refusal, match="slots are full"):
        worker.issue_session_id()
    now = 59.9
    assert worker.handle(close) == closed
    assert worker.handle(edit) == reply
    assert worker.handle(opening)["code"] == "session_closed"
    now = 60
    assert worker.handle(close)["code"] == "unknown_session"
    assert worker.handle(opening)["code"] == "unknown_session"
    for sid in other_ids:
        assert worker.handle(dict(opening, session_id=sid))["code"] == "unknown_session"

    high_water = 0
    for cycle in range(1000):
        now += 1
        sid = worker.issue_session_id()
        assert int(sid) == cycle + 65
        assert worker.handle(dict(opening, session_id=sid))["status"] == "ok"
        assert worker.handle(dict(request("close", "close", {}), session_id=sid))["status"] == "ok"
        assert not worker.manager.sessions and not worker.locks and not worker.active
        high_water = max(high_water, len(worker.sessions) + len(worker._issued))
    assert high_water == 60
    assert worker.handle(opening)["code"] == "unknown_session"


@pytest.mark.parametrize("compact", [False, True])
def test_mixed_sam_quota_failure_preserves_version_and_charges_alias(worker_factory, monkeypatch, compact):
    from djinn.backend.runtime.host_memory import HostMemoryBudget, HostMemoryRejected
    from djinn.server.registered_transition import PAYLOAD_STATE_KEY

    budget = HostMemoryBudget(0)
    worker = worker_factory("djinn", host_continuations=True, host_budget=budget, session_limit=64,
                            compact_host_staging=compact)
    sid = worker.issue_session_id()
    opening = dict(request("open", "open", {"video": "alice"}), session_id=sid)
    assert worker.handle(opening)["code"] == "HOST_PAYLOAD_LIMIT"
    assert not worker.store.has_session_entries(sid)
    assert sid not in worker.manager.sessions
    assert budget.snapshot()["reserved_bytes"] == 0

    budget.limit_bytes = 1 << 20
    original_copy = worker.store._copy_to_device
    calls = 0

    def fail_second_copy(tensor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise HostMemoryRejected("injected payload admission failure")
        return original_copy(tensor)

    monkeypatch.setattr(worker.store, "_copy_to_device", fail_second_copy)
    assert worker.handle(opening)["code"] == "HOST_PAYLOAD_LIMIT"
    assert not worker.store.has_session_entries(sid) and not worker.manager.sessions
    assert budget.snapshot()["reserved_bytes"] == 0
    assert worker.handle(opening)["status"] == "ok"
    edit = dict(request("edit", "edit", EDIT), session_id=sid)
    reply = worker.handle(edit)
    assert reply["revision"] == 1
    prior_charge = budget.snapshot()["reserved_bytes"]
    calls = 0
    second = dict(request("edit", "next", EDIT, 1), session_id=sid)
    assert worker.handle(second)["code"] == "HOST_PAYLOAD_LIMIT"
    assert worker.handle(edit) == reply
    assert budget.snapshot()["reserved_bytes"] == prior_charge

    state_id = worker.sessions[sid]["state_ids"][PAYLOAD_STATE_KEY]
    with worker.store.borrow_many_for_execution(session_id=sid, expected_versions={state_id: 1}) as borrowed:
        alias = borrowed[state_id].detach()
        assert worker.handle(second)["revision"] == 2
        assert budget.snapshot()["categories"]["sam_cpu_continuations"]["quota_reserved_bytes"] > alias.numel()
    owned = budget.snapshot()["categories"]["sam_cpu_continuations"]["quota_reserved_bytes"]
    size = alias.numel()
    del alias, borrowed
    assert budget.snapshot()["categories"]["sam_cpu_continuations"]["quota_reserved_bytes"] == owned - size


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [False, True])
async def test_mixed_dispatch_joins_cancelled_offer_and_fences_revoked_publication(worker_factory, monkeypatch, compact):
    import asyncio
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import gpu_serialization
    from djinn.server.gpu_reservation import GpuReservationController
    from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority, DeviceOwner

    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    budget = HostMemoryBudget(1 << 20)
    events = []
    owner = DeviceOwner(GpuReservationController(), budget, lambda event, **data: events.append((event, data)))
    worker = worker_factory("djinn", caller_owned_dispatch=True, session_limit=64,
                            host_continuations=True, host_budget=budget, compact_host_staging=compact)
    sid = worker.issue_session_id()

    async def validate():
        pass

    async def offer(req):
        identity = Authority("worker", sid, req["session_epoch"], req["base_revision"], req["attempt"])

        async def dispatch():
            reply = await worker.dispatch(dict(req, session_id=sid))
            return ActionResult(reply, reply.get("revision") if reply["status"] == "ok" else None)

        return await owner.run(Action("sam", identity, validate, dispatch, lambda: "cpu"))

    with pytest.raises(RuntimeError, match="device guard"):
        await worker.dispatch(request("open", "bad", {"video": "alice"}))
    assert (await offer(request("open", "open", {"video": "alice"}))).reply["status"] == "ok"
    worker.hooks.arm(sid, "edit", "candidate", "pause")
    pending = asyncio.create_task(offer(request("edit", "edit", EDIT)))
    try:
        assert await asyncio.to_thread(worker.hooks.wait_reached, sid, "edit", "candidate", 5)
        other = asyncio.create_task(offer(request("edit", "next", EDIT, epoch=2)))
        pending.cancel()
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.sleep(0)
        assert not other.done() and not pending.done()
        revoked = worker.handle(dict(request("revoke", "edit", {}), session_id=sid))
        assert revoked == {"status": "ok", "session_epoch": 2, "revision": 0}
    finally:
        worker.hooks.release(sid, "edit", "candidate")
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert (await other).reply["revision"] == 1
    assert [data["authority"]["attempt"] for event, data in events if event == "publication"] == ["open", "next"]


@pytest.mark.asyncio
async def test_mixed_owner_retains_charge_when_fence_fails(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch, gpu_serialization
    from djinn.server.gpu_reservation import GpuReservationController
    from experiments.sam_llama_placement.device_owner import Action, Authority, DeviceOwner

    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(completion_safe_launch, "_completion_fault", None)
    monkeypatch.setattr(completion_safe_launch, "_quarantine", [])
    budget = HostMemoryBudget(8)
    events = []
    owner = DeviceOwner(GpuReservationController(), budget, lambda event, **data: events.append(event))

    async def validate():
        pass

    def broken_fence():
        raise RuntimeError("injected fence failure")

    async def execute():
        await completion_safe_launch.run_completion_safe(lambda: None, broken_fence)

    action = Action("copy", Authority("worker", "sam", 1, 0, "copy"),
                    validate, execute, lambda: pytest.fail("quarantine sampled placement"), host=8)
    with pytest.raises(completion_safe_launch.GpuCompletionUnknown):
        await owner.run(action)
    with pytest.raises(completion_safe_launch.GpuCompletionUnknown):
        await owner.run(action)
    assert events == ["ready", "dispatch", "quarantined"]
    assert budget.snapshot()["reserved_bytes"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(("revoke", "track_phases"), [(False, 3), (False, 2), (False, 4), (True, 1)])
async def test_tracking_yield_keeps_private_state_until_publication(worker_factory, monkeypatch, revoke, track_phases):
    import asyncio
    from threading import Event
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import gpu_serialization
    from djinn.server.gpu_reservation import GpuReservationController
    from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority, DeviceOwner
    from experiments.sam_llama_placement.qualify import SamAdapter

    class TrackingPredictor(Predictor):
        def init_state(self, video, **placement):
            return dict(super().init_state(video, **placement), cached_features={},
                        output_dict_per_obj={0: {"cond_frame_outputs": {0: True}}})

        def _get_image_feature(self, state, frame, batch_size):
            assert batch_size == 1 and frame not in state["cached_features"]
            state["cached_features"][frame] = True

        def propagate_in_video(self, state, start_frame_idx):
            for frame in range(start_frame_idx, 2):
                if frame == 1:
                    assert (frame in state["cached_features"]) == (track_phases == 4)
                state["image"].add_(1)
                yield frame, [2], state["image"].reshape(1, 1, 2, 2)

    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    budget = HostMemoryBudget(1 << 20)
    events = []
    owner = DeviceOwner(GpuReservationController(), budget, lambda event, **row: events.append((event, row)))
    worker = worker_factory("djinn", TrackingPredictor(), caller_owned_dispatch=True, session_limit=64,
                            host_continuations=True, host_budget=budget, compact_host_staging=True, yield_track=True,
                            yield_frame_features=track_phases == 4)
    sam = object.__new__(SamAdapter)
    sam.owner, sam.worker, sam.slot = owner, worker, worker.generations
    sam.phased_sam, sam._sam_lock = True, asyncio.Lock()
    monkeypatch.setattr(sam, "placement", lambda: "gpu:test")
    sid = sam.issue_session_id()
    assert (await sam.call(sid, "open", "open", 0, {"video": "alice"}))["status"] == "ok"
    assert (await sam.call(sid, "edit", "edit", 0, EDIT, replay=True))["code"] == "replay_miss"
    assert worker._current_revision(sid, worker.sessions[sid]) == 0
    assert (await sam.call(sid, "edit", "edit", 0, EDIT))["revision"] == 1

    cut = asyncio.Event()
    resume = asyncio.Event()
    decode_finished = Event()
    run = owner.run

    async def stop_at_first_frame(action):
        result = await run(action)
        if action.phase == "sam_track" and not cut.is_set():
            assert result.reply.complete is False and result.reply.value is None
            cut.set()
            await asyncio.wait_for(resume.wait(), 5)
        return result

    monkeypatch.setattr(owner, "run", stop_at_first_frame)
    pending = asyncio.create_task(sam.call(
        sid, "track", "track", 1, {"start_frame": 0},
        yield_needed=(lambda: not decode_finished.is_set()) if track_phases == 2 else None,
    ))
    try:
        await asyncio.wait_for(cut.wait(), 5)
        assert worker._current_revision(sid, worker.sessions[sid]) == 1

        async def validate():
            pass

        async def execute():
            return ActionResult(reply="served")

        decoded = await owner.run(Action("decode", Authority("worker", "llama", 1, 1, "decode"),
                                         validate, execute, lambda: "gpu"))
        assert decoded.reply == "served"
        decode_finished.set()
        if revoke:
            assert worker.handle(dict(request("revoke", "track", {}), session_id=sid))["session_epoch"] == 2
    finally:
        resume.set()
        reply = await asyncio.wait_for(pending, 5)
    assert sum(event == "settled" and row["phase"] == "sam_track" and row["launched"]
               for event, row in events) == track_phases
    if revoke:
        assert reply["code"] == "stale_owner"
        assert worker._current_revision(sid, worker.sessions[sid]) == 1
    else:
        assert reply["revision"] == 2
        assert len(reply["frames"]) == 2
        assert await sam.call(sid, "track", "track", 1, {"start_frame": 0}, replay=True) == reply
    publications = [event for event, row in events if row["phase"] == "sam_track" and event == "host_publication"]
    assert publications == ([] if revoke else ["host_publication"])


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


class ScopedPredictor(Predictor):
    """Uses a generation-specific positive or negative signal for actual masks."""

    def __init__(self, value):
        import weakref
        from types import SimpleNamespace
        from model_positions import ModelPositions, storage_span

        super().__init__()
        module = torch.nn.Module()
        self.image_encoder = SimpleNamespace(neck=SimpleNamespace(position_encoding=module))
        self.grid = torch.full((1, 1, 2, 2), float(value))
        self.table = object.__new__(ModelPositions)
        self.table.scope = uuid4().hex
        self.table.module_ref = weakref.ref(module)
        self.table.omit_cached_positions = False
        self.table.by_name = {"2x2": self.grid}
        self.table.names = {id(self.grid): "2x2"}
        self.table.storage_spans = (storage_span(self.grid),)

    def init_state(self, video, **placement):
        state = super().init_state(video, **placement)
        state["grid"] = self.grid
        return state

    def add_new_points_or_box(self, state, frame, obj, **points):
        assert state["grid"] is self.grid
        self.edits += 1
        state["obj_ids"] = [obj]
        return frame, [obj], self.grid

    def propagate_in_video(self, state, start_frame_idx):
        assert state["grid"] is self.grid
        for frame in range(2):
            yield frame, state["obj_ids"], self.grid


def test_generation_pins_survive_reload_abort_park_and_replay(worker_factory):
    import base64
    from predictor_generations import GenerationError

    first, second = ScopedPredictor(-1), ScopedPredictor(1)
    worker = worker_factory("djinn", first, first.table)
    opening = request("open", "open", {"video": "alice"})
    assert worker.handle(opening)["status"] == "ok"
    assert worker.handle(opening)["status"] == "ok"
    edit = request("edit", "edit", EDIT)
    worker.hooks.arm("alice", "edit", "candidate", "pause")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker.handle, edit)
        try:
            assert worker.hooks.wait_reached("alice", "edit", "candidate", 10)
            assert worker.reload_predictor(lambda: (second, second.table)) == second.table.scope
            with pytest.raises(GenerationError) as exc:
                worker.reload_predictor(lambda: pytest.fail("third predictor would exceed capacity"))
            assert exc.value.code == "generation_capacity"
            for action in (lambda: worker.store.export_session("alice", 1),
                           lambda: worker.store.commit_export("alice", 1, "stale-digest")):
                with pytest.raises(GenerationError) as exc:
                    action()
                assert exc.value.code == "model_generation_required"
        finally:
            worker.hooks.release("alice", "edit", "candidate")
        committed = future.result(timeout=10)
    assert base64.b64decode(committed["mask_b64"]) == bytes(4)
    assert worker.handle(edit) == committed and first.edits == 1
    assert worker.handle(dict(opening, session_id="bob"))["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {
        "alice": first.table.scope, "bob": second.table.scope}
    bob = worker.handle(dict(edit, session_id="bob"))
    assert base64.b64decode(bob["mask_b64"]) == bytes([1] * 4)
    assert second.edits == 1
    worker.store.park_session("alice")
    worker.store.restore_session("alice")
    observed = worker.handle(request("observe", "observe", {}))
    assert observed["revision"] == 1
    assert all(frame["mask_b64"] == committed["mask_b64"] for frame in observed["frames"])
    worker.hooks.arm("alice", "aborted", "candidate", "abort")
    assert worker.handle(request("edit", "aborted", EDIT, 1))["code"] == "execution_aborted"
    assert worker.handle(request("track", "track", {"start_frame": 0}, 1))["revision"] == 2
    close = request("close", "close", {}, 2)
    assert worker.handle(close) == worker.handle(close) == {"status": "ok", "revision": 2}
    assert not worker.store.has_session_entries("alice")
    assert worker.generation_status()["session_generations"] == {"bob": second.table.scope}
    assert worker.reload_predictor(lambda: (Predictor(), None)) != second.table.scope
    assert worker.handle(dict(request("close", "close", {}, 1), session_id="bob"))["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {}


def test_open_pins_before_seed_and_rolls_back_on_failure(worker_factory, monkeypatch):
    import threading

    first, second = ScopedPredictor(-1), ScopedPredictor(1)
    worker = worker_factory("djinn", first, first.table)
    started, resume = threading.Event(), threading.Event()

    def fail_init(*args, **kwargs):
        started.set()
        assert resume.wait(10)
        raise MemoryError("failed SAM initialization")

    monkeypatch.setattr(first, "init_state", fail_init)
    opening = request("open", "open", {"video": "alice"})
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(worker.handle, opening)
        try:
            assert started.wait(10)
            worker.reload_predictor(lambda: (second, second.table))
            assert worker.generation_status()["session_generations"] == {"alice": first.table.scope}
        finally:
            resume.set()
        assert pending.result(timeout=10)["code"] == "execution_aborted"
    assert worker.generation_status()["session_generations"] == {}
    assert not worker.store.has_session_entries("alice")
    assert worker.handle(opening)["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {"alice": second.table.scope}


def test_reload_failure_preserves_generation_and_inline_export(worker_factory):
    first, other = ScopedPredictor(-1), ScopedPredictor(1)
    worker = worker_factory("djinn")
    original = worker.generation_status()
    opening = request("open", "open", {"video": "alice"})
    assert worker.handle(opening)["status"] == "ok"
    with pytest.raises(ValueError, match="another predictor"):
        worker.reload_predictor(lambda: (first, other.table))
    assert worker.generation_status()["current"] == original["current"]
    bundle = worker.store.export_session("alice", 1)
    assert bundle.manifest
    assert worker.store.abort_export("alice", 1, bundle.digest)["aborted"]
    assert worker.handle(request("edit", "edit", EDIT))["revision"] == 1
    bundle = worker.store.export_session("alice", 1)
    receipt = worker.store.commit_export("alice", 1, bundle.digest)
    assert receipt["released_states"] == len(bundle.manifest)
    assert worker.store.commit_export("alice", 1, bundle.digest)["replayed"]
    assert worker.generation_status()["session_generations"] == {}


def test_model_alias_refusal_keeps_published_masks_and_revision(worker_factory, monkeypatch):
    predictor = ScopedPredictor(-1)
    worker = worker_factory("djinn", predictor, predictor.table)
    assert worker.handle(request("open", "open", {"video": "alice"}))["revision"] == 0
    committed = worker.handle(request("edit", "first", EDIT))
    assert committed["revision"] == 1
    observe = request("observe", "observe", {})
    before = worker.handle(observe)
    original_edit = predictor.add_new_points_or_box

    def alias_in_staged_state(state, *args, **kwargs):
        state["unexpected"] = predictor.grid[..., 1:]
        return original_edit(state, *args, **kwargs)

    retry = request("edit", "again", EDIT, 1)
    with monkeypatch.context() as patch:
        patch.setattr(predictor, "add_new_points_or_box", alias_in_staged_state)
        assert worker.handle(retry)["code"] == "model_position_schema"
    assert worker.handle(observe) == before
    assert worker.handle(retry)["revision"] == 2


@pytest.mark.parametrize("has_old_session", [False, True])
def test_generation_retirement_collects_predictor_cycles_before_return(has_old_session):
    import weakref
    from experiments.sam2_edit_recovery.predictor_generations import PredictorGenerations

    predictor = torch.nn.Module()
    # SAM's wrapped bound methods can keep the module and its tensors in a cycle.
    predictor.self_cycle = [predictor]
    ref = weakref.ref(predictor)
    generations = PredictorGenerations(predictor, None, "cpu")
    del predictor
    if has_old_session:
        generations.pin_open("alice")
    generations.reload(lambda: (torch.nn.Module(), None))
    if has_old_session:
        assert ref() is not None
        generations.release("alice")
    assert ref() is None

def test_native_park_reload_and_private_storage_views(worker_factory):
    import base64
    from native_worker import _move_backings

    original = torch.arange(24).reshape(4, 6)
    view = original[1:, ::2]
    values, size = _move_backings([original, view, view], lambda t: t.device)
    assert size == original.untyped_storage().nbytes()
    assert values[1] is values[2] and values[1].stride() == view.stride()
    assert values[1].storage_offset() == view.storage_offset()
    values[1].fill_(77)
    assert values[0][1, 0] == 77 and original[1, 0] != 77

    first, second = ScopedPredictor(-1), ScopedPredictor(1)
    worker = worker_factory("native", first, first.table)
    def offer(user, op, attempt, payload, rev=0):
        return worker.handle(dict(request(op, attempt, payload, rev), session_id=user))
    assert offer("alice", "open", "open", {"video":"alice"})["status"] == "ok"
    with pytest.raises(ValueError, match="stale"):
        worker.park_session("alice", 1, 1)
    worker.park_session("alice", 1, 0)
    worker.reload_predictor(lambda: (second, second.table))
    assert offer("bob", "open", "open", {"video":"alice"})["status"] == "ok"
    a = offer("alice", "edit", "edit", EDIT)
    b = offer("bob", "edit", "edit", EDIT)
    assert base64.b64decode(a["mask_b64"]) == bytes(4)
    assert base64.b64decode(b["mask_b64"]) == bytes([1]) * 4
    assert offer("alice", "close", "close", {}, 1)["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {"bob": second.table.scope}


def test_native_parked_retry_and_failed_open_keep_authority(worker_factory, monkeypatch):
    import native_worker

    predictor = ScopedPredictor(-1)
    worker = worker_factory("native", predictor, predictor.table)
    opening = request("open", "open", {"video": "alice"})
    with monkeypatch.context() as m:
        def fail_open(*args, **kwargs):
            raise MemoryError("injected initialization failure")
        m.setattr(predictor, "init_state", fail_open)
        assert worker.handle(opening)["code"] == "execution_aborted"
    assert worker.generation_status()["session_generations"] == {}
    assert worker.handle(opening)["status"] == "ok"
    initial = request("edit", "edit", EDIT)
    reply = worker.handle(initial)
    worker.park_session("alice", 1, 1, discard_features=True)
    snapshot = worker.sessions["alice"].snapshot
    with monkeypatch.context() as m:
        def fail_restore(*args, **kwargs):
            raise MemoryError("injected restore failure")
        m.setattr(native_worker, "_move_backings", fail_restore)
        assert worker.handle(initial) == reply
        track = request("track", "track", {"start_frame": 0}, 1)
        assert worker.handle(track)["code"] == "execution_aborted"
        assert worker.sessions["alice"].snapshot is snapshot
    assert worker.handle(track)["revision"] == 2
    assert worker.handle(request("close", "close", {}, 2))["status"] == "ok"
    assert worker.generation_status()["session_generations"] == {}


def test_parking_preserves_lazy_view_bits_and_refuses_split_backings(worker_factory):
    from native_worker import _move_backings

    base = torch.tensor([2+3j, 4+5j])
    views = [base, base.conj(), torch._neg_view(base.conj())]
    moved, size = _move_backings(views, lambda t: t.device)
    assert size == base.untyped_storage().nbytes()
    assert all(torch.equal(x, y) for x, y in zip(views, moved))
    assert [(x.is_neg(), x.is_conj()) for x in moved] == [(x.is_neg(), x.is_conj()) for x in views]
    moved[0][0] = 7+9j
    assert moved[2][0].item() == -7+9j

    backing = torch.arange(8)
    inside = torch.from_dlpack(backing[2:])
    for retain in (None, inside, backing):
        origins = {}
        with pytest.raises(ValueError, match="overlapping"):
            _move_backings([inside, backing], lambda t: None if t is retain else t.device, origins)
        assert origins == {}
    assert backing[2].item() == inside[0].item()


def test_parked_refusals_do_not_require_gpu_restore(worker_factory, monkeypatch):
    worker = worker_factory("native")
    assert worker.handle(request("open", "open", {"video":"alice", "reply_budget":1}))["status"] == "ok"
    worker.park_session("alice", 1, 0)
    snapshot = worker.sessions["alice"].snapshot
    def unexpected_restore(*args):
        raise AssertionError("restore before metadata-only validation")
    monkeypatch.setattr(worker, "_restore", unexpected_restore)
    for op, tag, payload, code in (("edit", "bad", {}, "invalid_request"),
                                   ("track", "empty", {"start_frame":0}, "invalid_request"),
                                   ("observe", "empty-observe", {}, "invalid_request"),
                                   ("edit", "edit", EDIT, "reply_budget_exhausted")):
        assert worker.handle(request(op, tag, payload))["code"] == code
        assert worker.sessions["alice"].snapshot is snapshot
    assert worker.handle(request("close", "close", {}))["status"] == "ok"

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device")
def test_cuda_park_refuses_external_alias_before_publication(worker_factory):
    worker = worker_factory("native",device="cuda:0")
    assert worker.handle(request("open", "open", {"video":"alice"}))["status"] == "ok"
    session = worker.sessions["alice"]
    snapshot = session.snapshot
    original = torch.arange(16,device="cuda:0")
    alias = torch.from_dlpack(original[3:])
    snapshot.state["private"] = [original, alias]
    with pytest.raises(ValueError, match="overlapping"):
        worker.park_session("alice",1,0)
    assert session.snapshot is snapshot and session.parked_devices is None
    original[3] = 111
    assert alias[0].item() == 111
    snapshot.state["private"][1] = original[3:]
    size = worker.park_session("alice",1,0)
    assert size >= original.untyped_storage().nbytes()
    host, offset = session.snapshot.state["private"]
    assert host.device.type == "cpu" and host.untyped_storage()._cdata == offset.untyped_storage()._cdata
    assert worker.handle(request("edit","initial",EDIT))["status"] == "ok"
    restored, view = session.snapshot.state["private"]
    assert restored.is_cuda and restored.untyped_storage()._cdata == view.untyped_storage()._cdata
    assert view[0].item() == 111 and view.storage_offset() == 3
    assert worker.handle(request("close","close",{},1))["status"] == "ok"


def test_prepared_generation_stays_private_and_can_be_discarded(worker_factory):
    from predictor_generations import GenerationError
    worker = worker_factory("djinn")
    g = worker.generations
    old = g.current.scope
    candidate = g.prepare(lambda: (Predictor(), None))
    assert g.pin_open("before").scope == old
    with pytest.raises(GenerationError, match="already live"):
        g.reload(lambda: pytest.fail("would allocate a third predictor"))
    with pytest.raises(GenerationError, match="stale"):
        g.finish_preparation(old, publish=True)
    g.finish_preparation(candidate, publish=True)
    assert g.get("before", old).scope == old and g.pin_open("after").scope == candidate
    g.release("before")
    g.release("after")
    discard = g.prepare(lambda: (Predictor(), None))
    g.finish_preparation(discard, publish=False)
    assert g.current.scope == candidate
    with pytest.raises(GenerationError):
        g.finish_preparation(discard, publish=True)
    with pytest.raises(ValueError):
        g.prepare(lambda: (g.current.predictor, None))
    assert g.reload(lambda: (Predictor(), None)) != candidate


def test_workflow_drains_and_streams_while_open_waits(worker_factory):
    from workflow_service import WorkflowService
    worker = worker_factory("djinn")
    service = WorkflowService(worker, allow_overlap=False)
    try:
        old = worker.generation_status()["current"]
        assert worker.handle(request("open","a-open",{"video":"alice"}))["status"]=="ok"
        assert service.prepare(lambda: pytest.fail("tight cap should defer preparation")) is None
        barrier = service.request_reload(factory=lambda:(Predictor(), None))
        bob = service.submit([dict(request("open","b-open",{"video":"alice"}),session_id="bob")])
        assert not barrier.done()
        alice = service.submit([request("edit","edit",EDIT),request("close","close",{},1)])
        reply, end = alice.replies.get(timeout=5)
        assert reply["revision"] == 1 and not end
        reply, end = alice.replies.get(timeout=5)
        assert reply["status"]=="ok" and end
        assert barrier.result(timeout=5) != old
        assert bob.replies.get(timeout=5)[0]["status"] == "ok"
        assert worker.generation_status()["session_generations"] == {"bob":barrier.result()}
    finally:
        service.close()


def test_workflow_stops_after_rejection_and_checks_session(worker_factory):
    from workflow_service import WorkflowService
    worker = worker_factory("djinn")
    service = WorkflowService(worker, allow_overlap=True)
    try:
        opening=request("open","open",{"video":"alice"})
        with pytest.raises(ValueError):
            service.submit([opening, dict(opening,session_id="bob")])
        flow = service.submit([dict(opening,worker_incarnation="wrong"),opening])
        reply,last = flow.replies.get(timeout=5)
        assert last and reply["code"]=="stale_worker"
        assert not worker.generation_status()["session_generations"]
    finally:
        service.close()


def test_reload_failure_wakes_waiting_work_without_rebinding(worker_factory):
    from threading import Event
    from workflow_service import WorkflowService
    worker = worker_factory("djinn")
    service = WorkflowService(worker, allow_overlap=True)
    entered, release = Event(), Event()
    def failed_factory():
        entered.set()
        assert release.wait(5)
        raise ValueError("bad checkpoint")
    try:
        old = worker.generation_status()["current"]
        future = service.request_reload(factory=failed_factory)
        assert entered.wait(5)
        flow = service.submit([request("open","open",{"video":"alice"})])
        release.set()
        with pytest.raises(ValueError,match="bad checkpoint"):
            future.result(timeout=5)
        reply,last = flow.replies.get(timeout=5)
        assert last and reply["code"]=="reload_failed"
        assert worker.generation_status()=={"current":old,"session_generations":{}}
    finally:
        release.set()
        service.close()


@pytest.mark.parametrize("deadline_order,expected", [
    (True, ["first", "second", "third", "b-close", "a-close"]),
    (False, ["first", "third", "second", "a-close", "b-close"]),
])
def test_workflow_priority_operates_on_ready_steps(worker_factory, deadline_order, expected):
    from threading import Event
    from workflow_service import WorkflowService
    worker = worker_factory("djinn")
    reached, release = Event(), Event()
    order = []
    def execute(req):
        order.append(req["attempt"])
        if req["attempt"] == "first":
            reached.set()
            assert release.wait(5)
        return {"status":"ok"}
    service = WorkflowService(worker, allow_overlap=True, deadline_order=deadline_order, execute=execute)
    try:
        def step(sid, op, name):
            return dict(session_id=sid,op=op,attempt=name)
        b = service.submit([step("b","open","first"),step("b","track","second"),step("b","close","b-close")])
        assert reached.wait(5)
        a = service.submit([step("a","track","third"),step("a","close","a-close")])
        release.set()
        for flow in (a,b):
            while not flow.replies.get(timeout=5)[1]:
                pass
        assert order == expected
    finally:
        release.set()
        service.close()


@pytest.mark.parametrize("handoff", ["written", "disconnect", "timeout"])
def test_worker_finishes_track_delivery_before_retirement(worker_factory, monkeypatch, handoff):
    from threading import Event
    import workflow_service as ws
    worker = worker_factory("djinn")
    if handoff == "timeout":
        monkeypatch.setattr(ws, "DEADLINE_SECONDS", 0.1)
    retired = Event()
    def execute(step):
        if step["op"] == "close":
            retired.set()
        return {"status":"ok"}
    service = ws.WorkflowService(worker, allow_overlap=True, execute=execute)
    try:
        flow = service.submit([dict(op="track",session_id="a"),dict(op="close",session_id="a")],streaming=True)
        assert flow.replies.get(timeout=5)[1] is False
        useful = service.submit([dict(op="edit",session_id="b")])
        assert useful.replies.get(timeout=5)[1] is True
        assert not retired.is_set()
        if handoff == "written":
            service.written(flow,0)
        elif handoff == "disconnect":
            service.detach(flow)
        assert flow.replies.get(timeout=3)[1] is True and retired.is_set()
    finally:
        service.close()


def test_unwritten_track_is_not_an_idle_window(worker_factory):
    from workflow_service import WorkflowService
    worker = worker_factory("djinn")
    service = WorkflowService(worker, allow_overlap=True, execute=lambda req: {"status":"ok"})
    try:
        track = service.submit([dict(op="track",session_id="a")],streaming=True)
        assert track.replies.get(timeout=5)[1]
        assert service.prepare(lambda: pytest.fail("preparing would stall track delivery")) is None
        barrier = service.request_reload(factory=lambda: (Predictor(),None))
        assert not barrier.done()
        service.written(track,0)
        assert barrier.result(timeout=5) == worker.generations.current.scope
    finally:
        service.close()
