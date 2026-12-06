"""Exercise resident SAM publication and lifecycle through the public worker path."""

import asyncio
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.server import gpu_serialization
from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.session_manager import SessionLeaseInvalid
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority, DeviceOwner, Phase, PhaseProgress


EDIT = {"frame": 0, "object_id": 2, "points": [[1, 1]], "labels": [1],
        "clear_old_points": True}
TRACK = {"start_frame": 0}


class AliasedPredictor:
    def __init__(self):
        self.fail_track = False
        self.overlap_track = False
        self.track_runs = 0

    def init_state(self, video, **placement):
        image = torch.zeros((2, 3))
        return {"num_frames": 2, "video_height": 2, "video_width": 2,
                "obj_ids": [], "image": image, "view": image[:, 1:]}

    def add_new_points_or_box(self, state, frame, obj, **points):
        state["obj_ids"] = [obj]
        state["view"].add_(3)
        torch.testing.assert_close(state["view"], state["image"][:, 1:])
        return frame, [obj], state["view"].reshape(1, 1, 2, 2)

    def propagate_in_video(self, state, start_frame_idx):
        self.track_runs += 1
        for frame in range(start_frame_idx, 2):
            state["view"].add_(2)
            torch.testing.assert_close(state["view"], state["image"][:, 1:])
            if frame == 1 and self.fail_track:
                raise RuntimeError("abort after private mutation")
            if frame == 1 and self.overlap_track:
                state["overlap"] = torch.from_dlpack(state["view"])
            obj = state["obj_ids"][0]
            yield frame, [obj], state["view"].reshape(1, 1, 2, 2)


@pytest.fixture
def make_resident(monkeypatch, tmp_path):
    experiment = Path(__file__).resolve().parents[1] / "experiments" / "sam2_edit_recovery"
    monkeypatch.syspath_prepend(str(experiment))
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    from djinn_worker import DjinnWorker
    from harness_support import Hooks
    from experiments.sam_llama_placement.qualify import SamAdapter

    workers = []

    def create(mode="resident", *, direct=False, structured=False):
        budget = HostMemoryBudget(1 << 20)
        events = []
        predictor = AliasedPredictor()
        worker = DjinnWorker(predictor, {"alice": "alice"}, incarnation="worker",
                             reply_budget=1 << 18, hooks=Hooks(tmp_path / "events.jsonl"),
                             device="cpu", offload_video_to_cpu=False, offload_state_to_cpu=False,
                             host_continuations=True, host_budget=budget, session_limit=64,
                             caller_owned_dispatch=True, compact_host_staging=True,
                             resident_mode=mode, yield_track=True, direct_dispatch=direct,
                             structured_replies=structured)
        owner = DeviceOwner(GpuReservationController(), budget,
                            lambda event, **row: events.append((event, row)))
        adapter = object.__new__(SamAdapter)
        adapter.owner, adapter.worker, adapter.slot = owner, worker, worker.generations
        adapter.phased_sam, adapter._sam_lock = True, asyncio.Lock()
        monkeypatch.setattr(adapter, "placement", lambda: "gpu:test")
        workers.append(worker)
        return adapter, predictor, budget, events

    yield create

    for worker in workers:
        worker.manager.close()


async def open_and_edit(adapter):
    sid = adapter.issue_session_id()
    assert (await adapter.call(sid, "open", "open", 0, {"video": "alice"}))["revision"] == 0
    assert (await adapter.call(sid, "edit", "edit", 0, EDIT))["revision"] == 1
    return sid


def image_values(worker, sid, value):
    snapshot = worker.resident.current(sid)
    image, view = sorted(snapshot.tensors.values(), key=lambda tensor: -tensor.numel())
    assert image.untyped_storage()._cdata == view.untyped_storage()._cdata
    assert view.storage_offset() == 1 and view.stride() == (3, 1)
    torch.testing.assert_close(image, torch.tensor([[0, value, value], [0, value, value]]))
    return snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["resident", "checkpoint"])
@pytest.mark.parametrize("direct", [False, True])
async def test_resident_abort_rolls_back_private_aliases_and_retry_publishes_once(make_resident, mode, direct):
    adapter, predictor, budget, events = make_resident(mode, direct=direct)
    sid = await open_and_edit(adapter)
    prior = image_values(adapter.worker, sid, 3.)
    reserved = budget.snapshot()["reserved_bytes"]
    predictor.fail_track = True
    assert (await adapter.call(sid, "track", "track", 1, TRACK))["code"] == "execution_aborted"
    assert image_values(adapter.worker, sid, 3.) is prior
    assert budget.snapshot()["reserved_bytes"] == reserved
    assert (await adapter.call(sid, "track", "track", 1, TRACK, replay=True))["code"] == "replay_miss"
    assert (await adapter.call(sid, "track", "track", 1, {"start_frame": 1}))["code"] == "attempt_conflict"

    predictor.fail_track = False
    reply = await adapter.call(sid, "track", "track", 1, TRACK)
    assert reply["revision"] == 2
    assert image_values(adapter.worker, sid, 7.) is not prior
    assert prior.tensors is not None
    prior_image = next(tensor for tensor in prior.tensors.values() if tensor.shape == (2, 3))
    torch.testing.assert_close(prior_image[:, 1:], torch.full((2, 2), 3.))
    assert await adapter.call(sid, "track", "track", 1, TRACK, replay=True) == reply
    assert predictor.track_runs == 2
    assert sum(event == "host_publication" and row["phase"] == "sam_track" for event, row in events) == 1

    assert (await adapter.call(sid, "close", "close", 2, {}))["revision"] == 2
    with pytest.raises(KeyError):
        adapter.worker.resident.current(sid)
    assert await adapter.call(sid, "track", "track", 1, TRACK, replay=True) == reply


@pytest.mark.asyncio
async def test_resident_revocation_rejects_yielded_candidate_and_keeps_previous_graph(make_resident, monkeypatch):
    adapter, predictor, _, events = make_resident()
    worker = adapter.worker
    sid = await open_and_edit(adapter)
    prior = image_values(worker, sid, 3.)
    at_cut, resume = asyncio.Event(), asyncio.Event()
    original = adapter.owner.run

    async def pause_after_first_frame(action):
        result = await original(action)
        if action.phase == "sam_track" and not at_cut.is_set():
            assert result.reply.complete is False
            at_cut.set()
            await asyncio.wait_for(resume.wait(), 5)
        return result

    monkeypatch.setattr(adapter.owner, "run", pause_after_first_frame)
    pending = asyncio.create_task(adapter.call(sid, "track", "track", 1, TRACK))
    try:
        await asyncio.wait_for(at_cut.wait(), 5)
        assert image_values(worker, sid, 3.) is prior
        revoked = worker.handle({"op": "revoke", "worker_incarnation": "worker", "session_id": sid,
                                 "session_epoch": 1, "attempt": "track"})
        assert (revoked["session_epoch"], revoked["revision"]) == (2, 1)
    finally:
        resume.set()
        rejected = await asyncio.wait_for(pending, 5)
    assert rejected["code"] == "stale_owner"
    assert image_values(worker, sid, 3.) is prior
    assert not any(event == "host_publication" and row["phase"] == "sam_track" for event, row in events)

    retry = {"op": "track", "worker_incarnation": "worker", "session_id": sid, "session_epoch": 2,
             "attempt": "next", "base_revision": 1, "payload": TRACK,
             "payload_digest": hashlib.sha256(json.dumps(TRACK, separators=(",", ":")).encode()).hexdigest()}

    loop = asyncio.get_running_loop()
    operation = adapter.owner.operation(Authority("worker", sid, 2, 1, "next"), worker.device)

    async def run_async(compute):
        async def validate():
            assert worker.sessions[sid]["epoch"] == 2
            assert worker.resident.current(sid).version == 1

        def launch():
            complete, result = compute()
            return PhaseProgress(complete, result)

        progress = await operation.run(Phase("sam_track", validate, adapter.placement, workspace=0), launch)
        return progress.complete, progress.value

    def run_device_phase(compute):
        return asyncio.run_coroutine_threadsafe(run_async(compute), loop).result()

    # The adapter's study interface fixes epoch one. The worker keeps the
    # committed graph independently of the revoked request epoch.
    assert predictor.track_runs == 1
    try:
        reply = await worker.dispatch(retry, run_device_phase=run_device_phase,
                                      require_phase_completion=operation.require_completion)
        assert reply["revision"] == 2
        operation.record_publication(reply["revision"])
    finally:
        operation.close()
    assert predictor.track_runs == 2
    image_values(worker, sid, 7.)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_dispatch", [False, True])
async def test_resident_track_cancellation_resolves_through_effect_free_replay(make_resident, monkeypatch, after_dispatch):
    adapter, predictor, _, events = make_resident()
    sid = await open_and_edit(adapter)
    prior = image_values(adapter.worker, sid, 3.)
    at_cut, resume = asyncio.Event(), asyncio.Event()
    original = adapter.owner.run

    async def pause(action):
        if action.phase != "sam_track" or at_cut.is_set():
            return await original(action)
        result = await original(action) if after_dispatch else None
        at_cut.set()
        await asyncio.wait_for(resume.wait(), 5)
        return result if after_dispatch else await original(action)

    monkeypatch.setattr(adapter.owner, "run", pause)
    pending = asyncio.create_task(adapter.call(sid, "track", "track", 1, TRACK))
    try:
        await asyncio.wait_for(at_cut.wait(), 5)
        assert image_values(adapter.worker, sid, 3.) is prior
        pending.cancel()
        await asyncio.sleep(0)
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, 5)

    replay = await adapter.call(sid, "track", "track", 1, TRACK, replay=True)
    if after_dispatch:
        assert replay["revision"] == 2
        image_values(adapter.worker, sid, 7.)
        assert predictor.track_runs == 1
    else:
        assert replay["code"] == "replay_miss"
        assert image_values(adapter.worker, sid, 3.) is prior
        assert predictor.track_runs == 0
        assert (await adapter.call(sid, "track", "track", 1, TRACK))["revision"] == 2
    assert sum(event == "host_publication" and row["phase"] == "sam_track" for event, row in events) == 1


@pytest.mark.asyncio
async def test_resident_failed_open_releases_unpublished_graph(make_resident, monkeypatch):
    adapter, _, budget, _ = make_resident("checkpoint")
    worker = adapter.worker
    sid = adapter.issue_session_id()

    @contextmanager
    def reject(hold):
        raise SessionLeaseInvalid(sid, "injected open publication denial")
        yield

    with monkeypatch.context() as faults:
        faults.setattr(worker.manager, "request_publication_guard", reject)
        result = await adapter.call(sid, "open", "open", 0, {"video": "alice"})
    assert result["status"] == "error"
    assert sid not in worker.sessions
    with pytest.raises(KeyError):
        worker.resident.current(sid)
    assert budget.snapshot()["reserved_bytes"] == 0
    assert (await adapter.call(sid, "open", "open", 0, {"video": "alice"}))["revision"] == 0


@pytest.mark.asyncio
async def test_resident_terminal_commit_failure_prevents_graph_installation(make_resident, monkeypatch):
    adapter, predictor, budget, _ = make_resident()
    worker = adapter.worker
    sid = await open_and_edit(adapter)
    prior = image_values(worker, sid, 3.)
    reserved = budget.snapshot()["reserved_bytes"]

    def reject(ticket, reply, install):
        assert ticket.key == (sid, 1, "track")
        assert reply
        raise RuntimeError("injected terminal publication failure")

    with monkeypatch.context() as faults:
        faults.setattr(worker.terminal_replay, "commit_and_publish", reject)
        failed = await adapter.call(sid, "track", "track", 1, TRACK)
    assert failed["code"] == "execution_aborted"
    assert worker.terminal_replay.lookup((sid, 1, "track")) is None
    assert image_values(worker, sid, 3.) is prior
    assert budget.snapshot()["reserved_bytes"] == reserved
    assert (await adapter.call(sid, "track", "track", 1, TRACK, replay=True))["code"] == "replay_miss"
    assert (await adapter.call(sid, "track", "track", 1, TRACK))["revision"] == 2
    assert predictor.track_runs == 2


@pytest.mark.asyncio
async def test_resident_error_after_publication_replays_commit_and_retires_old_charge(make_resident, monkeypatch):
    adapter, predictor, budget, _ = make_resident()
    worker = adapter.worker
    sid = await open_and_edit(adapter)
    prior = image_values(worker, sid, 3.)
    original = worker.hooks.event

    def break_telemetry(label, details=None):
        if label == "resident_publication":
            raise RuntimeError("injected post-publication telemetry failure")
        return original(label, details)

    with monkeypatch.context() as faults:
        faults.setattr(worker.hooks, "event", break_telemetry)
        failed = await adapter.call(sid, "track", "track", 1, TRACK)
    assert failed["code"] == "execution_aborted"
    assert image_values(worker, sid, 7.) is not prior
    storage_charge = budget.snapshot()["categories"]["resident_host_tensors"]
    assert storage_charge["leases"] == 1
    assert storage_charge["pending_bytes"] + storage_charge["owned_storage_bytes"] == 24

    replay = await adapter.call(sid, "track", "track", 1, TRACK, replay=True)
    assert replay["revision"] == 2
    assert predictor.track_runs == 1
    assert (await adapter.call(sid, "close", "close", 2, {}))["revision"] == 2
    assert await adapter.call(sid, "track", "track", 1, TRACK, replay=True) == replay


@pytest.mark.asyncio
async def test_resident_portable_export_refuses_and_local_move_preserves_version(make_resident):
    from djinn_worker import Refusal

    adapter, _, budget, _ = make_resident("checkpoint")
    worker = adapter.worker
    sid = await open_and_edit(adapter)
    original = image_values(worker, sid, 3.)
    assert original.checkpoint is not None
    with pytest.raises(Refusal) as error:
        worker.store.export_session(sid, 1)
    assert error.value.code == "portable_export_unsupported"
    with pytest.raises(Refusal) as error:
        worker.store.commit_export(sid, 1, "opaque")
    assert error.value.code == "portable_export_unsupported"
    charged = budget.snapshot()["reserved_bytes"]

    async def move(restore):
        async def validate():
            assert worker.resident.current(sid).version == 1

        async def execute():
            await adapter.owner.fence(lambda: worker.relocate_resident(sid, 1, restore=restore), worker.device)
            return ActionResult()

        action = "restore" if restore else "park"
        await adapter.owner.run(Action(action, Authority("worker", sid, 1, 1, action),
                                       validate, execute, adapter.placement))

    await move(restore=False)
    parked = worker.resident.current(sid)
    assert parked.version == 1 and parked.tensors is None
    assert parked.checkpoint is original.checkpoint
    assert (await adapter.call(sid, "track", "track", 1, TRACK))["code"] == "continuation_parked"
    assert (await adapter.call(sid, "observe", "observe", 1, {}))["code"] == "continuation_parked"
    assert budget.snapshot()["reserved_bytes"] == charged

    await move(restore=True)
    restored = image_values(worker, sid, 3.)
    assert restored.version == 1 and restored.checkpoint is parked.checkpoint
    assert budget.snapshot()["reserved_bytes"] == charged
    observation = await adapter.call(sid, "observe", "observe", 1, {})
    assert observation["status"] == "ok" and observation["revision"] == 1
    assert image_values(worker, sid, 3.) is restored
    assert (await adapter.call(sid, "track", "track", 1, TRACK))["revision"] == 2
    image_values(worker, sid, 7.)


def test_resident_replay_metadata_cannot_be_mutated_by_telemetry_or_a_caller():
    from djinn.server.resident_transition import ResidentContinuations, ResidentVersion

    class Manager:
        def register_cleanup_callback(self, callback):
            pass

    store = ResidentContinuations(Manager())
    first = ResidentVersion(0, {}, {}, 0)
    store.seed("session", first)
    value = {"outputs": {"reply_json": b"exact"}, "server_resource_receipt": {"host_checkpoint": True}}
    store.publish("session", first, ResidentVersion(1, {}, {}, 0), "edit", "digest", value, None,
                  lambda install: install())
    value["server_resource_receipt"]["host_checkpoint"] = False
    replay = store.replay("session", "edit", "digest")
    assert replay["server_resource_receipt"]["host_checkpoint"] is True
    replay["server_resource_receipt"]["host_checkpoint"] = False
    assert store.replay("session", "edit", "digest")["server_resource_receipt"]["host_checkpoint"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["resident", "checkpoint"])
async def test_structured_masks_keep_exact_terminal_replay_and_charge(make_resident, mode):
    from djinn_worker import canonical
    from sam_reply import SamReply

    adapter, predictor, _, _ = make_resident(mode, direct=True, structured=True)
    sid = await open_and_edit(adapter)
    answer = await adapter.call(sid, "track", "track", 1, TRACK)
    assert answer["status"] == "ok" and answer["revision"] == 2
    original = canonical(answer)
    ticket = adapter.worker.terminal_replay.lookup((sid, 1, "track"))
    assert isinstance(ticket.reply, SamReply) and ticket.reply.wire_bytes == len(original)
    answer["frames"][0]["shape"][0] = 999
    answer["frames"][1]["mask_b64"] = ""
    assert canonical(await adapter.call(sid, "track", "track", 1, TRACK, replay=True)) == original
    assert (await adapter.call(sid, "close", "close", 2, {}))["status"] == "ok"
    assert canonical(await adapter.call(sid, "track", "track", 1, TRACK, replay=True)) == original
    assert predictor.track_runs == 1


def test_offline_checkpoint_digest_and_no_clobber(make_resident, tmp_path):
    from djinn.core.continuation_bundle import TensorRef, build_continuation, materialize_continuation
    from experiments.backing_actions.restart_checkpoint import _write, read

    value = torch.arange(5, dtype=torch.int32)
    bundle = build_continuation(session_id="sample", continuation_id="sam2-restart", version=1,
                                tensors={"value": value, "view": value[1:]}, metadata={"view": TensorRef("view")})
    path = tmp_path / "checkpoint"
    saved = _write(path, bundle)
    with pytest.raises(FileExistsError):
        _write(path, bundle)
    with path.open("rb") as stream:
        loaded = read(stream, saved["sha256"], saved["bytes"])
    tensors, metadata = materialize_continuation(loaded, device="cpu")
    assert tensors["value"].untyped_storage()._cdata == metadata["view"].untyped_storage()._cdata
    assert torch.equal(value[1:], metadata["view"])
    body = bytearray(path.read_bytes())
    body[-1] ^= 1
    path.write_bytes(body)
    with path.open("rb") as stream, pytest.raises(ValueError, match="digest mismatch"):
        read(stream, saved["sha256"], saved["bytes"])


@pytest.mark.asyncio
async def test_resident_candidate_refuses_partial_alias_wrapped_as_separate_storage(make_resident):
    adapter, predictor, budget, _ = make_resident()
    sid = await open_and_edit(adapter)
    prior = image_values(adapter.worker, sid, 3.)
    reserved = budget.snapshot()["reserved_bytes"]
    predictor.overlap_track = True
    failed = await adapter.call(sid, "track", "track", 1, TRACK)
    assert failed["code"] == "execution_aborted"
    assert "overlapping storage handles" in failed["message"]
    assert image_values(adapter.worker, sid, 3.) is prior
    assert budget.snapshot()["reserved_bytes"] == reserved
    assert (await adapter.call(sid, "track", "track", 1, TRACK, replay=True))["code"] == "replay_miss"


@pytest.mark.asyncio
async def test_resident_live_session_limit_preserves_old_graph_and_permits_reopening(make_resident):
    adapter, _, budget, _ = make_resident()
    worker = adapter.worker
    first = await open_and_edit(adapter)
    original = image_values(worker, first, 3.)
    charged = budget.snapshot()["reserved_bytes"]
    second = adapter.issue_session_id()
    assert (await adapter.call(second, "second-open", "open", 0, {"video": "alice"}))["code"] == "session_capacity"
    assert image_values(worker, first, 3.) is original
    assert budget.snapshot()["reserved_bytes"] == charged
    assert (await adapter.call(first, "first-close", "close", 1, {}))["status"] == "ok"
    assert (await adapter.call(second, "second-open", "open", 0, {"video": "alice"}))["revision"] == 0
    image_values(worker, second, 0.)


@pytest.mark.asyncio
async def test_resident_host_quota_is_checked_before_cloning_private_payload(make_resident, monkeypatch):
    import djinn_worker

    adapter, predictor, budget, _ = make_resident()
    worker = adapter.worker
    sid = await open_and_edit(adapter)
    prior = image_values(worker, sid, 3.)
    charged = budget.snapshot()["reserved_bytes"]
    original_event = worker.hooks.event
    original_move = djinn_worker._move_backings
    fillers, copies = [], []

    def exhaust_after_reply_reservation(label, details=None):
        if label == "reservation":
            spare = budget.limit_bytes - budget.snapshot()["reserved_bytes"]
            fillers.append(budget.reserve("test", "competing_host_payload", spare))
        return original_event(label, details)

    def record_copy(*args, **kwargs):
        copies.append(True)
        return original_move(*args, **kwargs)

    try:
        with monkeypatch.context() as faults:
            faults.setattr(worker.hooks, "event", exhaust_after_reply_reservation)
            faults.setattr(djinn_worker, "_move_backings", record_copy)
            refusal = await adapter.call(sid, "track", "track", 1, TRACK)
    finally:
        for filler in fillers:
            filler.release()
    assert len(fillers) == 1 and refusal["code"] == "HOST_PAYLOAD_LIMIT"
    assert not copies and predictor.track_runs == 0
    assert image_values(worker, sid, 3.) is prior
    assert budget.snapshot()["reserved_bytes"] == charged
    assert (await adapter.call(sid, "track", "track", 1, TRACK, replay=True))["code"] == "replay_miss"
