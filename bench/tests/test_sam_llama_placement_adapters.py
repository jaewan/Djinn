import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.server import gpu_serialization
from djinn.server.gpu_reservation import GpuReservationRejected
from experiments.sam_llama_placement import campaign, llama_adapter, native_adapter, qualify
from experiments.sam_llama_placement.device_owner import Authority, DeviceOwner


@pytest.mark.parametrize("adapter", [qualify.SamAdapter, native_adapter.NativeSamAdapter])
@pytest.mark.asyncio
async def test_unknown_move_is_rejected_before_reservation(adapter):
    with pytest.raises(ValueError, match="unsupported SAM placement action"):
        await object.__new__(adapter).move("sam", 1, "restroe")


@pytest.mark.asyncio
@pytest.mark.parametrize("can_reclaim", [False, True])
async def test_decode_retries_same_identity_after_frame_park(can_reclaim):
    calls = []
    refusal = GpuReservationRejected(phase="decode", required_bytes=20, free_bytes=24, safety_margin_bytes=12)
    trial = campaign.Trial("djinn", None, None, None, [])
    trial.sid, trial.revision = "sam", 3

    async def decode(authority):
        calls.append(authority)
        if len(calls) == 1:
            raise refusal
        return "decoded"

    async def park(sid, revision, shortfall):
        assert calls == [Authority(trial.incarnation, "llama", 1, 1, "decode")]
        assert (sid, revision, shortfall) == ("sam", 3, 8)
        return 8 if can_reclaim else 0

    trial.sam = SimpleNamespace(park_frames=park)
    trial.llama = SimpleNamespace(decode=decode)
    if can_reclaim:
        assert await trial.decode() == "decoded"
        assert len(calls) == 2 and calls[0] == calls[1]
    else:
        with pytest.raises(GpuReservationRejected) as error:
            await trial.decode()
        assert error.value is refusal and len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("final_fits", [False, True])
async def test_decode_rechecks_capacity_and_bounds_staged_reclaim(final_fits):
    shortfalls = []
    attempts = []
    trial = campaign.Trial("djinn", None, None, None, [])
    trial.sid, trial.revision = "sam", 3

    async def decode(authority):
        attempts.append(authority)
        if len(attempts) == 3 and final_fits:
            return "decoded"
        free = 24 if len(attempts) == 1 else 29
        raise GpuReservationRejected(phase="decode", required_bytes=20, free_bytes=free, safety_margin_bytes=12)

    async def park(sid, revision, shortfall):
        assert (sid, revision) == ("sam", 3)
        shortfalls.append(shortfall)
        return 16 if len(shortfalls) == 1 else 24

    trial.sam = SimpleNamespace(park_frames=park)
    trial.llama = SimpleNamespace(decode=decode)
    if final_fits:
        assert await trial.decode() == "decoded"
    else:
        with pytest.raises(GpuReservationRejected):
            await trial.decode()
    assert shortfalls == [8, 3]
    assert attempts == [Authority(trial.incarnation, "llama", 1, 1, "decode")] * 3


@pytest.mark.parametrize("arm", ["djinn", "native"])
@pytest.mark.asyncio
async def test_duplicate_decode_replays_after_dispatch_without_reservation(arm, monkeypatch):
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    reservations = []

    class Controller:
        @contextmanager
        def reservation(self, **request):
            reservations.append(request["required_bytes"])
            yield

    owner = DeviceOwner(Controller(), HostMemoryBudget(1 << 20), lambda *args, **kwargs: None)
    authority = Authority("audit", "llama", 1, 1, "decode")
    started, finish = asyncio.Event(), asyncio.Event()
    if arm == "djinn":
        model = object.__new__(llama_adapter.LlamaAdapter)
        model.incarnation, model.sid, model.workspace = "audit", "llama", 768 << 20
        model.owner, model.next_token, model.reply = owner, None, None
        model.leases = SimpleNamespace(capture_request_publication_guard=lambda sid: SimpleNamespace(epoch=1))
        model.session = SimpleNamespace(content_version=1, kv_cache=object(), bytes_used=64 << 20)
        monkeypatch.setattr(llama_adapter, "kv_seq_length", lambda _: 511 + model.session.content_version)

        async def turn(*args):
            started.set()
            await finish.wait()
            model.session.content_version = 2
            return "expected"

        model._turn = turn
    else:
        model = native_adapter.NativeLlamaAdapter(None, owner, incarnation="audit")
        model.session.content_version = 1

        async def turn(*args, **kwargs):
            started.set()
            await finish.wait()
            return SimpleNamespace(get_seq_length=lambda: 513), "expected"

        monkeypatch.setattr(native_adapter, "run_completion_safe", turn)

    first = asyncio.create_task(model.decode(authority))
    await asyncio.wait_for(started.wait(), timeout=2)
    duplicate = asyncio.create_task(model.decode(authority))

    async def wait_for_duplicate():
        while not gpu_serialization.guard_has_waiters():
            await asyncio.sleep(0)

    try:
        await asyncio.wait_for(wait_for_duplicate(), timeout=2)
    finally:
        finish.set()
    original, replay = await asyncio.gather(first, duplicate)
    original.reply["logit_sha256"] = "changed by caller"
    assert replay.reply["logit_sha256"] == "expected"
    replay.reply["logit_sha256"] = "another mutation"
    new_retry = await model.decode(authority)
    assert new_retry.reply["logit_sha256"] == "expected"
    assert reservations == [768 << 20]
    assert original.published_version == 2 and replay.published_version is None


@pytest.mark.asyncio
async def test_trial_reclaims_only_the_protected_growth_shortfall(monkeypatch):
    mib = 1 << 20
    free = 100 * mib
    events = []
    controller = SimpleNamespace(safety_margin_bytes=0, guaranteed=lambda sid: (100 * mib, 0))
    block = SimpleNamespace(args=SimpleNamespace(release_bytes=30 * mib))
    hooks = SimpleNamespace(staging_bytes=0, continuation_transfer_bytes={}, feature_cache_events={},
                            staging_cpu_ns=0, commits=[])
    trial = campaign.Trial("djinn", block, SimpleNamespace(controller=controller), hooks, [])
    trial.sid, trial.joint = "1", True
    trial.llama = SimpleNamespace(workspace=11 * mib, next_bytes=64 * mib + 128 * 1024, kv_layout="dense")
    monkeypatch.setattr(campaign, "memory", lambda: {"driver_free": free})
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(campaign.torch.cuda, name, lambda: 0)

    async def park(sid, revision, shortfall):
        nonlocal free
        events.append(("park", shortfall))
        free += 30 * mib
        return 30 * mib

    async def submit(name, start, ready_ns):
        events.append(("submit", name))
        return name == "decode"

    trial.sam = SimpleNamespace(placement=lambda: "gpu:original", restore_demand=lambda: 320 * mib,
                                park_frames=park)
    trial.submit = submit
    config = dict(predictions={"djinn": dict(edit=3, track=3, decode=3, release=2, restore=3)},
                  deadlines_ns=dict(edit=20_000_000, track=20_000_000, decode=10_000_000))
    receipt = await trial.timing(dict(sam_ns=0, llama_ns=0, notice_ns=None), config)
    assert events[:2] == [("park", 128 * 1024), ("submit", "decode")]
    assert receipt["initial_grants_bytes"] == 100 * mib
    assert [move["action"] for move in receipt["moves"]] == ["park_frames"]


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_phase", ["open", "initial"])
async def test_setup_refusal_releases_host_images_and_closes_published_revision_zero(monkeypatch, refused_phase):
    import gc
    import torch

    closed = []
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    monkeypatch.setattr(campaign, "settle", gc.collect)
    block = campaign.Block.__new__(campaign.Block)
    block.args = SimpleNamespace(inputs=None)
    block.host = HostMemoryBudget(2 * campaign.GIB)
    block.pin = HostMemoryBudget(2 * campaign.GIB)
    block.pool = SimpleNamespace(swapped_sessions={})
    block.sam_ref = {"edit_1_preview": None}

    class Sam(qualify.SamAdapter):
        def __init__(self, owner, host, pinned, inputs, hooks, **options):
            self.image = torch.zeros(4)
            self.lease = host.reserve("fixture", "sam_weights", self.image.nbytes)
            self.lease.commit([self.image])
            self.worker = SimpleNamespace(sessions={}, manager=SimpleNamespace(close=lambda: None),
                _current_revision=lambda sid, session: 0, frames=None, features=None, server=SimpleNamespace())

        def issue_session_id(self):
            return "sam"

        async def call(self, sid, attempt, op, revision, payload):
            if attempt == refused_phase:
                raise GpuReservationRejected(phase=f"sam_{attempt}", required_bytes=16, free_bytes=4,
                                             safety_margin_bytes=0)
            if op == "open":
                self.worker.sessions[sid] = {"closed": False}
            if op == "close":
                closed.append(revision)
                self.worker.sessions[sid]["closed"] = True
            return {"status":"ok"}

    monkeypatch.setattr(campaign, "SamAdapter", Sam)
    with pytest.raises(GpuReservationRejected) as refused:
        async with block.trial("djinn", llama=False):
            pytest.fail("unqualified setup entered the trial")
    assert refused.value.phase == f"sam_{refused_phase}"
    assert closed == ([0] if refused_phase == "initial" else [])
    assert block.host.snapshot()["reserved_bytes"] == block.pin.snapshot()["reserved_bytes"] == 0
