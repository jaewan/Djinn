"""Qualify an indivisible Tensor Process AdaBN update on the shared phase owner."""

import argparse
import asyncio
import copy
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch

import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.server.completion_safe_launch import completion_cleanup_allowed
from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.session_manager import SessionState
from djinn.server.tensor_process_runtime import TensorProcessError
from experiments.sam_llama_placement.device_owner import Authority, DeviceOwner, Phase, PhaseProgress
from experiments.tp.b4_adabn_campaign import _isolated_native, _stub_lzma, session_batch
from experiments.tp.capacity_crash import djinn_adopt, djinn_execute, make_runtime
from experiments.tp.contribution_residue import _cpu_clone, _djinn_live, _tokens, bn_names


class AdaBNAdapter:
    def __init__(self, runtime, sessions, owner, deployed, *, workspace):
        self.runtime = runtime
        self.sessions = sessions
        self.owner = owner
        self.deployed = deployed
        self.workspace = workspace
        self.adopted = {}

    def adopt(self, session):
        reply = djinn_adopt(self.runtime, self.sessions, session_id=session, deployed=self.deployed)
        self.adopted[session] = reply
        return dict(reply["logical_data_versions"])

    async def step(self, authority, versions, inputs, target):
        session = authority.session
        hold = None
        versions = dict(versions)
        if authority.incarnation != self.runtime.worker_process_epoch or not versions:
            raise ValueError("AdaBN step requires admitted process and storage identities")
        if set(versions.values()) != {authority.version}:
            raise ValueError("AdaBN phase must name the exact version of every mutable storage")
        operation = self.owner.operation(authority, self.runtime.device)

        async def validate():
            nonlocal hold
            lease = self.sessions.capture_request_publication_guard(session).lease
            hold = self.sessions.admit_request(session, authority.epoch, authority.attempt, monotonic() + 300,
                                               uses_vmu_arena=lease.uses_vmu_arena)

        def launch():
            self.sessions.grant_request_started(hold)
            self.sessions.check_request_authority(hold)
            # Tensor Process already fences producers and commits the entire
            # certified mutation atomically. There is no intermediate yield.
            ack = djinn_execute(self.runtime, session_id=session, deployed=self.deployed,
                                adopted=self.adopted[session], versions=versions, request_id=authority.attempt,
                                inputs=inputs, target=target)
            return PhaseProgress(True, ack)

        try:
            progress = await operation.run(
                Phase("adabn", validate, lambda: self.runtime.device.type, self.workspace), launch)
            ack = progress.value
            if not ack["replayed"]:
                if set(ack["logical_data_versions"]) != set(versions) or set(ack["logical_data_versions"].values()) != {
                    authority.version + 1
                }:
                    raise RuntimeError("AdaBN returned inconsistent committed versions")
                operation.record_publication(authority.version + 1)
            return ack
        finally:
            operation.close()
            if hold is not None and completion_cleanup_allowed():
                self.sessions.release_request_hold(hold)


async def check_cancellation(adapter, versions, batch, target):
    sid = "B"
    authority = Authority(adapter.runtime.worker_process_epoch, sid, 1, next(iter(versions.values())), "cancel-B")
    started, finish = Event(), Event()
    execute = adapter.runtime.execute

    def pause(request):
        started.set()
        if not finish.wait(10):
            raise TimeoutError("cancel qualification did not release the admitted phase")
        return execute(request)

    with patch.object(adapter.runtime, "execute", pause):
        task = asyncio.create_task(adapter.step(authority, versions, (batch,), target))
        try:
            assert await asyncio.to_thread(started.wait, 10), "phase did not admit before cancellation"
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done(), "cancellation detached an admitted phase"
        finally:
            finish.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("the cancelled caller unexpectedly received a reply")
    replay = await adapter.step(authority, versions, (batch,), target)
    assert replay["replayed"] and set(replay["logical_data_versions"].values()) == {authority.version + 1}


async def qualify(device):
    _stub_lzma()
    from torchvision.models import resnet18

    torch.manual_seed(20260821)
    model = resnet18(weights=None).to(device).train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.fc = torch.nn.Linear(model.fc.in_features, 10, device=device)
    target = torch.tensor([2, 7], device=device)
    batches = {sid: [session_batch(device, sid, step) for step in range(2)] for sid in ("A", "B")}
    runtime, sessions = make_runtime(device)
    events = []
    owner = DeviceOwner(GpuReservationController(), HostMemoryBudget(1 << 30),
                        lambda event, **row: events.append(dict(event=event, **row)))
    try:
        deployed = runtime.deploy_module(copy.deepcopy(model), (batches["A"][0],), target)
        adapter = AdaBNAdapter(runtime, sessions, owner, deployed, workspace=1 << 30)
        versions = {sid: adapter.adopt(sid) for sid in ("A", "B")}
        names = bn_names(_djinn_live(runtime, "B"))
        tokens_a, tokens_b = (_tokens(_djinn_live(runtime, sid), names) for sid in ("A", "B"))
        assert names and all(tokens_a[name] != tokens_b[name] for name in names)

        for turn in range(2):
            for sid in ("A", "B"):
                version = next(iter(versions[sid].values()))
                authority = Authority(runtime.worker_process_epoch, sid, 1, version, f"{sid}-{turn}")
                first = await adapter.step(authority, versions[sid], (batches[sid][turn],), target)
                if turn == 0 and sid == "B":
                    replay = await adapter.step(authority, versions[sid], (batches[sid][turn],), target)
                    assert replay["replayed"] and torch.equal(first["loss"], replay["loss"])
                    assert replay["logical_data_versions"] == first["logical_data_versions"]
                    stale = Authority(authority.incarnation, sid, 1, version, "stale-B")
                    try:
                        await adapter.step(stale, versions[sid], (batches[sid][turn],), target)
                    except TensorProcessError as error:
                        assert error.code == "STALE_DATA_VERSION", error
                    else:
                        raise AssertionError("stale AdaBN request executed")
                versions[sid] = dict(first["logical_data_versions"])

        batches["B"].append(session_batch(device, "B", 2))
        await check_cancellation(adapter, versions["B"], batches["B"][-1], target)
        for sid in ("A", "B"):
            observed = _cpu_clone(_djinn_live(runtime, sid), names)
            expected = _isolated_native(model, target, batches[sid], names)
            assert all(torch.equal(observed[name], expected[name]) for name in names)

        # Close A while a real request resource hold keeps its data live.
        lease = sessions.capture_request_publication_guard("A").lease
        borrower = sessions.admit_request("A", 1, "borrow-A", monotonic() + 30,
                                           uses_vmu_arena=lease.uses_vmu_arena)
        sessions.grant_request_started(borrower)
        before = runtime.physical_inventory()
        close = asyncio.create_task(asyncio.to_thread(sessions.kill_session, "A", expected_epoch=1))
        try:
            deadline = monotonic() + 5
            while lease.state is not SessionState.CLOSE_DRAINING:
                assert monotonic() < deadline and not close.done(), "close did not wait for the live hold"
                await asyncio.sleep(0.001)
            held = runtime.physical_inventory()
            assert held["physical_state_bytes"] == before["physical_state_bytes"] and not close.done()
        finally:
            sessions.release_request_hold(borrower)
            await close
        after = runtime.physical_inventory()
        assert after["N_sessions"] == 1 and after["physical_state_bytes"] < held["physical_state_bytes"]
        assert after["text_cdata"] == held["text_cdata"]
        assert sum(row["event"] == "host_publication" for row in events) == 4
        return dict(device=str(device), model="resnet18", exact_buffers_per_session=len(names),
                    exact_replay=True, stale_refused=True, cancelled_attempt_replayed=True, withheld_while_held=True,
                    mutable_bytes_released=held["physical_state_bytes"] - after["physical_state_bytes"],
                    shared_backing_retained=True, events=events)
    finally:
        runtime.close()
        sessions.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["DJINN_SERIALIZE_GPU_EXECUTION"] = "1"
    torch.set_num_threads(2)
    if args.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with args.output.open("x") as handle:
        json.dump(asyncio.run(qualify(torch.device(args.device))), handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
