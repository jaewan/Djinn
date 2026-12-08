"""Calibrate deadlines and execute fresh, counterbalanced mixed process blocks."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from threading import Event
from time import monotonic_ns
from uuid import uuid4

import torch
from transformers import AutoModelForCausalLM

from djinn.backend.runtime.host_memory import HostMemoryBudget, get_host_memory_budget
from djinn.server.completion_safe_launch import await_uninterruptibly, completion_cleanup_allowed
from djinn.server.gpu_reservation import GpuReservationRejected, get_gpu_reservation_controller
from djinn.server.host_swap_pool_v2 import get_swap_pool
from experiments.llama_phase_placement.qualify import GIB, MIB, SNAPSHOT
from experiments.sam_llama_placement.device_owner import Authority, DeviceOwner
from experiments.sam_llama_placement.llama_adapter import LlamaAdapter
from experiments.sam_llama_placement.native_adapter import NativeLlamaAdapter, NativeSamAdapter
from experiments.sam_llama_placement.policy import Cut, Offer, choose, optimum
from experiments.sam_llama_placement.qualify import (
    ALICE_CORRECTION, ALICE_INITIAL, SAM_RESTORE_HOST, SAM_WORKSPACE,
    Hooks, SamAdapter, check_sam_reply, configure, memory,
)

ARMS = ("djinn-local", "native-joint", "djinn-joint", "native-local")
ORDERS = tuple(tuple(ARMS[(offset + position) % len(ARMS)] for position in (0, 1, 3, 2))
               for offset in range(len(ARMS)))
OFFERS = ("edit", "track", "decode")


class Capture(Hooks):
    def __init__(self):
        super().__init__("/dev/null")
        self.logits = []
        self.commits = []
        self.staging_bytes = 0
        self.staging_cpu_ns = 0
        self.continuation_transfer_bytes = {"upload": 0, "download": 0}
        self.feature_cache_events = {}
        self.resident_publications = []

    def staging_time(self, elapsed):
        self.staging_cpu_ns += elapsed

    def event(self, name, data=None):
        if name == "logits":
            self.logits.append(data["logit_sha256"])
        elif name == "commit":
            self.commits.append(dict(self.local.identity, revision=data["revision"]))
        elif name == "resident_publication":
            self.resident_publications.append(dict(data, ns=monotonic_ns()))
        elif name == "copy":
            self.staging_bytes += data.get("bytes", data.get("serialized_bytes", 0))
            if data.get("stage") == "restore_device_staging":
                self.continuation_transfer_bytes["upload"] += data["bytes"]
            elif data.get("stage") == "build_staging" and data.get("source") == "cuda":
                self.continuation_transfer_bytes["download"] += data["bytes"]
        elif name.startswith("feature_cache_"):
            self.feature_cache_events[name] = self.feature_cache_events.get(name, 0) + 1


def settle():
    started = monotonic_ns()
    before = memory()
    torch.cuda.empty_cache()
    return dict(**memory(), pre_flush=before, flush_ns=monotonic_ns() - started)


class Block:
    def __init__(self, args):
        self.args = args
        self.cap = int(args.cap * GIB)
        self.host = get_host_memory_budget()
        self.pin = HostMemoryBudget(2 * GIB)
        self.pool = get_swap_pool()
        self.model = AutoModelForCausalLM.from_pretrained(
            SNAPSHOT, torch_dtype=torch.float16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
        self.sam_ref = json.loads(args.sam_oracle.read_text())["old"]["alice"]
        self.llama_ref = json.loads(args.llama_oracle.read_text())["oracle_sha256"]

    @asynccontextmanager
    async def trial(self, arm, *, sam=True, llama=True, workspace=768 * MIB, compact_host_staging=False,
                    phased_sam=False, yield_track=False, resident_cache=False, yield_frame_features=False,
                    frame_references=False, feature_cache_mode="inline", resident_mode=None, direct_dispatch=False,
                    structured_replies=False, seed_sam=True, resident_session_limit=1, kv_layout="dense"):
        trace = []
        hooks = Capture()
        controller = get_gpu_reservation_controller()
        def sample_memory(phase):
            if resident_cache and phase in {"decode", "sam_edit", "sam_track"}:
                return dict(**memory(), flush_ns=0)
            return settle()

        owner = DeviceOwner(controller, self.host, lambda event, **row: trace.append(
            dict(event=event, ns=monotonic_ns(), **row)), memory=sample_memory)
        pin_pool = self.pin.reserve("kv-pool", "kv_pinned_capacity", GIB)
        trial = Trial(arm, self, owner, hooks, trace)
        try:
            if llama:
                if arm == "djinn":
                    trial.llama = LlamaAdapter(self.model, owner, trial.incarnation, workspace=workspace,
                                               kv_layout=kv_layout)
                else:
                    trial.llama = NativeLlamaAdapter(self.model, owner, workspace=workspace,
                                                     incarnation=trial.incarnation, kv_layout=kv_layout)
                await trial.llama.seed()
            if sam:
                adapter = SamAdapter if arm == "djinn" else NativeSamAdapter
                options = (dict(compact_host_staging=compact_host_staging, phased_sam=phased_sam,
                                yield_track=yield_track, yield_frame_features=yield_frame_features,
                                frame_references=frame_references,
                                feature_cache_mode=feature_cache_mode, resident_mode=resident_mode,
                                direct_dispatch=direct_dispatch,
                                structured_replies=structured_replies,
                                resident_session_limit=resident_session_limit) if arm == "djinn" else {})
                with self.host.reserve("sam-load", "sam_load_staging", SAM_RESTORE_HOST):
                    trial.sam = adapter(owner, self.host, self.pin, self.args.inputs, hooks,
                                        incarnation=trial.incarnation, **options)
                trial.sid = trial.sam.issue_session_id()
                if seed_sam:
                    assert (await trial.sam.call(trial.sid, "open", "open", 0, {"video": "alice"}))["status"] == "ok"
                    check_sam_reply(await trial.sam.call(trial.sid, "initial", "edit", 0, ALICE_INITIAL),
                                    [self.sam_ref["edit_1_preview"]])
                    trial.revision = 1
            settle()
            yield trial
        except GpuReservationRejected as error:
            if error.reason == "physical_hbm_reservation" and completion_cleanup_allowed():
                # A refused adapter coroutine can be the last owner of its
                # host images via traceback locals. Keep the refusal and
                # stack locations while dropping those completed frames.
                from traceback import clear_frames
                clear_frames(error.__traceback__)
            raise
        finally:
            await trial.close()
            pin_pool.release()
            gc.collect()
            settle()
            assert self.host.snapshot()["reserved_bytes"] == 0, self.host.snapshot()
            assert self.pin.snapshot()["reserved_bytes"] == 0 and not self.pool.swapped_sessions


class Trial:
    def __init__(self, arm, block, owner, hooks, trace):
        self.arm, self.block, self.owner, self.hooks, self.trace = arm, block, owner, hooks, trace
        self.sam = self.llama = None
        self.revision = 0
        self.client_tasks = {}
        self.decode_finished = Event()
        self.skip_idle_yields = False
        self.inline_decode_verification = False
        self.resident_decode_only = False
        self.physical_release = 0
        self.incarnation = uuid4().hex

    def cut(self, start, committed):
        margin = self.owner.controller.safety_margin_bytes
        state = self.sam.placement()
        resident = state.startswith("gpu:")
        restore = self.sam.restore_demand()
        # The frozen measured SAM predictor recovery is a lower bound on both
        # arms. Native additionally parks its own exact snapshot.
        reclaimable = self.block.args.release_bytes if resident else 0
        grants = self.owner.controller.guaranteed("llama")
        return Cut(monotonic_ns() - start, max(0, memory()["driver_free"] - margin),
                   resident, reclaimable, restore, self.prediction["release"], self.prediction["restore"],
                   frozenset(committed), sum(grants[:2]) if grants is not None else 0,
                   release_authorized=resident or state == "host",
                   restore_authorized=resident or state in {"host", "partial-snapshot"})

    async def move(self, name):
        result = await self.sam.move(self.sid, self.revision, name)
        return result.released_bytes

    async def decode(self):
        authority = Authority(self.incarnation, "llama", 1, 1, "decode")
        if self.resident_decode_only:
            return await self.llama.decode(authority)
        # Reclaim can retire the derived features and then the normalized
        # frames. The allocator can keep a segment after the first retirement,
        # so each attempt rechecks real headroom and keeps the original identity.
        for _ in range(2):
            try:
                return await self.llama.decode(authority)
            except GpuReservationRejected as error:
                shortfall = error.required_bytes + error.safety_margin_bytes - error.free_bytes
                if (self.arm != "djinn" or self.sam is None or error.phase != "decode"
                        or error.reason != "physical_hbm_reservation"
                        or not await self.sam.park_frames(self.sid, self.revision, shortfall)):
                    raise
        return await self.llama.decode(authority)

    async def submit(self, name, start, offered_ns):
        begin = monotonic_ns() - start
        first_logit = len(self.hooks.logits)
        try:
            if name == "decode":
                reply = (await self.decode()).reply
            else:
                payload = ALICE_CORRECTION if name == "edit" else {"start_frame": 0}
                def pending_decode():
                    return not self.decode_finished.is_set()

                reply = await self.sam.call(self.sid, name, name, self.revision, payload,
                                            yield_needed=pending_decode if self.skip_idle_yields else None)
                if reply["status"] == "ok":
                    self.revision = reply["revision"]
        except GpuReservationRejected as error:
            reply = error.response()
        if name == "decode":
            self.decode_finished.set()
        logits = self.hooks.logits[first_logit:]
        sent = monotonic_ns() - start
        verification_enqueued = monotonic_ns() - start
        verification = (name, reply, logits, start, offered_ns, begin, sent, verification_enqueued)
        if name == "decode" and self.inline_decode_verification:
            # Decode already returns a digest and sequence length. It has no
            # mask decoding or hashing to move onto a shared worker thread.
            receipt = asyncio.get_running_loop().create_future()
            receipt.set_result(self.verify(*verification))
        else:
            receipt = asyncio.create_task(asyncio.to_thread(self.verify, *verification))
        self.client_tasks[name] = receipt
        return reply["status"] == "ok"

    async def submit_with_resident_offer(self, offer, other, start, committed, scheduled):
        first = asyncio.create_task(self.submit(offer.name, start, offer.ready_ns))
        try:
            delay = max(0, start + other.ready_ns - monotonic_ns()) / 1e9
            done, _ = await asyncio.wait({first}, timeout=delay)
            if not done:
                # Overlap is only for a ready, resident offer. Dispatch still
                # revalidates capacity and authority at each actual device cut.
                cut = self.cut(start, committed)
                if cut.resident and cut.free >= other.required_free(cut.grants):
                    scheduled.add(other.name)
                    if await self.submit(other.name, start, other.ready_ns):
                        committed.add(other.name)
            return await asyncio.shield(first)
        finally:
            if not first.done():
                await await_uninterruptibly(asyncio.gather(first, return_exceptions=True), reraise_deferred=False)
            elif not first.cancelled():
                first.exception()

    def verify(self, name, reply, logits, start, offered, begun, sent, verification_enqueued):
        verification_started = monotonic_ns() - start
        import base64

        receipt = dict(offer=name, offered_ns=offered, dispatched_ns=begun, sent_ns=sent,
                       verification_enqueued_ns=verification_enqueued, verification_started_ns=verification_started,
                       revision=reply.get("revision"), status=reply["status"])
        if reply["status"] == "ok":
            if name == "decode":
                receipt.update(logits=[reply["logit_sha256"]], seq_length=reply["seq_length"])
            else:
                receipt.update(logits=logits, masks=[
                    sha256(base64.b64decode(mask["mask_b64"], validate=True)).hexdigest()
                    for mask in reply.get("frames", [reply])])
        else:
            receipt["code"] = reply.get("code")
            if name == "decode" and self.resident_decode_only:
                receipt.update(reason=reply.get("reason"), metrics=reply.get("metrics", {}))
        receipt["verification_finished_ns"] = receipt["received_ns"] = monotonic_ns() - start
        return receipt

    async def receipts(self):
        return {key: await task for key, task in self.client_tasks.items()}

    async def close(self):
        if self.sam is not None:
            revision = self.sam.live_revision(getattr(self, "sid", None))
            if revision is not None:
                assert (await self.sam.call(self.sid, "close", "close", revision, {}))["status"] == "ok"
            if self.arm == "djinn":
                self.sam.worker.manager.close()
                if self.sam.worker.frames is not None:
                    assert not self.sam.worker.frames.store.inventory()
                if self.sam.worker.features is not None:
                    assert not self.sam.worker.features.entries
                self.sam.worker.server._experimental_registered_dispatch = None
            self.sam = None
        if self.llama is not None:
            await self.llama.close()
            self.llama = None

    async def timing(self, pattern, config):
        self.prediction = config["predictions"][self.arm]
        deadlines = config["deadlines_ns"]
        profile = config.get("execution_profile", {})
        self.skip_idle_yields = profile.get("skip_idle_yields", False)
        self.inline_decode_verification = profile.get("inline_decode_verification", False)
        deadline_notice = profile.get("deadline_notice", False)
        layout = self.llama.kv_layout
        if layout != profile.get("llama_kv_layout", "dense"):
            raise ValueError("adapter KV layout differs from the frozen profile")
        destination = self.llama.next_bytes
        # If an optional spare cannot be used, another holder may retain its backing.
        growth = destination if layout == "spare" else 128 * 1024
        offers = tuple(Offer(name, pattern["sam_ns"] if name != "decode" else pattern["llama_ns"],
                            (pattern["sam_ns"] if name != "decode" else pattern["llama_ns"]) + deadlines[name],
                            self.prediction[name],
                            SAM_WORKSPACE if name != "decode" else self.llama.workspace + destination,
                            0 if name != "decode" else growth,
                            frozenset({"edit"}) if name == "track" else frozenset()) for name in OFFERS)
        offers_by_name = {offer.name: offer for offer in offers}
        scheduled, committed = set(), set()
        moves = []
        notice_used = pattern["notice_ns"] is None
        torch.cuda.reset_peak_memory_stats()
        first_trace = len(self.trace)
        initial_memory = memory()
        first_copy_bytes = self.hooks.staging_bytes
        first_transfer_bytes = self.hooks.continuation_transfer_bytes.copy()
        first_cache_events = self.hooks.feature_cache_events.copy()
        first_staging_cpu = self.hooks.staging_cpu_ns
        start = monotonic_ns()
        initial_cut = self.cut(start, committed)
        oracle = optimum(replace(initial_cut, now_ns=0), offers, notice_ns=pattern["notice_ns"])

        while len(scheduled) < len(offers):
            cut = self.cut(start, committed)
            remaining = [offer for offer in offers if offer.name not in scheduled]
            notice = not notice_used and pattern["notice_ns"] <= cut.now_ns
            upcoming = offers_by_name["decode"] if self.joint and "decode" not in scheduled else None
            plan = choose(cut, remaining, joint=self.joint, notice=notice, upcoming_decode=upcoming,
                          deadline_notice=deadline_notice)
            ready = [offer for offer in remaining if offer.ready_ns <= cut.now_ns and offer.requires <= committed]
            if notice:
                notice_used = True
            if plan.steps:
                action = plan.steps[0]
                if action in ("release", "restore"):
                    if len(moves) >= 2 * len(offers):
                        raise RuntimeError("placement decisions failed to make progress")
                    begun = monotonic_ns() - start
                    try:
                        if action == "release" and self.arm == "djinn":
                            decode = offers_by_name["decode"]
                            shortfall = decode.required_free(cut.grants) - cut.free
                            released = await self.sam.park_frames(self.sid, self.revision, shortfall)
                            if released:
                                self.physical_release += released
                                action = "reclaim_cache" if profile.get("feature_cache_mode") == "resident" else "park_frames"
                                moves.append(dict(action=action, start_ns=begun,
                                                  stop_ns=monotonic_ns() - start))
                                continue
                        self.physical_release += await self.move(action)
                    except GpuReservationRejected:
                        break
                    moves.append(dict(action=action, start_ns=begun, stop_ns=monotonic_ns() - start))
                    continue
                offer = offers_by_name[action]
            elif ready:
                # Deliver a typed refusal for an offered action that cannot fit.
                offer = min(ready, key=lambda item: (item.deadline_ns, item.ready_ns, item.name))
                if offer.name != "decode" and not cut.resident:
                    break
            else:
                future = [offer.ready_ns for offer in remaining if offer.ready_ns > cut.now_ns]
                if not notice_used:
                    future.append(pattern["notice_ns"])
                if not future:
                    break
                await asyncio.sleep(max(0, min(future) - (monotonic_ns() - start)) / 1e9)
                continue
            scheduled.add(offer.name)
            other = None
            if self.arm == "djinn" and profile.get("phased_sam", False):
                if offer.name != "decode" and "decode" not in scheduled:
                    other = offers_by_name["decode"]
                elif offer.name == "decode" and "edit" not in scheduled and profile.get("overlap_sam_prep", False):
                    other = offers_by_name["edit"]
            ok = (await self.submit(offer.name, start, offer.ready_ns) if other is None
                  else await self.submit_with_resident_offer(offer, other, start, committed, scheduled))
            if ok:
                committed.add(offer.name)

        received = await self.receipts()
        for offer in offers:
            received.setdefault(offer.name, {"offer": offer.name, "offered_ns": offer.ready_ns, "status": "missing"})
        return dict(offers=received, moves=moves, actions=self.trace[first_trace:], initial_memory=initial_memory,
                    clock_origin_ns=start, initial_grants_bytes=initial_cut.grants,
                    llama_kv_layout=layout, decode_kv_destination_bytes=destination,
                    model_optimum=oracle.on_time, model_optimum_order=oracle.steps,
                    offer_duration_predictions=self.prediction,
                    staging_bytes=self.hooks.staging_bytes - first_copy_bytes, commits=self.hooks.commits.copy(),
                    continuation_transfer_bytes={direction: total - first_transfer_bytes[direction]
                                                 for direction, total in self.hooks.continuation_transfer_bytes.items()},
                    feature_cache_events={event: total - first_cache_events.get(event, 0)
                                          for event, total in self.hooks.feature_cache_events.items()},
                    staging_cpu_ns=self.hooks.staging_cpu_ns - first_staging_cpu,
                    peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


async def calibrate(block, repetitions, kv_layout="dense"):
    samples = {}
    workspace = []
    for arm in ("djinn", "native"):
        measured = {key: [] for key in (*OFFERS, "edit_compute", "track_compute", "release", "restore")}
        for _ in range(repetitions):
            async with block.trial(arm, llama=False, compact_host_staging=True) as trial:
                for move in ("release", "restore"):
                    before = monotonic_ns()
                    await trial.move(move)
                    measured[move].append(monotonic_ns() - before)
                started = monotonic_ns()
                assert await trial.submit("edit", started, 0)
                assert await trial.submit("track", started, 0)
                replies = await trial.receipts()
                for name in ("edit", "track"):
                    measured[name].append(replies[name]["received_ns"])
                    measured[name + "_compute"].append(replies[name]["sent_ns"] - replies[name]["dispatched_ns"])
                assert replies["edit"]["logits"] == [block.sam_ref["edit_2_preview"]["logit_sha256"]]
                assert replies["track"]["logits"] == [block.sam_ref[f"tracked_frame_{i}"]["logit_sha256"] for i in range(2)]
            async with block.trial(arm, sam=False, kv_layout=kv_layout) as trial:
                torch.cuda.reset_peak_memory_stats()
                allocated = torch.cuda.memory_allocated()
                expected_growth = trial.llama.next_bytes
                assert await trial.submit("decode", monotonic_ns(), 0)
                reply = (await trial.receipts())["decode"]
                assert reply["logits"] == [block.llama_ref]
                measured["decode"].append(reply["received_ns"])
                workspace.append(max(0, torch.cuda.max_memory_allocated() - allocated - expected_growth))
        samples[arm] = measured
    return dict(samples=samples, llama_kv_layout=kv_layout,
                native_workspace=(math.ceil(max(workspace) / MIB) + 2) * MIB)


async def run(args):
    configure(int(args.cap * GIB), args.sam_oracle, args.llama_oracle)
    block = Block(args)
    if args.calibrate:
        return await calibrate(block, args.calibrate, args.calibration_kv_layout or "dense")
    raw = args.manifest.read_bytes()
    config = json.loads(raw)
    if (sha256(args.sam_oracle.read_bytes()).hexdigest() != config["baseline"]["sam_oracle_sha256"]
            or block.llama_ref != config["baseline"]["llama_oracle_sha256"]
            or json.loads((args.inputs / "input_manifest.json").read_text()) != config["baseline"]["sam_assets"]):
        raise ValueError("comparison inputs differ from the frozen manifest")
    args.release_bytes = config["release_bytes"]
    profile = config.get("execution_profile", {})
    layout = profile.get("llama_kv_layout", "dense")
    if args.resident:
        async with block.trial("native", workspace=config["native_workspace"], kv_layout=layout) as trial:
            assert await trial.submit("decode", monotonic_ns(), 0)
            return dict(offers=await trial.receipts(), actions=trial.trace, workspace=config["native_workspace"])
    if args.cap not in config["caps"]:
        raise ValueError("mixed timing cap was not frozen")
    workspace = profile.get("decode_workspace_bytes", 768 * MIB)
    if type(workspace) is not int or not 0 < workspace <= 768 * MIB:
        raise ValueError("invalid workspace allowance in frozen decode profile")
    results = []
    order = ORDERS[args.block % len(ORDERS)]
    for mode in order:
        arm, rule = mode.split("-")
        for name, pattern in config["patterns"].items():
            async with block.trial(arm, workspace=workspace, kv_layout=layout,
                                   compact_host_staging=profile.get("compact_host_staging", False),
                                   phased_sam=profile.get("phased_sam", False),
                                   yield_track=profile.get("yield_track", False),
                                   resident_cache=profile.get("resident_cache", False),
                                   yield_frame_features=profile.get("yield_frame_features", False),
                                   frame_references=profile.get("frame_references", False),
                                   feature_cache_mode=profile.get("feature_cache_mode", "inline")) as trial:
                trial.joint = rule == "joint"
                result = await trial.timing(pattern, config)
            results.append(dict(arm=mode, pattern=name, **result))
            with args.output.with_suffix(".partial.jsonl").open("a") as raw_file:
                raw_file.write(json.dumps(results[-1]) + "\n")
    return dict(block=args.block, cap=args.cap, order=order, results=results,
                manifest_sha256=sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--sam-oracle", type=Path, required=True)
    parser.add_argument("--llama-oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--calibrate", type=int, default=0)
    parser.add_argument("--calibration-kv-layout", choices=("dense", "spare"))
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--release-bytes", type=int, default=300836352)
    args = parser.parse_args()
    if args.calibration_kv_layout is not None and not args.calibrate:
        parser.error("timed KV layout comes from the frozen manifest")
    if not args.calibrate and args.manifest is None:
        parser.error("--manifest is required for timed blocks and the resident control")
    if args.output.exists() or args.output.with_suffix(".partial.jsonl").exists():
        parser.error("use a new evidence file")
    with args.output.open("x") as handle:
        json.dump(asyncio.run(run(args)), handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
