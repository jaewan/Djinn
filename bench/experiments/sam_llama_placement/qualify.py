"""Run the exact forced SAM–Llama handoff on the device used for the isolated references."""

import argparse
import asyncio
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic_ns

import torch
from transformers import AutoModelForCausalLM

from djinn.backend.runtime.host_memory import HostMemoryBudget, get_host_memory_budget
from djinn.server.completion_safe_launch import (
    await_uninterruptibly, completion_cleanup_allowed, release_completed_error_frames, run_completion_safe,
)
from djinn.server.gpu_reservation import GpuReservationRejected, get_gpu_reservation_controller
from djinn.server.host_swap_pool_v2 import get_swap_pool
from experiments.llama_phase_placement.qualify import GIB, MIB, SNAPSHOT
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority, DeviceOwner, Phase, PhaseProgress
from experiments.sam_llama_placement.llama_adapter import LlamaAdapter

SAM = Path(__file__).resolve().parents[1] / "sam2_edit_recovery"
sys.path.insert(0, str(SAM))
from djinn_worker import DjinnWorker, canonical
from backbone_cache import FEATURE_CACHE_MODES
from frame_references import FRAME_BYTES
from harness_support import Hooks
from model_positions import ModelPositions
from prepare_inputs import DEFAULT_ASSETS
from run_comparison import ALICE_CORRECTION, ALICE_INITIAL, BOB_INITIAL
from experiments.sam_llama_placement.sam_slot import EvictableSamSlot

INCARNATION = "mixed-placement"
SAM_WORKSPACE = 480 * MIB
SAM_RESTORE_GPU = 320 * MIB
SAM_RESTORE_HOST = 384 * MIB
CHECKPOINT = DEFAULT_ASSETS / "checkpoints/sam2.1_hiera_tiny.pt"


def check_oracle_device(device, sam_reference, llama_reference):
    # Before device names were recorded, the only frozen SAM images were from an A40.
    sam_device = sam_reference.get("gpu", "NVIDIA A40")
    if device != sam_device or device != llama_reference["gpu"]:
        raise ValueError(f"isolated references target {sam_device} and {llama_reference['gpu']}, worker has {device}")


def configure(cap, sam_oracle, llama_oracle):
    if not __debug__:
        raise RuntimeError("qualification requires Python assertions")
    check_oracle_device(torch.cuda.get_device_name(), json.loads(sam_oracle.read_bytes()),
                        json.loads(llama_oracle.read_bytes()))
    sys.path.insert(0, str(DEFAULT_ASSETS / "sam2"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap / total)
    os.environ.update(DJINN_SERIALIZE_GPU_EXECUTION="1", DJINN_KV_PHYSICAL_PLACEMENT="1",
                      DJINN_HBM_SAFETY_MARGIN_BYTES=str(total - cap + 64 * MIB),
                      DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(4 * GIB),
                      DJINN_KV_HOST_POOL_GB="1", DJINN_KV_HOST_PREPIN="0", DJINN_KV_HOST_PREPIN_GB="0")


def load_sam(checkpoint):
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
                                           str(checkpoint) if checkpoint else None, device="cuda:0")
    positions = ModelPositions(predictor.image_encoder.neck.position_encoding)
    positions.omit_cached_positions = True
    return predictor, positions


def memory():
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                driver_free=torch.cuda.mem_get_info()[0])


class SamAdapter:
    track_phase_workspaces: tuple[int, ...] = ()
    phase_handoff_seconds = 0.0
    epoch = 1

    def __init__(self, owner, host, pinned, inputs, hooks, *, incarnation=INCARNATION,
                 compact_host_staging=False, phased_sam=False, yield_track=False, yield_frame_features=False,
                 frame_references=False, feature_cache_mode="inline", resident_mode=None, direct_dispatch=False,
                 structured_replies=False, resident_session_limit=1):
        self.owner = owner
        self.hooks = hooks
        if phased_sam and not compact_host_staging:
            raise ValueError("split SAM execution requires compact host staging")
        if yield_track and not phased_sam:
            raise ValueError("SAM tracking can only yield through a phased device owner")
        if yield_frame_features and not yield_track:
            raise ValueError("SAM frame-feature yields require tracking checkpoints")
        if feature_cache_mode != "inline" and not phased_sam:
            raise ValueError("backbone cache requires the shared phase owner")
        if resident_mode and not phased_sam:
            raise ValueError("resident continuations require phased SAM")
        self.phased_sam = phased_sam
        self._sam_lock = asyncio.Lock()
        predictor, positions = load_sam(CHECKPOINT)

        def generation(predictor, positions, device):
            return EvictableSamSlot(predictor, positions, device, host=host, pinned=pinned,
                                    factory=lambda: load_sam(None))

        self.worker = DjinnWorker(
            predictor, {name: str(inputs / name) for name in ("alice", "bob")},
            incarnation=incarnation, reply_budget=32 * MIB, hooks=hooks, device="cuda:0",
            offload_video_to_cpu=False, offload_state_to_cpu=False, positions=positions,
            host_continuations=True, host_budget=host, session_limit=64, caller_owned_dispatch=True,
            generation_factory=generation, compact_host_staging=compact_host_staging,
            yield_track=yield_track,
            yield_frame_features=yield_frame_features,
            frame_references=frame_references,
            feature_cache_mode=feature_cache_mode,
            resident_mode=resident_mode, direct_dispatch=direct_dispatch,
            structured_replies=structured_replies,
            resident_session_limit=resident_session_limit,
        )
        self.slot = self.worker.generations

    def scope(self, sid):
        return self.worker.sessions[sid]["generation"]

    def live_revision(self, sid):
        session = self.worker.sessions.get(sid)
        if session is not None and not session["closed"]:
            return self.worker._current_revision(sid, session)
        return None

    def issue_session_id(self):
        return self.worker.issue_session_id()

    def _is_issued(self, sid):
        return sid in self.worker._issued

    async def _dispatch(self, envelope, *, replay_only=False):
        return await self.worker.dispatch(envelope, replay_only=replay_only)

    def restore_demand(self):
        resident = getattr(self.worker, "resident", None)
        if resident is not None and self.worker.resident_session_limit == 1 and resident.parked():
            sid, = [sid for sid, session in self.worker.sessions.items()
                    if not session["closed"] and resident.current(sid).tensors is None]
            weights = 0 if self.slot.placement().startswith("gpu:") else SAM_RESTORE_GPU
            return weights + resident.current(sid).cuda_bytes
        return SAM_RESTORE_GPU

    def placement(self):
        location = self.slot.placement()
        resident = getattr(self.worker, "resident", None)
        if (location.startswith("gpu:") and resident is not None
                and self.worker.resident_session_limit == 1 and resident.parked()):
            return "partial-snapshot"
        return location

    def _frame_growth(self, sid):
        return self.worker.frames.parked_bytes(sid) if self.worker.frames is not None else 0

    async def _validate_session(self, sid, revision, scope):
        with self.worker.lock:
            session = self.worker.sessions.get(sid)
            if (session is None or session["closed"] or session["epoch"] != self.epoch
                    or session["generation"] != scope or self.worker._current_revision(sid, session) != revision):
                raise RuntimeError("SAM placement authority changed")
            self.slot.get(sid, scope, activate=False)

    async def call(self, sid, attempt, op, revision, payload, *, replay=False, yield_needed=None):
        if not self.phased_sam:
            return await self._call(sid, attempt, op, revision, payload, replay=replay, yield_needed=None)
        async with self._sam_lock:
            return await self._call(sid, attempt, op, revision, payload, replay=replay, yield_needed=yield_needed)

    async def _call(self, sid, attempt, op, revision, payload, *, replay, yield_needed):
        if replay and op not in {"edit", "track"}:
            raise ValueError("SAM replay-only dispatch requires an edit or track receipt")
        identity = Authority(self.worker.incarnation, sid, self.epoch, revision, attempt)
        envelope = dict(op=op, attempt=attempt, session_id=sid, session_epoch=self.epoch, base_revision=revision,
                        worker_incarnation=self.worker.incarnation, payload=payload, offer_id=attempt,
                        payload_digest=sha256(canonical(payload)).hexdigest())
        observe_clone = 0
        resident = getattr(self.worker, "resident", None)
        if op == "observe" and resident is not None:
            session = self.worker.sessions.get(sid)
            if session is not None and not session["closed"]:
                snapshot = resident.current(sid)
                if snapshot.tensors is None:
                    return {"status": "error", "code": "continuation_parked"}
                observe_clone = snapshot.cuda_bytes

        async def validate():
            if op in ("edit", "track") and not replay:
                await self._validate_session(sid, revision, self.scope(sid))
                if not self.placement().startswith("gpu:"):
                    raise RuntimeError("SAM inference requires a resident predictor")
            elif op == "open" and not self._is_issued(sid):
                raise RuntimeError("SAM open requires an issued identity")

        async def execute():
            reply = await self._dispatch(envelope, replay_only=replay)
            publishes = reply["status"] == "ok" and not replay and op != "observe"
            return ActionResult(reply, reply["revision"] if publishes else None)

        if self.phased_sam and op in {"edit", "track"} and not replay:
            operation = self.owner.operation(identity, self.worker.device)
            started = False
            cancelled = False
            phase_index = 0

            async def device_phase(compute):
                nonlocal phase_index
                def launch():
                    nonlocal started
                    started = True
                    done, result = compute()
                    return PhaseProgress(done, result)

                async def validate_phase():
                    if cancelled and not started:
                        raise RuntimeError("SAM offer cancelled before device dispatch")
                    await validate()

                claims = self.track_phase_workspaces if op == "track" else ()
                workspace = claims[phase_index] if phase_index < len(claims) else SAM_WORKSPACE
                resident = getattr(self.worker, "resident", None)
                if resident is not None and phase_index == 0:
                    workspace += resident.current(sid).cuda_bytes
                progress = await operation.run(
                    Phase(f"sam_{op}", validate_phase, self.placement, workspace,
                          growth=self._frame_growth(sid)), launch)
                phase_index += 1
                if not progress.complete and self.phase_handoff_seconds:
                    # Leave the owner idle briefly so a newly ready independent
                    # offer can acquire it before this operation queues its next phase.
                    await asyncio.sleep(self.phase_handoff_seconds)
                return progress.complete, progress.value

            def run_device_phase(compute):
                return asyncio.run_coroutine_threadsafe(device_phase(compute), self.owner.loop).result()

            async def host_transition():
                try:
                    reply = await self.worker.dispatch(envelope, run_device_phase=run_device_phase,
                                                       require_phase_completion=operation.require_completion,
                                                       yield_needed=yield_needed)
                    if started and reply["status"] == "ok":
                        operation.record_publication(reply["revision"])
                    return reply
                finally:
                    operation.close()

            task = asyncio.create_task(host_transition())
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
                await await_uninterruptibly(asyncio.gather(task, return_exceptions=True), reraise_deferred=False)
                raise

        growth = 0
        if not replay and op != "close" and getattr(self.worker, "frames", None) is not None:
            growth = FRAME_BYTES if op == "open" else self._frame_growth(sid)
        action = Action(f"sam_{op}", identity, validate, execute, self.placement,
                        workspace=0 if replay or op == "close" else SAM_WORKSPACE + observe_clone, growth=growth)
        return (await self.owner.run(action)).reply

    async def move(self, sid, revision, op, *, interrupt=False):
        if op not in {"release", "restore"}:
            raise ValueError(f"unsupported SAM placement action {op!r}")
        if not self.phased_sam:
            return await self._move(sid, revision, op, interrupt=interrupt)
        async with self._sam_lock:
            return await self._move(sid, revision, op, interrupt=interrupt)

    async def park_frames(self, sid, revision, shortfall):
        frames = self.worker.frames
        features = self.worker.features
        discardable = features.resident_bytes(sid) if features is not None else 0
        if frames is None or self._sam_lock.locked() or not 0 < shortfall <= frames.resident_bytes(sid) + discardable:
            return 0
        async with self._sam_lock:
            scope = self.scope(sid)
            identity = Authority(self.worker.incarnation, sid, self.epoch, revision, "park-frames")

            async def validate():
                await self._validate_session(sid, revision, scope)

            def park():
                if not self.placement().startswith("gpu:"):
                    return 0
                before = torch.cuda.memory_allocated(self.worker.device)
                dropped = features.drop(sid) if discardable else 0
                if dropped:
                    self.hooks.event("feature_cache_reclaim", {"bytes": dropped})
                parked = frames.park(sid)["moved_bytes"] if shortfall > dropped else 0
                retired = max(0, before - torch.cuda.memory_allocated(self.worker.device))
                return min(retired, parked + dropped)

            async def execute():
                released = await self.owner.fence(park, self.worker.device)
                return ActionResult(released_bytes=released)

            phase = "sam_reclaim_cache" if discardable else "sam_park_frames"
            result = await self.owner.run(Action(phase, identity, validate, execute, self.placement))
            return result.released_bytes

    async def _move(self, sid, revision, op, *, interrupt):
        scope = self.scope(sid)
        identity = Authority(self.worker.incarnation, sid, self.epoch, revision, op + ("-interrupt" if interrupt else ""))

        async def validate():
            await self._validate_session(sid, revision, scope)
            if self.worker.resident is not None and self.worker.resident_session_limit > 1:
                raise ValueError("shared predictor placement requires single-session mode")

        def release():
            if self.worker.frames is None and self.worker.resident is None:
                return self.slot.evict()
            before = torch.cuda.memory_allocated(self.worker.device)
            self.worker.relocate_resident(sid, revision, restore=False)
            if self.worker.features is not None:
                self.worker.features.drop_all()
            if self.worker.frames is not None:
                self.worker.frames.park_all()
            self.slot.evict()
            if self.slot.placement() != "host":
                return 0
            return max(0, before - torch.cuda.memory_allocated(self.worker.device))

        async def execute():
            if op == "release":
                released = await run_completion_safe(release, torch.cuda.synchronize, cuda_device="cuda:0")
                return ActionResult(released_bytes=released)
            def restore():
                if self.worker.resident is None or not self.slot.placement().startswith("gpu:"):
                    self.slot.restore(sid, scope, interrupt=interrupt)
                self.worker.relocate_resident(sid, revision, restore=True)

            try:
                await run_completion_safe(restore, torch.cuda.synchronize, cuda_device="cuda:0")
            except RuntimeError as error:
                if not interrupt or not completion_cleanup_allowed(error) or str(error) != "injected partial SAM restore":
                    raise
                release_completed_error_frames(error)
                return ActionResult(reply={"status": "interrupted"})
            return ActionResult()

        return await self.owner.run(Action(f"sam_{op}", identity, validate, execute, self.slot.placement,
                                           growth=self.restore_demand() if op == "restore" else 0,
                                           host=SAM_RESTORE_HOST if op == "restore" else 0,
                                           protects_all_grants=True))

    async def move_continuation(self, sid, revision, *, restore):
        """Move one resident graph while the predictor remains available."""
        async with self._sam_lock:
            scope = self.scope(sid)
            resident = self.worker.resident
            if resident is None or not self.slot.placement().startswith("gpu:"):
                raise ValueError("graph placement needs the resident predictor")
            action = "restore" if restore else "park"
            identity = Authority(self.worker.incarnation, sid, self.epoch, revision, f"continuation-{action}")

            async def validate():
                await self._validate_session(sid, revision, scope)

            async def execute():
                await self.owner.fence(lambda: self.worker.relocate_resident(sid, revision, restore=restore),
                                       self.worker.device)
                return ActionResult()

            await self.owner.run(Action(f"sam_continuation_{action}", identity, validate, execute, self.placement,
                                        growth=resident.current(sid).cuda_bytes if restore else 0,
                                        protects_all_grants=True))


def check_sam_reply(reply, references):
    import base64
    assert reply["status"] == "ok", reply
    masks = reply.get("frames", [reply])
    assert len(masks) == len(references)
    for mask, reference in zip(masks, references, strict=True):
        pixels = base64.b64decode(mask["mask_b64"], validate=True)
        assert list(mask["shape"]) == reference["shape"]
        assert sha256(pixels).hexdigest() == reference["mask_sha256"]


async def qualify(args):
    cap = int(args.cap * GIB)
    configure(cap, args.images / "oracle.json", args.llama_oracle)
    records = []
    def record(event, **row):
        row = dict(event=event, ns=monotonic_ns(), **row)
        records.append(row)
        with trace.open("a") as output:
            output.write(json.dumps(row) + "\n")

    def settle():
        started = monotonic_ns()
        before = memory()
        torch.cuda.empty_cache()
        return dict(**memory(), pre_flush=before, flush_ns=monotonic_ns() - started)

    trace = args.output.with_suffix(".actions.jsonl")
    host = get_host_memory_budget()
    pinned = HostMemoryBudget(2 * GIB)
    # The KV pool can allocate up to this much pinned memory within the shared
    # managed budget. Its actual allocations are charged by the production pool.
    with pinned.reserve("llama-kv-pool", "pinned_pool_capacity", GIB):
        return await run_case(args, cap, record, settle, host, pinned)


async def run_case(args, cap, record, settle, host, pinned):
    hooks = Hooks(args.output.with_suffix(".sam.jsonl"))
    refs = json.loads((args.images / "oracle.json").read_text())
    assert sha256(CHECKPOINT.read_bytes()).hexdigest() == refs["checkpoints"][0]
    llama_oracle = json.loads(args.llama_oracle.read_text())["oracle_sha256"]
    controller = get_gpu_reservation_controller()
    owner = DeviceOwner(controller, host, record, memory=lambda phase: settle())
    pool = get_swap_pool()
    model = AutoModelForCausalLM.from_pretrained(SNAPSHOT, torch_dtype=torch.float16,
                      attn_implementation="sdpa", local_files_only=True).cuda().eval()
    llama = LlamaAdapter(model, owner, INCARNATION)
    sam = None
    receipt = dict(cap_bytes=cap, control=args.control, phased_sam=args.phased_sam)
    try:
        await llama.seed()
        settle()
        with host.reserve("sam-load", "sam_load_staging", SAM_RESTORE_HOST):
            sam = SamAdapter(owner, host, pinned, args.inputs, hooks, compact_host_staging=args.compact_host_staging,
                             phased_sam=args.phased_sam, yield_track=args.yield_track,
                             yield_frame_features=args.yield_frame_features, frame_references=args.frame_references,
                             feature_cache_mode=args.feature_cache_mode)
        sid = sam.worker.issue_session_id()
        scope_a = sam.slot.current.scope
        opened = await sam.call(sid, "open", "open", 0, {"video": "alice"})
        assert opened["status"] == "ok", opened
        alice = refs["old"]["alice"]
        check_sam_reply(await sam.call(sid, "initial", "edit", 0, ALICE_INITIAL), [alice["edit_1_preview"]])
        expected = [alice["edit_1_preview"]]
        decode = Authority(INCARNATION, "llama", 1, 1, "decode")

        async def attempt_decode():
            try:
                result = await llama.decode(decode)
                assert result.reply["logit_sha256"] == llama_oracle and result.reply["seq_length"] == 513
                return result.reply
            except GpuReservationRejected as error:
                return error.response()

        retained = await attempt_decode()
        receipt["retained"] = retained
        if retained["status"] == "ok" and args.control in {"roomy", "bracket"}:
            result = retained
        else:
            if retained.get("code") != "RESOURCE_EXHAUSTED":
                raise AssertionError(f"retained decode expected a typed refusal: {retained}")
            assert llama.session.content_version == 1 and sam.scope(sid) == scope_a
            release = await sam.move(sid, 1, "release")
            assert release.released_bytes > 0 and sam.slot.placement() == "host"
            receipt["physical_release_bytes"] = release.released_bytes
            if args.control == "grant":
                shape = controller.begin_session_step("llama", "prefill", 512, 512, next_tokens=1,
                                                      next_kv_bytes=llama.next_bytes,
                                                      next_growth_bytes=llama.next_bytes)
                assert controller.commit_session_step(shape)
                controller.settle_reservations()
                grant = controller.guaranteed("llama")
                assert grant is not None
                try:
                    await sam.move(sid, 1, "restore")
                except GpuReservationRejected as error:
                    receipt["grant_refusal"] = error.response()
                else:
                    raise AssertionError("SAM restore was admitted across the issued Llama grant")
                assert controller.guaranteed("llama") == grant and sam.slot.placement() == "host"
            result = await attempt_decode()
            if result["status"] == "ok":
                if args.control == "interrupted":
                    action = await sam.move(sid, 1, "restore", interrupt=True)
                    assert action.reply == {"status": "interrupted"} and sam.slot.placement() == "host"
                    assert sam.worker._current_revision(sid, sam.worker.sessions[sid]) == 1
                if args.control == "grant":
                    controller.session_closed("llama")  # revoke the separate test grant before restore
                await sam.move(sid, 1, "restore")
                assert sam.slot.placement() == f"gpu:{scope_a}"
        receipt["decode"] = result

        if result["status"] == "ok":
            assert (await llama.decode(decode)).reply == result
            if args.control == "generations":
                variant = args.images / "changed.pt"
                assert sha256(variant.read_bytes()).hexdigest() == refs["checkpoints"][1]
                with host.reserve("sam-variant", "sam_load_staging", SAM_RESTORE_HOST):
                    scope_b = sam.slot.stage_slot_weights(torch.load(variant, map_location="cpu", weights_only=True)["model"])
                sam.slot.finish_preparation(scope_b, publish=True)
                bob = sam.worker.issue_session_id()
                opened = await sam.call(bob, "open-bob", "open", 0, {"video": "bob"})
                assert opened["status"] == "ok", opened
                assert sam.scope(bob) == scope_b != scope_a
                bob_ref = refs["new"]["bob"]["edit_1_preview"]
                check_sam_reply(await sam.call(bob, "initial-bob", "edit", 0, BOB_INITIAL), [bob_ref])
                expected.append(bob_ref)
                assert (await sam.move(bob, 1, "release")).released_bytes > 0
                await sam.move(sid, 1, "restore")
                assert (await sam.call(bob, "close-bob", "close", 1, {}))["status"] == "ok"
            corrected = await sam.call(sid, "correction", "edit", 1, ALICE_CORRECTION)
            assert corrected["revision"] == 2
            check_sam_reply(corrected, [alice["edit_2_preview"]])
            track_payload = {"start_frame": 0}
            tracked = await sam.call(sid, "track", "track", 2, track_payload)
            assert tracked["revision"] == 3
            track_refs = [alice[f"tracked_frame_{i}"] for i in range(2)]
            check_sam_reply(tracked, track_refs)
            expected.extend([alice["edit_2_preview"], *track_refs])
            assert llama.session.content_version == 2 and sam.scope(sid) == scope_a
            assert (await sam.call(sid, "close", "close", 3, {}))["status"] == "ok"
            assert (await sam.call(sid, "track", "track", 2, track_payload, replay=True)) == tracked
        else:
            assert result.get("code") == "RESOURCE_EXHAUSTED" and llama.session.content_version == 1
            assert (await sam.call(sid, "close", "close", 1, {}))["status"] == "ok"

        events = [json.loads(row) for row in hooks.log_path.read_text().splitlines()]
        receipt["sam_logits"] = [row["logit_sha256"] for row in events if row["event"] == "logits"]
        assert receipt["sam_logits"] == [ref["logit_sha256"] for ref in expected]
        for attempt in ("correction", "track"):
            assert sum(row["event"] == "commit" and row["attempt"] == attempt for row in events) == int(result["status"] == "ok")
        assert not sam.worker.manager.sessions and not sam.worker.locks and not sam.slot.status()["session_generations"]
        if sam.worker.frames is not None:
            assert not sam.worker.frames.store.inventory()
        if sam.worker.features is not None:
            assert not sam.worker.features.entries
        receipt["peak_allocated"] = torch.cuda.max_memory_allocated()
        receipt["peak_reserved"] = torch.cuda.max_memory_reserved()
        receipt["ooms"] = torch.cuda.memory_stats()["num_ooms"]
        assert not receipt["ooms"] and receipt["peak_reserved"] <= cap
        return receipt
    finally:
        if completion_cleanup_allowed():
            await llama.close()
            assert (await llama.manager.audit_resources())["total_sessions"] == 0
            assert not llama.manager.stats["kv_bytes_pinned"] and not pool.swapped_sessions
            if sam is not None:
                sam.worker.manager.close()
                assert sam.worker.store.stats()["receipt_entries"] == 0
                sam.worker.server._experimental_registered_dispatch = None
                del sam
            gc.collect()
            gc_snapshot = host.snapshot()
            record("teardown", host=gc_snapshot, pinned=pinned.snapshot(),
                   rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--control", choices=("bracket", "roomy", "interrupted", "generations", "grant"),
                        default="bracket")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--llama-oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-host-staging", action="store_true")
    parser.add_argument("--phased-sam", action="store_true")
    parser.add_argument("--yield-track", action="store_true")
    parser.add_argument("--yield-frame-features", action="store_true")
    parser.add_argument("--frame-references", action="store_true")
    parser.add_argument("--feature-cache-mode", choices=FEATURE_CACHE_MODES, default="inline")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".actions.jsonl").exists():
        parser.error("use a fresh evidence file")
    receipt = asyncio.run(qualify(args))
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
