"""Matched native snapshots and eager KV with the same admission and client ABI."""

from dataclasses import replace
import json
from types import SimpleNamespace
from time import thread_time_ns
import weakref

import torch

from djinn.server.completion_safe_launch import (
    completion_cleanup_allowed, mark_gpu_completion_unknown, run_completion_safe,
)
from djinn.server.owned_thread import run_owned_thread
from experiments.llama_phase_placement.qualify import MIB, TOKENS
from experiments.sam_llama_placement import kv_layout as layouts
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority
from experiments.sam_llama_placement.qualify import (
    CHECKPOINT, INCARNATION, SAM_RESTORE_GPU, SAM_RESTORE_HOST, SamAdapter, load_sam,
)
from experiments.sam_llama_placement.sam_slot import EvictableSamSlot
from model_positions import project_cached_positions
from native_worker import NativeWorker, _error, _move_backings
from terminal_replay import TerminalReplay


class NativeStudyWorker(NativeWorker):
    def __init__(self, *args, host, **kwargs):
        super().__init__(*args, **kwargs)
        self._host = host
        self._snapshots = host.quota_account("native-sam", "native_cpu_snapshots")
        self._replies = TerminalReplay(256 * MIB, 4096, 60, host_budget=host)
        self._ticket = None
        self._pending_receipt = None
        self.private_resident_snapshot = False
        self.private_snapshot_bytes = 0

    def _fence_publication(self):
        try:
            torch.cuda.synchronize(self.device)
        except BaseException as error:
            mark_gpu_completion_unknown(error, owners=(self,))

    def _stage(self, state):
        observe = getattr(self.hooks, "staging_time", None)
        started = thread_time_ns() if observe else 0
        if self.private_resident_snapshot:
            staged, moved = _move_backings(state, lambda tensor: tensor.device)
            self.private_snapshot_bytes += moved
            self.hooks.event("copy", {"stage": "same_device_private_snapshot", "bytes": moved})
        else:
            staged = super()._stage(state)
        if observe:
            observe(thread_time_ns() - started)
        return staged

    def _publish_mutation(self, session, snapshot, receipt):
        self._replies.commit(self._ticket, receipt.response_json.encode())
        weakref.finalize(receipt, self._pending_receipt.release)
        self._pending_receipt = None
        super()._publish_mutation(session, snapshot, receipt)

    def _mutate(self, session, snapshot, request):
        state = snapshot.state
        pixels = state["video_height"] * state["video_width"]
        charge = (1 if request["op"] == "edit" else state["num_frames"]) * (4 * ((pixels + 2) // 3)) + 4096
        # The native serving receipt and the expiring terminal replay can
        # have different lifetimes.
        ticket = self._replies.reserve(
            (request["session_id"], request["session_epoch"], request["attempt"]),
            (request["op"], request["base_revision"], request["payload_digest"]), charge)
        if ticket is None:
            return _error("terminal_reply_budget_exhausted", "native replay quota is full")
        self._ticket = ticket
        try:
            self._pending_receipt = self._host.reserve("native-sam", "native_live_replies", charge)
            return super()._mutate(session, snapshot, request)
        finally:
            if completion_cleanup_allowed():
                self._replies.abort(ticket)
                if self._pending_receipt is not None:
                    self._pending_receipt.release()
                self._ticket = self._pending_receipt = None

    def _handle(self, request, *, replay_only=False):
        session = self.sessions.get(request.get("session_id"))
        if (session and session.snapshot.closed and request.get("op") in {"edit", "track"}
                and request.get("worker_incarnation") == self.incarnation
                and request.get("session_epoch") == session.epoch and not self._validate_envelope(request)):
            ticket = self._replies.lookup((request["session_id"], session.epoch, request["attempt"]))
            if ticket:
                if ticket.binding != (request["op"], request["base_revision"], request["payload_digest"]):
                    return _error("attempt_conflict", "native attempt identity changed")
                reply = json.loads(ticket.reply)
                self.hooks.event("replay", {"revision": reply["revision"], "terminal": True})
                return reply
        return super()._handle(request, replay_only=replay_only)

    def _host_copy(self, raw):
        size = raw.numel()
        self._snapshots.reserve(size)
        try:
            value = raw.to("cpu", copy=True)
            weakref.finalize(value.untyped_storage(), self._snapshots.release, size)
            return value
        except BaseException:
            self._snapshots.release(size)
            raise

    @torch.inference_mode()
    def park_for_eviction(self, sid):
        session = self.sessions[sid]
        with session.execution_lock, session.authority_lock:
            snapshot = session.snapshot
            self._fence_publication()
            positions = self.generations.get(sid, session.scope).positions
            state = project_cached_positions(snapshot.state, positions, restore=False)
            host_devices = {}
            parked, moved = _move_backings(state, lambda t: "cpu" if t.is_cuda else None,
                                            host_devices, host_copy=self._host_copy)
            self._fence_publication()
            session.snapshot = replace(snapshot, state=parked)
            session.parked_devices = host_devices
            return moved

    @torch.inference_mode()
    def restore_after_eviction(self, sid):
        session = self.sessions[sid]
        with session.execution_lock, session.authority_lock:
            snapshot = session.snapshot
            devices = session.parked_devices
            state, _ = _move_backings(snapshot.state, lambda t: devices.get(t.untyped_storage()._cdata))
            positions = self.generations.get(sid, session.scope).positions
            state = project_cached_positions(state, positions, restore=True)
            self._fence_publication()
            session.snapshot = replace(snapshot, state=state)
            session.parked_devices = None


class NativeSamAdapter(SamAdapter):
    phased_sam = False

    def __init__(self, owner, host, pinned, inputs, hooks, *, incarnation=INCARNATION):
        self.owner, self.hooks = owner, hooks
        predictor, positions = load_sam(CHECKPOINT)
        self.worker = NativeStudyWorker(
            predictor, {"alice": str(inputs / "alice")}, incarnation=incarnation, reply_budget=32 * MIB,
            hooks=hooks, device="cuda:0", offload_video_to_cpu=False, offload_state_to_cpu=False,
            positions=positions, host=host,
            generation_factory=lambda p, pos, d: EvictableSamSlot(
                p, pos, d, host=host, pinned=pinned, factory=lambda: load_sam(None)),
        )
        self.slot = self.worker.generations
        self.parked_bytes = 0

    def issue_session_id(self):
        if self.worker.sessions:
            raise RuntimeError("native study worker already issued its session")
        return "1"

    def scope(self, sid):
        return self.worker.sessions[sid].scope

    def live_revision(self, sid):
        session = self.worker.sessions.get(sid)
        if session is not None and not session.snapshot.closed:
            return session.snapshot.revision
        return None

    async def _validate_session(self, sid, revision, scope):
        session = self.worker.sessions[sid]
        with session.authority_lock:
            if session.snapshot.closed or session.epoch != 1 or session.scope != scope or session.snapshot.revision != revision:
                raise RuntimeError("native SAM placement authority changed")
        self.slot.get(sid, scope, activate=False)

    async def _dispatch(self, envelope, *, replay_only=False):
        if replay_only:
            reply, cancellation = await run_owned_thread(self.worker.handle, envelope, replay_only=True)
            if cancellation is not None:
                raise cancellation
            return reply
        return await run_completion_safe(lambda: self.worker.handle(envelope), torch.cuda.synchronize,
                                          cuda_device="cuda:0")

    def _is_issued(self, sid):
        return sid == "1" and not self.worker.sessions

    def restore_demand(self):
        return (0 if self.placement() == "partial-snapshot" else SAM_RESTORE_GPU) + self.parked_bytes

    def placement(self):
        physical = self.slot.placement()
        if physical.startswith("gpu:") and self.parked_bytes:
            return "partial-snapshot"
        return physical

    async def move(self, sid, revision, op, *, interrupt=False):
        if op not in {"release", "restore"}:
            raise ValueError(f"unsupported SAM placement action {op!r}")
        if interrupt:
            raise ValueError("native interrupted restore is outside the matched timing workload")
        scope = self.scope(sid)
        identity = Authority(self.worker.incarnation, sid, 1, revision, op)

        async def validate():
            await self._validate_session(sid, revision, scope)

        def release():
            before = torch.cuda.memory_allocated()
            self.parked_bytes = self.worker.park_for_eviction(sid)
            self.slot.evict()
            return before - torch.cuda.memory_allocated() if self.slot.placement() == "host" else 0

        def restore():
            if self.placement() != "partial-snapshot":
                self.slot.restore(sid, scope)
            self.worker.restore_after_eviction(sid)
            self.parked_bytes = 0

        async def execute():
            result = await run_completion_safe(release if op == "release" else restore,
                                               torch.cuda.synchronize, cuda_device="cuda:0")
            return ActionResult(released_bytes=result or 0)

        return await self.owner.run(Action("sam_" + op, identity, validate, execute, self.placement,
                                           growth=self.restore_demand() if op == "restore" else 0,
                                           host=SAM_RESTORE_HOST if op == "restore" else 0,
                                           protects_all_grants=True))


class NativeLlamaAdapter:
    def __init__(self, model, owner, *, workspace=768 * MIB, incarnation=INCARNATION,
                 kv_layout="dense", device="cuda:0"):
        self.model, self.owner, self.workspace = model, owner, workspace
        self.kv_layout, self.device = kv_layout, torch.device(device)
        self.seed_bytes = layouts.prefix_bytes(kv_layout)
        self.incarnation = incarnation
        self.session = SimpleNamespace(kv_cache=None, content_version=0, epoch=1)
        self.tokens = torch.arange(TOKENS, dtype=torch.long).unsqueeze(0) + 1024
        self.next_token = torch.tensor([[931]], dtype=torch.long)
        self.reply = None

    def placement(self):
        return "gpu" if self.session.kv_cache is not None else "absent"

    @property
    def next_bytes(self):
        return layouts.destination_bytes(self.session)

    async def seed(self):
        return await self._run(Authority(self.incarnation, "llama", 1, 0, "prefill"), prefill=True)

    async def decode(self, authority):
        return await self._run(authority, prefill=False)

    async def _run(self, authority, *, prefill):
        session = self.session
        reservation = layouts.DecodeReservation(session)

        def is_replay():
            return not prefill and self.reply is not None and self.reply[0] == authority

        async def validate():
            if (authority.incarnation != self.incarnation or authority.session != "llama" or session is not self.session
                    or authority.epoch != session.epoch
                    or (not is_replay() and authority.version != session.content_version)):
                raise RuntimeError("native Llama authority changed")

        @torch.no_grad()
        def launch(slot):
            if prefill:
                return layouts.prefill(self.model, self.tokens.to(self.device), self.kv_layout, native=True), None
            return layouts.decode(self.model, self.next_token.to(self.device), session.kv_cache, slot)

        async def execute():
            if is_replay():
                return ActionResult(self.reply[1].copy())
            slot = None if prefill else reservation.take()
            cuda_device = self.device if self.device.type == "cuda" else None
            def synchronize():
                if cuda_device is not None:
                    torch.cuda.synchronize(cuda_device)
            cache, digest = await run_completion_safe(lambda: launch(slot), synchronize, cuda_device=cuda_device)
            await validate()
            session.kv_cache = cache
            session.content_version += 1
            if prefill:
                return ActionResult(published_version=1)
            reply = {"status": "ok", "logit_sha256": digest, "revision": 2,
                     "seq_length": cache.get_seq_length()}
            self.reply = (authority, reply)
            return ActionResult(reply.copy(), published_version=2)

        action = Action("prefill" if prefill else "decode", authority, validate, execute, self.placement,
                        workspace=layouts.prefill_workspace(self.kv_layout) if prefill else self.workspace,
                        growth=self.seed_bytes if prefill else reservation, host=0 if prefill else MIB,
                        step_shape=None if prefill else (0, 1), is_replay=is_replay)
        return await self.owner.run(action) if prefill else await layouts.run_decode(self.owner, action)

    async def close(self):
        self.session.kv_cache = None
