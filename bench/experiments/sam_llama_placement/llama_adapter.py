"""The witness's eager Llama turn on the mixed device owner's loop."""

from contextlib import contextmanager
from time import monotonic

import torch

from djinn.server.completion_safe_launch import completion_cleanup_allowed
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, kv_seq_length
from djinn.server.session_manager import SessionManager
from djinn.server.state_publication import CompletedState, StateCompletion
from experiments.llama_phase_placement.qualify import MIB, TOKENS
from experiments.sam_llama_placement import kv_layout as layouts
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority


class LlamaAdapter:
    def __init__(self, model, owner, incarnation, *, workspace=768 * MIB, kv_layout="dense", device="cuda:0"):
        self.model, self.owner, self.incarnation = model, owner, incarnation
        self.workspace = workspace
        self.kv_layout, self.device = kv_layout, torch.device(device)
        self.seed_bytes = layouts.prefix_bytes(kv_layout)
        self.sid, self.epoch = "llama", 1
        self.leases = SessionManager(vmu=None, heartbeat_timeout_secs=None)
        self.manager = KVSessionManager()
        self.session = None
        self.reply = None
        self.next_token = torch.tensor([[931]], dtype=torch.long)
        self.tokens = torch.arange(TOKENS, dtype=torch.long).unsqueeze(0) + 1024

    def placement(self):
        return "gpu" if self.session is not None and self.session.kv_cache is not None else "absent"

    async def _turn(self, authority, tokens, previous, slot=None):
        hold = self.leases.admit_request(self.sid, authority.epoch, authority.attempt,
                                         monotonic() + 300, uses_vmu_arena=False)
        try:
            self.leases.grant_request_started(hold)

            @contextmanager
            def guard():
                with self.leases.request_publication_guard(hold):
                    yield

            guard.lease, guard.manager = hold.lease, self.leases
            identity = await self.manager.capture_publication_identity(self.sid, publication_guard=guard)
            if identity.version != authority.version:
                raise RuntimeError("Llama version changed before launch")

            @torch.no_grad()
            def launch():
                inputs = tokens.to(self.device)
                if previous is None:
                    cache, digest = layouts.prefill(self.model, inputs, self.kv_layout, native=False), None
                else:
                    cache, digest = layouts.decode(self.model, inputs, previous, slot)
                event = None
                if self.device.type == "cuda":
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(self.device))
                return cache, digest, event

            cache, digest, event = await self.owner.fence(launch, self.device)
            completion = StateCompletion.cpu() if event is None else StateCompletion.from_event(event, self.device)
            state = CompletedState.capture(identity, cache, owner=self, store_owned=True, completion=completion)
            await self.manager.update_kv(self.sid, cache, publication_guard=guard,
                                         expected_identity=identity, completed_state=state)
            return digest
        finally:
            if completion_cleanup_allowed():
                self.leases.release_request_hold(hold)

    async def seed(self):
        self.leases.create_session(session_id=self.sid, uses_vmu_arena=False)
        self.leases.accept_epoch(self.sid, self.epoch)
        guard = self.leases.capture_request_publication_guard(self.sid)
        gpu_id = -1 if self.device.type == "cpu" else self.device.index or 0
        self.session = await self.manager.get_or_create(self.sid, gpu_id, publication_guard=guard)
        identity = Authority(self.incarnation, self.sid, self.epoch, 0, "prefill")

        async def validate():
            if self.session.content_version != 0:
                raise RuntimeError("Llama prefix already published")

        async def execute():
            await self._turn(identity, self.tokens, None)
            if kv_seq_length(self.session.kv_cache) != TOKENS or self.session.bytes_used != self.seed_bytes:
                raise RuntimeError("unexpected Llama prefix shape")
            return ActionResult(published_version=1)

        return await self.owner.run(Action("prefill", identity, validate, execute, self.placement,
                                           workspace=layouts.prefill_workspace(self.kv_layout), growth=self.seed_bytes))

    @property
    def next_bytes(self):
        return layouts.destination_bytes(self.session)

    async def decode(self, authority):
        reservation = layouts.DecodeReservation(self.session)

        def is_replay():
            return self.reply is not None and self.reply[0] == authority

        async def validate():
            lease = self.leases.capture_request_publication_guard(self.sid)
            if ((authority.incarnation, authority.session, authority.epoch, authority.version)
                    != (self.incarnation, self.sid, lease.epoch, 1)):
                raise RuntimeError("Llama decode authority is stale")
            if is_replay():
                return
            if (self.session.content_version != authority.version
                    or kv_seq_length(self.session.kv_cache) != TOKENS):
                raise RuntimeError("Llama decode base version is stale")

        async def execute():
            if is_replay():
                return ActionResult(self.reply[1].copy())
            digest = await self._turn(authority, self.next_token, self.session.kv_cache, reservation.take())
            response = {"status": "ok", "logit_sha256": digest, "revision": 2,
                        "seq_length": kv_seq_length(self.session.kv_cache)}
            self.reply = (authority, response)
            return ActionResult(response.copy(), published_version=2)

        action = Action("decode", authority, validate, execute, self.placement, workspace=self.workspace,
                        growth=reservation, step_shape=(0, 1), host=MIB, is_replay=is_replay)
        return await layouts.run_decode(self.owner, action)

    async def close(self):
        await self.manager.close_session(self.sid)
        self.leases.kill_session(self.sid)
        self.leases.close()
        self.session = None
