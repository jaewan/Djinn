"""The witness's eager Llama turn on the mixed device owner's loop."""

from contextlib import contextmanager
from time import monotonic

import torch
from transformers import DynamicCache

from djinn.server.completion_safe_launch import completion_cleanup_allowed, run_completion_safe
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, kv_seq_length
from djinn.server.session_manager import SessionManager
from djinn.server.state_publication import CompletedState, StateCompletion
from experiments.llama_phase_placement.qualify import MIB, TOKENS, logits_digest, step
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority


class LlamaAdapter:
    def __init__(self, model, owner, incarnation, *, workspace=768 * MIB):
        self.model, self.owner, self.incarnation = model, owner, incarnation
        self.workspace = workspace
        self.sid, self.epoch = "llama", 1
        self.leases = SessionManager(vmu=None, heartbeat_timeout_secs=None)
        self.manager = KVSessionManager()
        self.session = None
        self.reply = None
        self.next_token = torch.tensor([[931]], dtype=torch.long)
        self.tokens = torch.arange(TOKENS, dtype=torch.long).unsqueeze(0) + 1024

    def placement(self):
        return "gpu" if self.session is not None and self.session.kv_cache is not None else "absent"

    async def _turn(self, authority, tokens, previous):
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
                if previous is None:
                    # Prefill is untimed setup. The decoder body produces the
                    # same KV without allocating unused 512-token vocabulary logits.
                    result = self.model.model(input_ids=tokens.cuda(), past_key_values=DynamicCache(),
                                              use_cache=True, return_dict=True)
                    digest = None
                else:
                    result = step(self.model, tokens, previous)
                    digest = logits_digest(result.logits[:, -1])
                event = torch.cuda.Event()
                event.record()
                return result.past_key_values, digest, event

            cache, digest, event = await run_completion_safe(launch, torch.cuda.synchronize,
                                                              cuda_device="cuda:0")
            state = CompletedState.capture(identity, cache, owner=self, store_owned=True,
                                           completion=StateCompletion.from_event(event, "cuda:0"))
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
        self.session = await self.manager.get_or_create(self.sid, 0, publication_guard=guard)
        # The frozen model and sequence have a 64 MiB FP16 prefix.
        identity = Authority(self.incarnation, self.sid, self.epoch, 0, "prefill")

        async def validate():
            if self.session.content_version != 0:
                raise RuntimeError("Llama prefix already published")

        async def execute():
            await self._turn(identity, self.tokens, None)
            if kv_seq_length(self.session.kv_cache) != TOKENS or self.session.bytes_used != 64 * MIB:
                raise RuntimeError("unexpected Llama prefix shape")
            return ActionResult(published_version=1)

        return await self.owner.run(Action("prefill", identity, validate, execute, self.placement,
                                           workspace=384 * MIB, growth=64 * MIB))

    @property
    def next_bytes(self):
        return self.session.bytes_used + self.session.bytes_used // TOKENS

    async def decode(self, authority):
        async def validate():
            lease = self.leases.capture_request_publication_guard(self.sid)
            if ((authority.incarnation, authority.session, authority.epoch, authority.version)
                    != (self.incarnation, self.sid, lease.epoch, 1)):
                raise RuntimeError("Llama decode authority is stale")
            if self.reply is not None and self.reply[0] == authority:
                return
            if (self.session.content_version != authority.version
                    or kv_seq_length(self.session.kv_cache) != TOKENS):
                raise RuntimeError("Llama decode base version is stale")

        async def execute():
            if self.reply is not None:
                return ActionResult(self.reply[1])
            digest = await self._turn(authority, self.next_token, self.session.kv_cache)
            response = {"status": "ok", "logit_sha256": digest, "revision": 2,
                        "seq_length": kv_seq_length(self.session.kv_cache)}
            self.reply = (authority, response)
            return ActionResult(response, published_version=2)

        replay = self.reply is not None and self.reply[0] == authority
        return await self.owner.run(Action("decode", authority, validate, execute, self.placement,
                                           workspace=0 if replay else self.workspace,
                                           growth=0 if replay else self.next_bytes, step_shape=(0, 1),
                                           host=0 if replay else MIB))

    async def close(self):
        await self.manager.close_session(self.sid)
        self.leases.kill_session(self.sid)
        self.leases.close()
        self.session = None
