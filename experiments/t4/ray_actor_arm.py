"""T4 Ray arm: the strongest competent actor, not a straw man.

`DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` established that a competent Ray
composition is the most dangerous baseline, so this actor is built to match
Djinn's semantics rather than to lose. It provides, deliberately:

  * the model retained server-side across independent client requests;
  * private activations retained server-side under explicit (session, object)
    identity, so a later request references them without egress;
  * generation/lease fencing, so a stale generation is refused;
  * idempotent request identity, so a retry reuses the first outcome;
  * ownership checks, so a foreign session is refused;
  * expiry and explicit cleanup;
  * reconnection from a *different client process*, by named actor lookup;
  * the same bf16 / eager / TF32 execution regime as the incumbent.

Its interface and accounting are frozen before any comparative performance is
examined, per protocol v2.1.
"""

from __future__ import annotations

import time
import uuid

import ray
import torch
import transformers
from torch.amp import autocast

MODEL_ID = "distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
DTYPE = torch.bfloat16
DEFAULT_TTL_S = 300.0


class OwnershipError(RuntimeError):
    pass


class StaleGenerationError(RuntimeError):
    pass


class StateNotFound(RuntimeError):
    pass


@ray.remote(num_gpus=1)
class InterventionActor:
    """Model-resident actor with explicit private-state lifecycle."""

    def __init__(self, model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
        torch.backends.cuda.matmul.allow_tf32 = True
        self.tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=DTYPE, attn_implementation="eager"
        ).eval().cuda()
        # state_id -> record
        self._state: dict[str, dict] = {}
        # session_id -> generation
        self._generation: dict[str, int] = {}
        # (session_id, request_id) -> result, for idempotent retry
        self._receipts: dict[tuple[str, str], dict] = {}

    # -- session lifecycle -------------------------------------------------
    def open_session(self, session_id: str) -> int:
        gen = self._generation.get(session_id, 0) + 1
        self._generation[session_id] = gen
        return gen

    def _check(self, session_id: str, generation: int) -> None:
        current = self._generation.get(session_id)
        if current is None:
            raise OwnershipError(f"unknown session {session_id!r}")
        if generation != current:
            raise StaleGenerationError(
                f"generation {generation} is stale; session {session_id!r} is at {current}"
            )

    def _expire(self) -> None:
        now = time.monotonic()
        for sid in [k for k, v in self._state.items() if v["expires_at"] < now]:
            del self._state[sid]

    # -- capture (request A) -----------------------------------------------
    def capture(self, session_id: str, generation: int, request_id: str,
                prompt_ids: list[int], layer: int, ttl_s: float = DEFAULT_TTL_S) -> dict:
        self._check(session_id, generation)
        self._expire()
        key = (session_id, request_id)
        if key in self._receipts:          # idempotent retry
            return dict(self._receipts[key], replayed=True)

        ids = torch.tensor([prompt_ids], dtype=torch.long).cuda()
        sink = {}
        mod = self.model.get_submodule(f"transformer.h.{layer}")
        h = mod.register_forward_hook(
            lambda _m, _i, o: sink.__setitem__("v", (o[0] if isinstance(o, tuple) else o).detach().clone()))
        with torch.no_grad(), autocast("cuda", dtype=DTYPE):
            logits = self.model(ids).logits
        h.remove()

        state_id = f"act-{uuid.uuid4().hex}"
        self._state[state_id] = {
            "tensor": sink["v"],                     # stays on the GPU, server-side
            "owner": session_id,
            "expires_at": time.monotonic() + ttl_s,
        }
        out = {"state_id": state_id, "shape": list(sink["v"].shape),
               "dtype": str(sink["v"].dtype), "top1": int(logits[0, -1].argmax()),
               "replayed": False}
        self._receipts[key] = out
        return out

    # -- patch (request B, adaptive) ---------------------------------------
    def patch(self, session_id: str, generation: int, request_id: str,
              prompt_ids: list[int], layer: int, state_id: str, position: int = -1) -> dict:
        self._check(session_id, generation)
        self._expire()
        key = (session_id, request_id)
        if key in self._receipts:
            return dict(self._receipts[key], replayed=True)

        rec = self._state.get(state_id)
        if rec is None:
            raise StateNotFound(f"no such state {state_id!r}")
        if rec["owner"] != session_id:
            raise OwnershipError(f"state {state_id!r} is not owned by {session_id!r}")

        act = rec["tensor"]                          # never left the worker
        ids = torch.tensor([prompt_ids], dtype=torch.long).cuda()
        mod = self.model.get_submodule(f"transformer.h.{layer}")

        def hook(_m, _i, o):
            t = (o[0] if isinstance(o, tuple) else o).clone()
            t[:, position, :] = act[:, position, :]
            return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t

        h = mod.register_forward_hook(hook)
        with torch.no_grad(), autocast("cuda", dtype=DTYPE):
            logits = self.model(ids).logits
        h.remove()
        out = {"top1": int(logits[0, -1].argmax()), "used_state": state_id, "replayed": False}
        self._receipts[key] = out
        return out

    # -- cleanup -----------------------------------------------------------
    def release(self, session_id: str, generation: int, state_id: str) -> bool:
        self._check(session_id, generation)
        rec = self._state.get(state_id)
        if rec is None:
            return False
        if rec["owner"] != session_id:
            raise OwnershipError(f"state {state_id!r} is not owned by {session_id!r}")
        del self._state[state_id]
        return True

    def close_session(self, session_id: str) -> int:
        n = len([k for k, v in self._state.items() if v["owner"] == session_id])
        for k in [k for k, v in self._state.items() if v["owner"] == session_id]:
            del self._state[k]
        self._generation.pop(session_id, None)
        return n

    def inventory(self) -> dict:
        self._expire()
        return {"states": len(self._state), "sessions": len(self._generation),
                "receipts": len(self._receipts)}
