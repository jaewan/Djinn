"""Share only operator-listed, deterministic clean openings on one worker placement."""
import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from weakref import WeakValueDictionary

import torch


@lru_cache(maxsize=1)
def allowlist(path):
    rows = json.loads(Path(path).read_text())["public_openings"]
    return {(row["model"], row["tokens"], row["sha256"]) for row in rows}


def match(path, request):
    inputs = request.get("inputs")
    step = request.get("_model_step_record")
    if (step is None or step.identity.base_version != 0 or request.get("_v1_hold") is None
            or request.get("_execution_phase") not in ("prefill","llm_prefill")
            or request.get("_logits_reduction") != "last_token" or set(inputs or {}) != {"input_ids"}
            or request.get("_session_prompt","delta") != "delta"
            or any(request.get(key) for key in ("_kv_probe","_activation_directives","_continuation",
                    "_capture_attempt","_stage","_state_handle","_generation_response","use_generate",
                    "_session_finalize","_stage_options"))):
        return None
    ids = inputs["input_ids"]
    if (type(ids) is not torch.Tensor or ids.device.type != "cpu" or ids.dtype != torch.int64
            or ids.ndim != 2 or ids.shape[0] != 1):
        return None
    name, length = request.get("fingerprint"), ids.shape[1]
    declared = allowlist(path)
    if not any((a,b) == (name,length) for a,b,_ in declared):
        return None
    digest = hashlib.sha256(ids.detach().contiguous().numpy().astype("<i8",copy=False).tobytes()).hexdigest()
    key = (name,length,digest)
    return key if key in declared else None


def execution_key(public_id, model, device):
    from transformers import __version__
    from transformers.models.llama.modeling_llama import LlamaForCausalLM
    from torch.nn.modules import module
    ident = getattr(model, "_djinn_placement_identity", None)
    if (type(model) is not LlamaForCausalLM or __version__ != "4.44.2" or device < 0 or not ident
            or not ident.get("content_digest") or not model.config.use_cache or model.training
            or module._global_forward_hooks or module._global_forward_pre_hooks):
        return None
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        return None
    # A reload, a registered weight generation, or an ordinary in-place update all miss.
    # Inference tensors without a version counter cannot supply this check.
    try:
        versions = tuple((id(p),p._version) for p in model.parameters())
    except RuntimeError:
        return None
    return (public_id, tuple(sorted(ident.items())), id(model), versions, device, str(model.dtype),
            model.config._attn_implementation, torch.get_float32_matmul_precision(),
            bool(torch.backends.cuda.matmul.allow_tf32), torch.are_deterministic_algorithms_enabled())


class ResidentOpening:
    """The index has weak references. Sessions and in-flight publications own this object."""
    def __init__(self, key, result, proof, length):
        from .state_publication import state_tensors
        from djinn.backend.runtime.host_memory import get_host_memory_budget
        self.key = key
        self.cache = result["past_key_values"]
        self.proof = proof
        self.logits = result["logits"]
        self.output_type = type(result)
        self.length = length
        self.owners = 0
        self.pending = 0
        self.split = False
        self.stores = {t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                       for t in state_tensors(self.cache)}
        self.size = sum(self.stores.values())
        self.host_charge = get_host_memory_budget().retain("public prefix", "opening_logits", [self.logits])

    def reply(self):
        from .hybrid_executor import ExecutionMetrics
        result = self.output_type(logits=self.logits,past_key_values=self.cache)
        metrics = ExecutionMetrics(0,0,0,0,0,1,True)
        metrics._state_completion_event = self.proof
        metrics._compact_original_sequence_length = self.length
        return result, metrics


class PublicPrefixIndex:
    def __init__(self):
        self.residents = WeakValueDictionary()
        self.locks = WeakValueDictionary()

    @asynccontextmanager
    async def opening(self, public_id):
        gate = self.locks.get(public_id)
        if gate is None:
            gate = self.locks[public_id] = asyncio.Lock()
        async with gate:
            yield


def parked_opening(session):
    if session.parked_opening is None:
        return None
    ticket, reference = session.parked_opening
    opening = reference() if ticket == session.park_ticket else None
    return opening if opening is not None and opening.owners else None


@asynccontextmanager
async def borrow_parked_opening(session):
    """Pin this exact park's original immutable image while another resident owns it."""
    opening = parked_opening(session)
    if opening is None:
        yield None
        return
    opening.pending += 1
    try:
        yield opening
    finally:
        opening.pending -= 1


def protect_opening(plan, hit, prefix_bytes, *, physical=False):
    """Keep enough growth for every resident to replace its shared prefix on the next append."""
    kw = plan.reservation_kwargs
    if not kw.get("require_next") or "next_turn" not in kw:
        return False
    transient,growth,kv_transient,tokens = kw["next_turn"]
    # Conservatively reserve the additional private image even if this owner
    # later proves to be the final owner. Actual CUDA free bytes drive admission.
    if physical:
        # A cold Llama opening has no incoming KV or writable append buffer.
        # Its private forecast already includes the new contiguous allocation
        # while the original prefix is live. Keeping the original after commit
        # changes the allocation's lifetime, not the forward's physical peak.
        # Only KV scratch may be reclassified; workspace is never discounted.
        converted = min(prefix_bytes, kv_transient)
        transient -= converted
        kv_transient -= converted
    kw["next_turn"] = (transient,growth+prefix_bytes,kv_transient,tokens)
    if hit:
        kw.update(required_bytes=0,persistent_bytes=0,durable_bytes=0)
    return True
