"""Bounded Llama replay adapters; no runtime edits or generic transparency claim."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import time

import torch

from OSDI_Evaluation.resubmission_continuation.baseline import RetainedWorker, Checkpoint, tree_copy, tensors
from djinn.server.continuation_contract import SCHEMA, validate_handle
from djinn.server.continuation_executor import TensorMember


def fingerprint(scope):
    return hashlib.sha256(json.dumps(scope["model"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def observed_model(model):
    config = model.config
    return {"class": type(model).__name__, "architecture": config.model_type,
        "layers": len(model.model.layers), "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size, "vocab_size": config.vocab_size,
        "num_attention_heads": config.num_attention_heads, "num_key_value_heads": config.num_key_value_heads,
        "pretraining_tp": config.pretraining_tp, "attention": config._attn_implementation,
        "parameter_dtype": str(next(model.parameters()).dtype), "device": str(next(model.parameters()).device),
        "training_modules": sum(module.training for module in model.modules()),
        "revision": getattr(config, "_commit_hash", None)}


def observe(model, fn):
    """Actual calls, not a producer's requested execution-region descriptor."""
    visits = []
    modules = [(f"block:{index}", layer) for index, layer in enumerate(model.model.layers)]
    modules += [("final_norm", model.model.norm), ("lm_head", model.lm_head)]
    with ExitStack() as hooks:
        for name, module in modules:
            hooks.callback(module.register_forward_pre_hook(lambda _m, _a, name=name: visits.append(name)).remove)
        result = fn()
    return result, visits


def content_sha256(value):
    # Diagnostic copies are outside application-stage clocks, never attributed
    # to the retained worker's required execution or transfer work.
    data = value.detach().to("cpu").contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def _walk(value, path=""):
    if torch.is_tensor(value) or isinstance(value, TensorMember):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, path + "." + str(key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _walk(item, path + "." + str(index))
    elif value is not None and type(value) not in (str, int, float, bool):
        raise TypeError("unsupported observed context member")


def _member(name, tensor, *, owner, role, version, residency):
    return {"name": name, "paths": [name], "owner": owner, "role": role, "version": version,
        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
        "bytes": tensor.numel() * tensor.element_size(), "content_sha256": content_sha256(tensor),
        "device": str(tensor.device), "storage_id": str(tensor.untyped_storage()._cdata),
        "pinned": bool(tensor.is_pinned()), "residency": residency}


def snapshot_production(executor, owner):
    records, members = [], []
    for handle, record in sorted(executor._records.items(), key=lambda pair: pair[1].role):
        if record.owner != owner:
            continue
        records.append({"handle": handle, "owner": owner, "role": record.role,
            "cut": record.cut, "model_identity": record.fingerprint})
        known = {}
        for path, member in _walk(record.tree):
            if not isinstance(member, TensorMember):
                raise TypeError("production metadata unexpectedly owns a tensor")
            name = record.role + path
            if member.state_id in known:
                known[member.state_id]["paths"].append(name)
                continue
            entry = executor.store._entries[member.state_id]
            if entry.session_id != owner or entry.version != record.versions[member.state_id]:
                raise ValueError("production state ownership/version differs")
            value = entry.device_tensor if entry.device_tensor is not None else entry.host_tensor
            if value is None:
                raise ValueError("production member has no backing")
            item = _member(name, value, owner=owner, role=record.role,
                version=entry.version, residency=entry.residency.value)
            item.update(state_id=member.state_id, active_borrows=entry.active_borrows)
            known[member.state_id] = item
            members.append(item)
    return {"owner": owner, "epoch": None, "epoch_scope": "not_exercised_by_closed_capture_protocol",
        "records": records, "members": sorted(members, key=lambda row: row["name"]),
        "physical_scope": "cpu_structural_only", "store_stats": executor.store.stats()}


class RetainedLlama(RetainedWorker):
    """Competent immutable-state baseline for exactly this serialized history.

    Capture uses the independent retained implementation. Donors retain only
    the required last-token hidden value, not unused suffix context. Parking
    supports pinned authoritative host images; a restore can be reused across
    subsequent calls. Resume clones only the hidden working value and borrows
    immutable layer context. No extra diagnostic clone is necessary work.
    CPU qualification does not establish CUDA pinning or transfer performance.
    """
    def __init__(self, model, identity):
        super().__init__(model, identity)
        if self.kind != "llama":
            raise ValueError("named Llama comparator only")
        self.roles, self.host_images, self.parked = {}, {}, set()

    @torch.no_grad()
    def capture(self, owner, ids, cut, *, role="recipient", **extra):
        if role not in ("recipient", "donor"):
            raise ValueError("explicit recipient/donor role required")
        if role == "recipient":
            logits, handle = super().capture(owner, ids, cut, **extra)
        else:
            self._inputs(ids, extra)
            if type(cut) is not int or not 0 <= cut < len(self.blocks):
                raise ValueError("invalid donor cut")
            state = {}
            def capture(_module, _args, output):
                state["hidden"] = output[0][:, -1:, :].detach().clone()
            hook = self.blocks[cut].register_forward_hook(capture)
            try:
                logits = self.forward(ids, **extra)
            finally:
                hook.remove()
            if "hidden" not in state:
                raise ValueError("donor capture missing")
            state["context"] = {}
            handle = f"checkpoint-{self.next_handle}"
            self.next_handle += 1
            self.states[handle] = Checkpoint(owner, self.model_identity, cut, state)
        self.roles[handle] = role
        return logits, handle

    def _host_tree(self, value, memo=None):
        memo = {} if memo is None else memo
        if torch.is_tensor(value):
            if id(value) not in memo:
                host = torch.empty_like(value, device="cpu", pin_memory=self.device.type == "cuda")
                host.copy_(value, non_blocking=self.device.type == "cuda")
                memo[id(value)] = host
            return memo[id(value)]
        if isinstance(value, dict): return {k: self._host_tree(v, memo) for k, v in value.items()}
        if isinstance(value, (tuple, list)): return type(value)(self._host_tree(v, memo) for v in value)
        if value is None or type(value) in (str, int, bool, float): return value
        raise ValueError("unsupported retained context")

    @torch.no_grad()
    def park_owner(self, owner):
        handles = [h for h, record in self.states.items() if record.owner == owner]
        for handle in handles:
            record = self._get(owner, handle)
            if handle not in self.host_images:
                self.host_images[handle] = self._host_tree(record.state)
            if self.device.type == "cuda": torch.cuda.current_stream(self.device).synchronize()
            record.state = self.host_images[handle]
            self.parked.add(handle)
        return self.stats(owner)

    @torch.no_grad()
    def restore_owner(self, owner):
        for handle in list(self.parked):
            record = self.states[handle]
            if record.owner != owner: continue
            record = self._get(owner, handle)
            if handle not in self.host_images:
                raise ValueError("retained authoritative host backing missing")
            # One completed restore per parked checkpoint, then reuse the
            # immutable device context just as the retained-state contract allows.
            record.state = tree_copy(self.host_images[handle], self.device)
            if self.device.type == "cuda": torch.cuda.current_stream(self.device).synchronize()
            self.parked.remove(handle)
        return self.stats(owner)

    @torch.no_grad()
    def resume(self, owner, handle, *, update="identity", donor=None):
        checkpoint = self._get(owner, handle)
        if self.roles.get(handle) != "recipient" or handle in self.parked:
            raise ValueError("recipient must be restored before resume")
        if update not in ("identity", "donor_all_channels"):
            raise ValueError("unsupported retained update")
        hidden = checkpoint.state["hidden"].clone()
        if update != "identity":
            source = self._get(owner, donor)
            if (self.roles.get(donor) != "donor" or source.cut != checkpoint.cut or donor in self.parked
                    or tuple(source.state["hidden"].shape) != (hidden.shape[0], 1, hidden.shape[-1])):
                raise ValueError("retained donor identity/cut/shape differs")
            hidden[:, -1:, :].copy_(source.state["hidden"])
        elif donor is not None:
            raise ValueError("identity does not consume donor")
        for index in range(checkpoint.cut + 1, len(self.blocks)):
            args, kwargs = checkpoint.state["context"][index]
            if kwargs.get("use_cache") is not False:
                raise ValueError("retained context cache mode changed")
            hidden = self.blocks[index](hidden, *args, **kwargs)[0]
        return self.model.lm_head(self.model.model.norm(hidden)).float()

    def snapshot(self, owner):
        records, members = [], []
        for handle, record in sorted(self.states.items(), key=lambda pair: self.roles[pair[0]]):
            if record.owner != owner: continue
            role, known = self.roles[handle], {}
            records.append({"handle": handle, "owner": owner, "role": role,
                "cut": record.cut, "model_identity": record.model_identity})
            for path, value in _walk(record.state):
                name = role + path
                if id(value) in known:
                    known[id(value)]["paths"].append(name)
                    continue
                row = _member(name, value, owner=owner, role=role, version=None,
                    residency="parked" if handle in self.parked else "resident")
                known[id(value)] = row
                members.append(row)
        all_host, authoritative, authoritative_members, image_count = {}, {}, [], 0
        for value in self.owned_tensors(owner):
            if value.device.type == "cpu":
                all_host[str(value.untyped_storage()._cdata)] = value.untyped_storage().nbytes()
        for handle, tree in self.host_images.items():
            if self.states[handle].owner != owner: continue
            image_count += 1
            role, known = self.roles[handle], {}
            for path, value in _walk(tree):
                if value.device.type != "cpu":
                    raise ValueError("authoritative host image is not on the host")
                name = role + path
                if id(value) in known:
                    known[id(value)]["paths"].append(name)
                    continue
                row = _member(name, value, owner=owner, role=role, version=None,
                    residency="authoritative_host")
                known[id(value)] = row
                authoritative_members.append(row)
                key = str(value.untyped_storage()._cdata)
                authoritative[key] = {"storage_id": key, "bytes": value.untyped_storage().nbytes(),
                    "device": str(value.device), "pinned": bool(value.is_pinned())}
        return {"owner": owner, "epoch": None, "epoch_scope": "not_exercised_by_closed_capture_protocol",
            "records": records, "members": sorted(members, key=lambda row: row["name"]),
            "physical_scope": "cpu_structural_only", "immutable_host_images": image_count,
            "authoritative_host_storage": list(authoritative.values()),
            "authoritative_host_members": sorted(authoritative_members, key=lambda row: row["name"]),
            "all_owned_unique_host_bytes": sum(all_host.values()),
            "host_scope": "current_state_and_retained_authoritative_images; diagnostic copies excluded"}

    def owned_tensors(self, owner):
        for handle, record in self.states.items():
            if record.owner == owner:
                yield from tensors(record.state)
                if handle in self.host_images: yield from tensors(self.host_images[handle])

    def stats(self, owner):
        # These timed lifecycle receipts deliberately retain the inherited,
        # cheap current-state accounting. The diagnostic snapshot, outside
        # stage clocks, inventories separate authoritative images as well.
        result = super().stats(owner)
        result["accounting_scope"] = "current_state_only_excludes_separate_authoritative_host_images"
        return result

    def close(self, owner):
        handles = [h for h, record in self.states.items() if record.owner == owner]
        for handle in handles:
            self.roles.pop(handle, None)
            self.host_images.pop(handle, None)
            self.parked.discard(handle)
        return super().close(owner)


class DjinnTransport:
    """Normal client API seam; connection/worker qualification is not implicit."""
    def __init__(self, manager, model, scope, *, phase, close, observe):
        self.manager, self.model, self.scope = manager, model, scope
        self._phase, self._close, self.observe = phase, close, observe

    @classmethod
    async def connect(cls, scope, *, server_address, observe):
        import djinn
        import transformers
        from djinn.core.enhanced_model_manager import get_model_manager
        if torch.cuda.device_count() or torch.cuda.is_initialized():
            raise RuntimeError("public client must be GPU-free")
        if not scope["model"].get("revision") or not scope["model"].get("snapshot"):
            raise RuntimeError("actual model materialization is not qualified")
        result = await djinn.init_async(server_address=server_address, auto_connect=True, intercept_huggingface=True)
        if result.get("status") != "success": raise RuntimeError("Djinn initialization failed")
        ghost = transformers.AutoModelForCausalLM.from_pretrained(scope["model"]["model_id"],
            revision=scope["model"]["revision"], local_files_only=True)
        return cls(get_model_manager(), ghost, scope, phase=djinn.signal_phase_async,
            close=djinn.close_session_async, observe=observe)

    async def execute(self, owner, *, ids=None, **request):
        inputs = {}
        if ids is not None:
            inputs = {"input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([self.scope["inputs"]["attention_mask"]], dtype=torch.long),
                "position_ids": torch.tensor([self.scope["inputs"]["position_ids"]], dtype=torch.long)}
        result, metrics = await self.manager.execute_model(self.model, inputs,
            hints={"session_id": owner, "execution_phase": "generic",
                "continuation": {"schema": SCHEMA, **request}}, return_metrics=True)
        if not torch.is_tensor(result) or result.device.type != "cpu":
            raise RuntimeError("complete output must arrive at the CPU client")
        if metrics.get("session_id") != owner:
            raise ValueError("public response owner mismatch")
        return result, metrics

    async def phase(self, owner, phase):
        result = await self._phase(phase, session_id=owner)
        if result is not True and not (isinstance(result, dict) and result.get("status") == "success"):
            raise RuntimeError("phase refused")
        return result

    async def close(self, owner):
        result = await self._close(owner)
        if not isinstance(result, dict) or result.get("status") != "success" or result.get("session_id") != owner:
            raise ValueError("public close owner/status mismatch")
        return result
