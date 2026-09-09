"""Named Llama/Mistral/Phi CPU preparation using real qualified seams.

There is no GPU launch API here. Native HF generate is independent of Djinn's
generation loop. CPU activation uses the unchanged competent HostImage/LRU,
but deliberately does not claim CUDA pinning, DMA or public-wire qualification.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import os
from pathlib import Path
import sys
import weakref

from OSDI_Evaluation.resubmission_replay.original_roster import protocol as p


def stack():
    import torch
    import transformers
    if torch.__version__ != p.PINNED_TORCH or transformers.__version__ != p.PINNED_TRANSFORMERS:
        raise RuntimeError("pinned Torch/Transformers environment required")
    return torch, transformers


def cpu_only():
    torch, transformers = stack()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not sys.dont_write_bytecode or torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation requires hidden CUDA and Python -B")
    torch.set_num_threads(1)
    return torch, transformers


def construct(key, *, tiny=True):
    if not tiny and any(name == "djinn" or name.startswith("djinn.") for name in sys.modules):
        raise RuntimeError("large meta construction requires a fresh pre-Djinn process")
    torch, transformers = cpu_only()
    values = p.config_values(key, tiny=tiny)
    kind = values.pop("model_type")
    cfg = transformers.AutoConfig.for_model(kind, **values)
    cfg._attn_implementation = "eager"
    if tiny:
        # Isolated RNG and explicit constructor dtype. Nonpersistent rotary
        # buffers retain their real HF dtypes; no model.half() fiction.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16)
    else:
        with torch.device("meta"):
            model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16)
        if any(value.device.type != "meta" for value in list(model.parameters()) + list(model.buffers())):
            raise RuntimeError("declared meta construction materialized real tensor backing")
    return model.eval().requires_grad_(False)


def inventory(model):
    """Concrete logical members + unique registered storage, no tensor values."""
    modules = dict(model.named_modules())
    storages, members = {}, []
    for kind, named in (("parameter", model.named_parameters(remove_duplicate=False)),
                        ("buffer", model.named_buffers(remove_duplicate=False))):
        for name, value in named:
            parent, _, leaf = name.rpartition(".")
            identity = (str(value.device), value.untyped_storage()._cdata)
            group = storages.setdefault(identity, {"group": len(storages),
                "bytes": value.untyped_storage().nbytes(), "kinds": set()})
            persistent = kind == "parameter" or leaf not in modules[parent]._non_persistent_buffers_set
            group["kinds"].add("weight" if persistent else "auxiliary")
            members.append({"name": name, "kind": kind, "persistent": persistent,
                "shape": list(value.shape), "stride": list(value.stride()), "dtype": str(value.dtype),
                "device": str(value.device), "logical_bytes": value.numel()*value.element_size(),
                "storage_group": group["group"], "storage_offset": value.storage_offset()})
    groups = [{"group": g["group"], "bytes": g["bytes"], "kinds": sorted(g["kinds"])} for g in storages.values()]
    return {"model_class": type(model).__name__, "model_type": model.config.model_type,
        "attention": model.config._attn_implementation, "training": model.training,
        "members": members, "storage_groups": groups,
        "unique_weight_bytes": sum(g["bytes"] for g in groups if "weight" in g["kinds"]),
        "unique_auxiliary_bytes": sum(g["bytes"] for g in groups if "weight" not in g["kinds"]),
        "unregistered_tensor_attributes_included": False}


def validate_inventory(key, observed, *, tiny=True):
    expected = p.parameter_shapes(key, tiny=tiny)
    parameters = {r["name"]: r for r in observed["members"] if r["kind"] == "parameter"}
    buffers = {r["name"]: r for r in observed["members"] if r["kind"] == "buffer"}
    if (observed["model_class"] != p.ROSTER[key]["class"] or observed["model_type"] != p.ROSTER[key]["model_type"]
            or observed["attention"] != "eager" or observed["training"] is not False):
        raise ValueError("actual architecture/attention/eval differs")
    if {k: v["shape"] for k,v in parameters.items()} != expected:
        raise ValueError("architecture parameter-name/shape inventory differs")
    if any(v["dtype"] != "torch.float16" or not v["persistent"] for v in parameters.values()):
        raise ValueError("explicit FP16 persistent parameter contract differs")
    if {k: v["shape"] for k,v in buffers.items()} != p.buffer_shapes(key, tiny=tiny):
        raise ValueError("architecture rotary-buffer inventory differs")
    if any(v["persistent"] for v in buffers.values()):
        raise ValueError("nonpersistent rotary buffer became charged as weight")
    if observed["unique_weight_bytes"] != p.geometry(key, tiny=tiny)["fp16_unique_parameter_bytes"]:
        raise ValueError("unique weight storage budget differs from independent geometry")
    if not tiny and any(v["device"] != "meta" for v in observed["members"]):
        raise ValueError("declared meta inventory contains materialized tensors")
    return observed


def cache_inventory(cache):
    if hasattr(cache, "to_legacy_cache"): cache = cache.to_legacy_cache()
    rows = []
    for layer, pair in enumerate(cache):
        if len(pair) != 2: raise ValueError("one K/V pair per decoder layer required")
        for side, value in enumerate(pair):
            rows.append({"layer": layer, "kind": "key" if side == 0 else "value",
                "shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
                "bytes": value.numel()*value.element_size()})
    return rows


def validate_cache(key, rows, tokens, *, tiny=True):
    c = p.config_values(key, tiny=tiny)
    expected_shape = [1, c["num_key_value_heads"], tokens, c["hidden_size"]//c["num_attention_heads"]]
    if len(rows) != 2*c["num_hidden_layers"]:
        raise ValueError("missing decoder cache entries")
    for index,row in enumerate(rows):
        if (row["layer"] != index//2 or row["kind"] != ("key" if index%2==0 else "value")
                or row["shape"] != expected_shape or row["dtype"] != "torch.float16"):
            raise ValueError("KV geometry/cache lifetime differs")
    return rows


def full_forward(model, vector):
    torch, _ = stack()
    ids = torch.tensor([vector], dtype=torch.long)
    calls = []
    hook = model.register_forward_pre_hook(lambda _m,_a,_k: calls.append(1), with_kwargs=True)
    try:
        with torch.no_grad():
            value = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                position_ids=torch.arange(len(vector)).reshape(1,-1), use_cache=True, return_dict=True)
        result = value.logits.detach().cpu().float().clone()
        cache = cache_inventory(value.past_key_values)
        refs = [weakref.ref(value.logits)]
        del value
        return result, {"actual_forward_count": len(calls), "cache": cache,
                        "returned_source_logits_refs_alive": sum(r() is not None for r in refs)}
    finally:
        hook.remove()


def native_generation(model, vector):
    """Ordinary HF generation; no Djinn call or mirrored greedy loop."""
    torch, transformers = stack()
    config = transformers.GenerationConfig.from_model_config(model.config)
    config.eos_token_id = None
    config.forced_eos_token_id = None
    config.forced_bos_token_id = None
    config.pad_token_id = 0
    config.do_sample = False
    config.num_beams = 1
    old = model.generation_config
    model.generation_config = config
    try:
        with torch.no_grad():
            value = model.generate(input_ids=torch.tensor([vector]), max_new_tokens=50,
                use_cache=True, do_sample=False, eos_token_id=None, return_dict_in_generate=True,
                output_logits=True)
        if value.sequences.shape[1] != len(vector)+50 or len(value.logits) != 50:
            raise ValueError("native reference did not execute actual G50")
        return value.sequences[:,len(vector):].detach().cpu().clone(), value.logits[-1].unsqueeze(1).detach().cpu().float().clone()
    finally:
        model.generation_config = old


def production_generation(model, vector):
    torch, _ = stack()
    from djinn.server.hybrid_executor import run_generation_loop
    calls = []
    hook = model.register_forward_pre_hook(lambda _m,_a,_k: calls.append(1), with_kwargs=True)
    try:
        value = run_generation_loop(model, {"input_ids": torch.tensor([vector])},
            {"max_new_tokens": 50, "do_sample": False, "stop_on_eos": False, "num_beams": 1})
        return value["generated_ids"].detach().cpu().clone(), value["logits"].detach().cpu().float().clone(), {
            "actual_forward_count": len(calls), "generated_token_count": value["generated_token_count"],
            "cached_generated_tokens": value["cached_generated_tokens"], "eos_position": value["eos_position"],
            "cache": cache_inventory(value["past_key_values"])}
    finally:
        hook.remove()


def compare_tensor(actual, expected):
    torch, _ = stack()
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.equal(actual, expected):
        raise ValueError("complete numerical oracle mismatch; no fitted tolerance")


def qualify_cpu(key):
    torch, _ = cpu_only()
    scope = p.tiny_scope()
    model = construct(key)
    row = {"model": key, "profile": "tiny_structural_cpu", "public_wire_qualified": False,
           "gpu_qualified": False, "actual_model_qualified": False,
           "inventory": validate_inventory(key, inventory(model))}
    inputs = scope["inputs"]
    forward, info = full_forward(model, inputs["forward_ids"])
    again, again_info = full_forward(model, inputs["forward_ids"])
    compare_tensor(forward, again)
    validate_cache(key, info["cache"], 128)
    if info["actual_forward_count"] != 1 or again_info["actual_forward_count"] != 1:
        raise ValueError("forward endpoint ran extra model calls")
    a_ids,a_logits = native_generation(model,inputs["generation_ids"])
    b_ids,b_logits = native_generation(model,inputs["generation_ids"])
    compare_tensor(a_ids,b_ids);compare_tensor(a_logits,b_logits)
    # This is a separately owned model; the native reference never calls the
    # production loop. Same process CPU qualification is not a GPU oracle run.
    subject = copy.deepcopy(model)
    c_ids,c_logits,details = production_generation(subject,inputs["generation_ids"])
    compare_tensor(c_ids,a_ids);compare_tensor(c_logits,a_logits)
    validate_cache(key,details["cache"],72)
    if details["actual_forward_count"] != 50 or details["generated_token_count"] != 50 or details["cached_generated_tokens"] != 49:
        raise ValueError("production loop count or pending-token contract differs")
    row.update(forward=info, generation=details, generated_ids=a_ids.reshape(-1).tolist(),
        logits_sha256=hashlib.sha256(memoryview(a_logits.numpy())).hexdigest(),
        forward_shape=list(forward.shape), generation_shape=list(a_logits.shape), qualified=True)
    del model, subject, forward, again, a_ids,a_logits,b_ids,b_logits,c_ids,c_logits
    gc.collect()
    return row


def lru_cpu_check():
    """Exercise the existing alias-preserving comparator across real families."""
    torch, _ = cpu_only()
    from OSDI_Evaluation.resubmission_replay.switching_compare.baseline import HostImage, RetainedLRU
    images = {k: HostImage(construct(k),pin=False) for k in p.KEYS}
    budget = sum(i.weight_bytes for i in images.values())-min(i.weight_bytes for i in images.values())
    lru = RetainedLRU(images,budget,device="cpu")
    rows=[]
    try:
        for index,key in enumerate(p.TRACE):
            row=lru.admit(key)
            observed=images[key].inventory()
            if not observed["resident"] or row["weight_d2h_bytes"] != 0:
                raise ValueError("retained policy violated immutable-copy contract")
            output,_=full_forward(images[key].model,p.ids(7))
            images[key].assert_host_unchanged()
            rows.append({"ordinal":index,"model":key,"hit":row["hit"],"evicted":row["evicted"],
                "resident_lru_order":row["resident_lru_order"],"resident_bytes":row["resident_bytes"],
                "output_shape":list(output.shape)})
            del output
    finally:
        lru.close()
    for image in images.values():
        image.assert_host_unchanged()
        if image.resident or image.device_bases:raise ValueError("activated copy survived LRU close")
    return {"weight_budget_bytes":budget,"rows":rows,"final_resident":list(lru.resident),
            "cuda_pin_qualified":False,"dma_measured":False,"memory_kind":"CPU copy semantics only"}
