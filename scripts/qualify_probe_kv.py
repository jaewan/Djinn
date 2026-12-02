r"""Qualify Djinn's layer-local probe KV on a single device and a local Llama checkpoint.

From the checkout, using its server Python environment:

  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m scripts.qualify_probe_kv --tiny --device cpu --pairs 2
  CUDA_VISIBLE_DEVICES=0 python -m scripts.qualify_probe_kv --model /path/to/llama3-8b --device cuda \
    --prefix-tokens 7168 --suffix-tokens 5 --dtype float16 --pairs 4 --output a40-probe.json

Use the same checkpoint, dtype, arguments and seed on an H100; choose a distinct output file.
The default compact geometry uses the notebook worker's last-position head and returns the
complete last-token vocabulary vector. Use --geometry full to qualify every suffix position.
Stock and scratch are compared bitwise only within the selected geometry. The timed region
includes cache preparation, the guarded suffix forward, the head, and producing host logits.
The prefix, donor revision and model are resident. CUDA samples use warmed kernels and an
empty allocator cache. Setup, verification, admission, VMU scheduling and RPC are outside scope.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server import activation_hooks, hybrid_executor, probe_kv, server
from djinn.server.persistent_state_store import PersistentStateStore


def hash_tensors(items):
    """Hash tensor metadata and logical bytes, holding at most one host tensor copy."""
    digest = hashlib.sha256()
    for name, tensor in items:
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(header + b"\n")
        cpu = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(cpu.numpy()))
        del cpu
    return digest.hexdigest()


def prefix_digest(prefix):
    return hash_tensors((f"{i}/{kind}", t) for i, pair in enumerate(prefix)
                        for kind, t in zip(("key", "value"), pair))


def load_model(a, dtype):
    if a.tiny:
        config = LlamaConfig(vocab_size=127, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=max(256, a.prefix_tokens + a.suffix_tokens),
                             attn_implementation=a.attention)
        return LlamaForCausalLM(config).to(dtype=dtype).eval()
    if not a.model.is_dir():
        raise ValueError("--model must be an existing local Hugging Face checkpoint directory")
    config = AutoConfig.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    if type(config) is not LlamaConfig or getattr(config, "quantization_config", None):
        raise ValueError("qualification requires a floating-point Hugging Face Llama checkpoint")
    if a.prefix_tokens + a.suffix_tokens > config.max_position_embeddings:
        raise ValueError("prefix and suffix exceed this checkpoint's configured context length")
    return LlamaForCausalLM.from_pretrained(a.model, config=config, local_files_only=True,
                                            torch_dtype=dtype, attn_implementation=a.attention).eval()


def arm_cache(arm, model, prefix, length, device):
    if arm == "stock":
        return DynamicCache.from_legacy_cache(prefix)
    cache = probe_kv.prepare_probe_kv(model, prefix, length, device=device)
    if not isinstance(cache, probe_kv.ProbeKV):
        raise ValueError("ineligible checkpoint, hooks, device or cache layout; scratch path did not activate")
    return cache


def capture(model, prefix, ids, declaration, expected, store):
    directives = {"capture": [dict(declaration, expected_version=expected)]}
    with activation_hooks.ActivationSession(model, directives, store=store) as hooks:
        model.model(ids, past_key_values=DynamicCache.from_legacy_cache(prefix), use_cache=True)
    if [r["version"] for r in hooks.captures] != [expected + 1]:
        raise RuntimeError("capture did not publish the requested revision")


def measure(arm, model, prefix, suffix, directives, store, device, geometry):
    cuda = device.type == "cuda"
    compact = geometry == "compact"
    allocated = reserved = None
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    cache = arm_cache(arm, model, prefix, suffix.shape[1], device)
    inputs = dict(input_ids=suffix, past_key_values=cache, use_cache=True, return_dict=True)
    with activation_hooks.ActivationSession(model, directives, store=store) as hooks:
        head_hook, head_length = hybrid_executor._last_position_head(model, inputs, compact, directives)
        try:
            result = model(**inputs)
        finally:
            if head_hook is not None:
                head_hook.remove()
    # The worker's native tensor operations are independent of the VMU and transport.
    executor = hybrid_executor.HybridExecutor
    selected = (executor._compact_logits_candidate(result, single_row=head_length is not None)
                if compact else None)
    host = executor._materialize_to_cpu(None, result, compact_logits=selected)
    if cuda:
        torch.cuda.synchronize(device)
    worker = server.DjinnServer
    payload = worker._sanitize_result_payload(None, host)
    descriptor = worker._describe_result_payload(None, host, payload)
    logits, descriptor = worker._apply_logits_reduction(
        None, payload, descriptor, "last_token" if compact else "full")
    elapsed = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated(device) if cuda else None
    peak_reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    if directives:
        patch = directives["patch"][0]
        if hooks.reads != [{"state_id": patch["state_id"], "version": patch["expected_version"]}]:
            raise RuntimeError(f"wrong activation read receipt: {hooks.reads}")
    if arm == "scratch" and cache.next_layer != len(prefix):
        raise RuntimeError("scratch did not serve every decoder layer")
    projected_positions = int(result.logits.shape[1])
    expected_positions = 1 if compact else suffix.shape[1]
    if (projected_positions != expected_positions or logits.device.type != "cpu"
            or tuple(logits.shape) != (suffix.shape[0], expected_positions, model.config.vocab_size)):
        raise RuntimeError(f"unexpected {geometry} geometry: head={result.logits.shape}, host={logits.shape}")
    if compact and (descriptor.get("payload_reduction") != "last_token" or
                    (suffix.shape[1] > 1 and (head_length != suffix.shape[1] or selected is None))):
        raise RuntimeError("the notebook worker's last-position head or compact output path did not activate")
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite model logits")
    return dict(arm=arm, elapsed_ms=elapsed * 1000, allocated_before_bytes=allocated,
                reserved_before_bytes=reserved, peak_allocated_bytes=peak_allocated,
                peak_reserved_bytes=peak_reserved,
                incremental_peak_allocated_bytes=peak_allocated - allocated if cuda else None,
                incremental_peak_reserved_bytes=peak_reserved - reserved if cuda else None,
                projected_positions=projected_positions, logits_shape=list(logits.shape), logits_dtype=str(logits.dtype),
                logits_sha256=hash_tensors([("logits", logits)]), read_receipts=hooks.reads)


@torch.inference_mode()
def qualify(a):
    if transformers.__version__ != "4.44.2":
        raise ValueError(f"requires transformers 4.44.2; found {transformers.__version__}")
    device = torch.device(a.device)
    if (a.geometry == "compact" and (os.environ.get("DJINN_COMPACT_LAST_LOGITS", "1") != "1"
            or (a.suffix_tokens > 1 and not hybrid_executor.last_position_head_enabled()))):
        raise ValueError("compact geometry requires the worker's DJINN_COMPACT_LAST_LOGITS and "
                         "DJINN_LAST_POSITION_HEAD defaults; unset overrides or select --geometry full")
    if device.type not in ("cuda", "cpu"):
        raise ValueError("--device must be cpu or cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested and no CUDA device is visible")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    dtype = getattr(torch, a.dtype or ("float16" if device.type == "cuda" else "float32"))
    torch.manual_seed(a.seed)
    model = load_model(a, dtype)
    weights = hash_tensors(model.state_dict().items())
    model.to(device)
    length = a.prefix_tokens + a.suffix_tokens
    ids = torch.randint(model.config.vocab_size, (1, length), generator=torch.Generator().manual_seed(a.seed))
    prefix_ids, suffix = ids[:, :a.prefix_tokens].to(device), ids[:, a.prefix_tokens:].to(device)
    donor = suffix.clone()
    donor[:, -1] = (donor[:, -1] + 1) % model.config.vocab_size
    prefix = model.model(prefix_ids, use_cache=True, return_dict=True).past_key_values
    if isinstance(prefix, DynamicCache):
        prefix = prefix.to_legacy_cache()
    prefix_hash = prefix_digest(prefix)
    arm_cache("scratch", model, prefix, a.suffix_tokens, device)
    block = len(prefix) // 2
    declaration = dict(session_id="qualification", state_id="donor", module=f"model.layers.{block}",
                       positions=[-1])
    store = PersistentStateStore(device=device)
    clean = measure("stock", model, prefix, suffix, None, store, device, a.geometry)["logits_sha256"]
    capture(model, prefix, suffix, declaration, -1, store)
    identity = {"patch": [dict(declaration, expected_version=0)]}
    if measure("stock", model, prefix, suffix, identity, store, device, a.geometry)["logits_sha256"] != clean:
        raise RuntimeError("patching the original revision did not reproduce the clean logits")
    capture(model, prefix, donor, declaration, 0, store)
    guarded = {"patch": [dict(declaration, expected_version=1)]}
    expected = measure("stock", model, prefix, suffix, guarded, store, device, a.geometry)["logits_sha256"]
    if expected == clean:
        raise RuntimeError("the revision produced no observable change in the requested output")
    warm = measure("scratch", model, prefix, suffix, guarded, store, device, a.geometry)
    if warm["logits_sha256"] != expected or prefix_digest(prefix) != prefix_hash:
        raise RuntimeError("warmup failed same-geometry logit or prefix equivalence")
    rows = []
    for pair in range(a.pairs):
        order = ("stock", "scratch") if pair % 2 == 0 else ("scratch", "stock")
        for position, arm in enumerate(order):
            row = measure(arm, model, prefix, suffix, guarded, store, device, a.geometry)
            row.update(pair=pair + 1, order=position + 1, prefix_sha256_after=prefix_digest(prefix))
            if row["logits_sha256"] != expected or row["prefix_sha256_after"] != prefix_hash:
                raise RuntimeError(f"same-geometry logit or prefix mismatch in pair {pair + 1}, arm {arm}: {row}")
            rows.append(row)
    hardware = None
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        hardware = dict(name=gpu.name, total_bytes=gpu.total_memory,
                        compute_capability=[gpu.major, gpu.minor])
    return dict(verified=True, model=str(a.model.resolve()) if a.model else "tiny seeded Llama",
                weights_sha256=weights, dtype=str(dtype), device=str(device), gpu=hardware,
                python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                cuda_runtime=torch.version.cuda, attention=a.attention, seed=a.seed, output_geometry=a.geometry,
                verification_scope="all returned logits, stock vs scratch within this output geometry",
                timing_scope="cache preparation, guarded forward, head, host materialization and logits reduction",
                cpu_threads=torch.get_num_threads(), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32 if hardware else None,
                code_sha256={Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                             for path in (__file__, probe_kv.__file__, activation_hooks.__file__,
                                          hybrid_executor.__file__, server.__file__)},
                prefix_tokens=a.prefix_tokens, suffix_tokens=a.suffix_tokens,
                token_ids_sha256=hash_tensors([("prefix_and_suffix", ids), ("donor", donor)]),
                prefix_shape_per_key=list(prefix[0][0].shape), layers=len(prefix), block=block,
                prefix_bytes=sum(t.nbytes for pair in prefix for t in pair), prefix_sha256=prefix_hash,
                published_version=1, identity_patch_verified=True, unpatched_logits_sha256=clean,
                patched_logits_sha256=expected,
                allocator_policy="empty cache between samples, model and prefix resident" if hardware else None,
                samples=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true", help="construct a seeded four-layer Llama")
    source.add_argument("--model", type=Path, help="local checkpoint directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--geometry", choices=["compact", "full"], default="compact",
                   help="notebook last-position head (default) or all suffix positions")
    p.add_argument("--prefix-tokens", type=int, default=32)
    p.add_argument("--suffix-tokens", type=int, default=5)
    p.add_argument("--pairs", type=int, default=4, help="positive even number for balanced AB/BA order")
    p.add_argument("--seed", type=int, default=81)
    p.add_argument("--output", type=Path, help="write JSON here; defaults to stdout")
    a = p.parse_args()
    if min(a.prefix_tokens, a.suffix_tokens) < 1 or a.pairs < 2 or a.pairs % 2:
        p.error("lengths must be positive and --pairs must be positive and even")
    try:
        report = qualify(a)
    except ValueError as exc:
        p.error(str(exc))
    data = json.dumps(report, indent=2) + "\n"
    if a.output:
        a.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
