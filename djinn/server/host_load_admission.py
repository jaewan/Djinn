"""Prospective retained-payload reservation for the selected checkpoint loader.

The checkpoint header gives tensor payload, not peak library RSS. The estimate
uses at least float32 bytes per element unless a fixed loader precision is
declared, plus known constructed buffers and a declared residual allowance; actual
retained storages must fit before publication. External RSS/swap guards cover
temporary loader allocations and reject configurations that cannot load safely.
"""
import json
import math
import os
from pathlib import Path

from djinn.backend.runtime.host_memory import get_host_memory_budget


def _constructed_buffer_reservation(root):
    """Size the selected Qwen2 loader's noncheckpoint rotary caches on meta.

    Transformers 4.44 constructs one rotary module per attention layer. Its
    nonpersistent cos/sin caches are absent from safetensors and can exceed the
    residual allowance by hundreds of MiB. Execute that installed constructor
    without real tensor backing; conservatively allow float32 caches even when
    the fixed loader constructs them at float16. Other model families retain
    their existing allowance and actual-storage commit check.
    """
    path = root / 'config.json'
    if not path.is_file():
        return 0
    config = json.loads(path.read_text())
    if config.get('model_type') != 'qwen2':
        return 0
    import torch
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    config = Qwen2Config.from_dict(config)
    geometry = (config.hidden_size, config.num_attention_heads,
                config.num_hidden_layers, config.max_position_embeddings)
    if any(type(value) is not int or value <= 0 for value in geometry):
        raise ValueError('HOST_LOAD_UNESTIMATED: invalid Qwen2 buffer geometry')
    if config.hidden_size % config.num_attention_heads:
        raise ValueError('HOST_LOAD_UNESTIMATED: invalid Qwen2 head geometry')
    with torch.device('meta'):
        rotary = Qwen2RotaryEmbedding(config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta, device='meta')
    buffers = dict(rotary.named_buffers())
    if (set(buffers) != {'inv_freq', 'cos_cached', 'sin_cached'} or
            any(t.device.type != 'meta' for t in buffers.values())):
        raise ValueError('HOST_LOAD_UNESTIMATED: unsupported Qwen2 buffer constructor')
    return config.num_hidden_layers * sum(
        t.numel() * max(4, t.element_size()) for t in buffers.values())


def checkpoint_load_reservation(model_id, revision=None, *, floating_dtype_bytes=None):
    # A fixed loader precision can reserve its actual floating representation.
    # Unspecified/generic loaders retain the conservative float32 estimate;
    # integer/wider stored payloads and the explicit buffer allowance still count.
    if floating_dtype_bytes is not None and (type(floating_dtype_bytes) is not int or floating_dtype_bytes not in (2, 4)):
        raise ValueError('HOST_LOAD_UNESTIMATED: unsupported declared load precision')
    element_bytes = 4 if floating_dtype_bytes is None else floating_dtype_bytes
    root = Path(model_id)
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
    paths = sorted(root.glob('*.safetensors'))
    if not paths:
        raise ValueError('HOST_LOAD_UNESTIMATED: a local safetensors checkpoint is required with a host payload limit')
    payload, names = 0, set()
    for path in paths:
        with path.open('rb') as stream:
            header_bytes = int.from_bytes(stream.read(8), 'little')
            if not 0 < header_bytes <= 64 * 1024**2:
                raise ValueError('HOST_LOAD_UNESTIMATED: invalid safetensors header size')
            header = json.loads(stream.read(header_bytes))
        for name, tensor in header.items():
            if name == '__metadata__':
                continue
            if name in names:
                raise ValueError('HOST_LOAD_UNESTIMATED: duplicate checkpoint tensor')
            names.add(name)
            count = math.prod(tensor['shape'])
            lo, hi = tensor['data_offsets']
            if type(count) is not int or count < 0 or not 0 <= lo <= hi:
                raise ValueError('HOST_LOAD_UNESTIMATED: invalid tensor geometry')
            payload += max(hi - lo, count * element_bytes)
    allowance = int(os.environ.get('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', str(16 * 1024**2)))
    if allowance < 0:
        raise ValueError('host load buffer allowance must be non-negative')
    return payload + _constructed_buffer_reservation(root) + allowance


def load_with_host_admission(loader, model_id, revision=None, hf_access_token=None, *, floating_dtype_bytes=None):
    budget = get_host_memory_budget()
    if budget.limit_bytes is None:
        model = loader(model_id, revision, hf_access_token)
        tensors = [t for t in list(model.parameters()) + list(model.buffers()) if t.device.type == 'cpu']
        model._djinn_host_load_lease = budget.retain(f'loader:{model_id}', 'loader', tensors)
        return model
    reserved = checkpoint_load_reservation(model_id, revision, floating_dtype_bytes=floating_dtype_bytes)
    lease = budget.reserve(f'loader:{model_id}', 'loader', reserved)
    try:
        model = loader(model_id, revision, hf_access_token)
        tensors = list(model.parameters()) + list(model.buffers())
        lease.commit(tensors)
        model._djinn_host_load_lease = lease
        model._djinn_host_load_admission = dict(
            reserved_bytes=reserved, retained_storage_verified=True,
            declared_floating_dtype_bytes=floating_dtype_bytes,
            library_temporaries_tracked=False, process_guard_required=True)
        return model
    except BaseException:
        lease.release()
        raise


def finish_host_load(model, *, published):
    """Transfer active backing to ring owners or keep ordinary CPU ownership."""
    lease = getattr(model, '_djinn_host_load_lease', None)
    if lease is None:
        return
    if not published:
        # A partially mutated refused model can retain CPU parameters. Keep
        # their owner until that model is actually discarded or worker restart.
        return
    # Ring attachment has already rebound streamed model tensors to canonical
    # host backing. Retain every CPU model tensor here as well: nonpersistent
    # buffers need their own owner, while registered backing deduplicates with
    # ring leases. This must precede releasing the original loader storage.
    tensors = [t for t in list(model.parameters()) + list(model.buffers()) if t.device.type == 'cpu']
    retained = lease.budget.retain('cached-cpu-model', 'cached_model', tensors)
    lease.release()
    model._djinn_host_load_lease = retained
