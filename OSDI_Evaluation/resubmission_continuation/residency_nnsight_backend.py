"""R9-H explicit static OPT maps, same qualified NNsight/offload implementation.

No Djinn engine import. Maps are selected before weights load, not adapted from
timing or hidden future requests. All non-layer modules stay on the GPU.
"""
import json
import torch
import transformers
from improved_nnsight_backend import Service


def opt_device_map(config, count, policy):
    if config.model_type != 'opt' or policy not in ('prefix_layers', 'tail_layers'):
        raise ValueError('explicit placement requires OPT and a declared layer policy')
    n = config.num_hidden_layers
    if type(count) is not int or not 0 <= count <= n:
        raise ValueError('invalid resident layer count')
    result = {name: 0 for name in ('model.decoder.embed_tokens', 'model.decoder.embed_positions',
                                  'model.decoder.final_layer_norm', 'lm_head')}
    if config.word_embed_proj_dim != config.hidden_size:
        result.update({'model.decoder.project_in': 0, 'model.decoder.project_out': 0})
    resident = set(range(count) if policy == 'prefix_layers' else range(n-count, n))
    result.update({f'model.decoder.layers.{i}': 0 if i in resident else 'cpu' for i in range(n)})
    return result


def build(scope, reference, ring_gib=37, *, observe=False, placement_policy, resident_layer_count):
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    config = transformers.AutoConfig.from_pretrained(root, local_files_only=True)
    mapping = opt_device_map(config, resident_layer_count, placement_policy)
    model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
        dtype=torch.float16, attn_implementation='eager', device_map=mapping,
        max_memory={0: int(ring_gib * 1024**3), 'cpu': 112 * 1024**3}).eval()
    if model.hf_device_map != mapping:
        raise ValueError('loader did not preserve the declared device map')
    service = Service(model, observe=observe)
    service.placement_info.update(placement_policy=placement_policy,
        resident_layer_count=resident_layer_count, declared_device_map=mapping)
    return service
