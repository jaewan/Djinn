"""R9-G named improved composition; no Djinn runtime or installed-package edits.

Reuse the qualified R9-F1 pinned/materialized host map and no-clear policy.
Only acquisition qualification records copy observers; timed execution does not.
"""
import json
import torch
import transformers
from attribution_policy import pin_offload_weights, materialization_policy
from nnsight_backend import Service as OriginalService

POLICY = 'pinned_no_clear'


class Service(OriginalService):
    def __init__(self, model, *, observe=False):
        pinned = pin_offload_weights(model)
        super().__init__(model)
        self.observe = observe
        self.module_names = {id(m): name for name, m in model.named_modules()}
        self.placement_info.update(offload_policy=POLICY, pinned_host_map=pinned,
            qualification_observer=observe,
            backend='NNsight + Accelerate + custom CPU-state/socket wrapper + qualified pinned-host-map/no-clear policy')

    def execute(self, command):
        if command['kind'] not in ('donor', 'capture', 'forward', 'resume'):
            return super().execute(command)
        with materialization_policy(clear_cache=False, observe=self.observe, names=self.module_names) as obs:
            response = super().execute(command)
        response.update(offload_policy=POLICY, offload_observation=obs if self.observe else None)
        return response


def build(scope, reference, ring_gib=37, *, observe=False):
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float16,
        attn_implementation='eager', device_map='auto', max_memory={0: int(ring_gib * 1024**3), 'cpu': 112 * 1024**3}).eval()
    return Service(model, observe=observe)
