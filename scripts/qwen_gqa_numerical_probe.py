"""Isolated A40 attention attribution; no service or whole-model qualification."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


def error(actual, reference):
    delta = actual.double() - reference.double()
    return {'max_abs': delta.abs().max().item(),
            'rms': delta.square().mean().sqrt().item(),
            'unequal': int((actual != reference).sum().item())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.manual_seed(731)
    rows = []
    for batch in (1, 2, 4):
        q = torch.randn(batch, 28, 1, 128, device='cuda', dtype=torch.float16)
        k = torch.randn(batch, 4, 16384, 128, device='cuda', dtype=torch.float16)
        v = torch.randn_like(k)
        ek, ev = repeat_kv(k, 7), repeat_kv(v, 7)
        # Explicit float64 QK, stable softmax and PV on the identical FP16 inputs.
        # One KV group at a time bounds oracle storage and does not repeat KV.
        oracle = torch.empty_like(q, dtype=torch.float64)
        for head in range(4):
            query = q[:, head*7:(head+1)*7].double()
            key = k[:, head:head+1].double()
            value = v[:, head:head+1].double()
            scores = (query @ key.transpose(-2, -1)) / (128 ** .5)
            oracle[:, head*7:(head+1)*7] = scores.softmax(-1) @ value
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            expanded = sdpa(q, ek, ev)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            native = sdpa(q, k, v, enable_gqa=True)
            expanded_flash = sdpa(q, ek, ev)
        rows.append({'batch': batch,
            'default_operators': [x.key for x in profile.key_averages() if 'attention' in x.key],
            'expanded_vs_oracle': error(expanded, oracle),
            'native_vs_oracle': error(native, oracle),
            'expanded_flash_vs_oracle': error(expanded_flash, oracle),
            'native_vs_expanded': error(native, expanded),
            'native_vs_expanded_flash': error(native, expanded_flash)})
    Path(args.output).write_text(json.dumps({'scope': __doc__, 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(), 'seed': 731, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
