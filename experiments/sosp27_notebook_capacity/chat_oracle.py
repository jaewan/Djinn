"""Compute independent isolated GPT-2 resident-chat continuation references.

Run only under the study GPU lock and inclusive development ledger. The input
indices are development-only; the output must be frozen before guard offers.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--peer-oracle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction((4 << 30) / props.total_memory, 0)
    if torch.cuda.get_device_name(0) != 'NVIDIA A40':
        raise RuntimeError('an A40 worker is required')
    peers = json.loads(args.peer_oracle.read_text())['peer']
    revision = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
    model = AutoModelForCausalLM.from_pretrained('gpt2', revision=revision, torch_dtype=torch.float32,
                                                 attn_implementation='sdpa').eval().cuda()
    suffix = [198, 464, 318]
    rows = []
    with torch.inference_mode():
        for index in range(520, 532):
            prefix = torch.tensor([peers[index]['ids']], device='cuda')
            first = model(prefix, use_cache=True)
            second = model(torch.tensor([suffix], device='cuda'),
                           past_key_values=first.past_key_values, use_cache=True)
            row = second.logits[0, -1].float().cpu().contiguous()
            rows.append(dict(index=index, row=hashlib.sha256(row.numpy().tobytes()).hexdigest(),
                             prefix_tokens=len(peers[index]['ids']), suffix=suffix))
    torch.cuda.synchronize()
    result = dict(model='gpt2', revision=revision, gpu=torch.cuda.get_device_name(0),
                  allocator_bytes=4 << 30, peer_oracle_sha256=hashlib.sha256(args.peer_oracle.read_bytes()).hexdigest(),
                  rows=rows, peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
