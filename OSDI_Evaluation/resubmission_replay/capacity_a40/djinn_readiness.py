"""Allocation-free weight-layout screen using production block/selection logic.

Passing this necessary host-payload check does not authorize GPU execution.
Loader residency, pinned-allocation transients and runtime overhead are unknown.
"""
import argparse
import hashlib
import json
from pathlib import Path


def layout(state, capacity_bytes, slots=2, sizing='exact'):
    import torch
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer
    if (type(capacity_bytes) is not int or capacity_bytes <= 0 or type(slots) is not int
            or not 1 <= slots <= 3 or sizing not in ('exact', 'legacy')):
        raise ValueError('invalid explicit layout')
    if not state or any(t.device.type != 'meta' or t.dtype != torch.float16 for t in state.values()):
        raise ValueError('only meta FP16 geometry is accepted')
    # Do not initialize the allocator or register/copy any model. These two
    # production methods inspect names, shapes, dtypes and alignment only.
    ring = object.__new__(WeightRingBuffer)
    ring.resident_aliases = 'separate'
    ring.residency_policy = 'registration'
    blocks = ring._partition_into_blocks(state, list(state))
    maximum = max(b.total_bytes for b in blocks)
    slot = ring._align_up(maximum if sizing == 'exact' else int(maximum * 1.1))
    count = min(slots, capacity_bytes // slot)
    if not count:
        raise ValueError('ring cannot hold one block')
    reserve = slot * count
    selected = ring._resident_block_indices(blocks, state, capacity_bytes - reserve)
    streamed = [b for b in blocks if b.block_idx not in selected]
    if not streamed:
        raise ValueError('screen requires fractional residency, not a fully resident model')
    pinned = sum(b.total_bytes for b in streamed)
    return dict(capacity_bytes=capacity_bytes, slots=count, sizing=sizing,
        slot_bytes=slot, slot_reserve_bytes=reserve,
        resident_budget_bytes=capacity_bytes-reserve,
        total_weight_bytes=sum(b.total_bytes for b in blocks),
        resident_weight_bytes=sum(b.total_bytes for b in blocks if b.block_idx in selected),
        pinned_streamed_weight_bytes=pinned, largest_streamed_block_bytes=max(b.total_bytes for b in streamed),
        resident_blocks=len(selected), streamed_blocks=len(streamed),
        host_payload_exceeds_existing_112GiB_guard=pinned > 112*2**30,
        loader_peak_rss_bytes=None, registration_peak_rss_bytes=None,
        gpu_launch_authorized=False,
        blocks=[dict(name=b.block_name, bytes=b.total_bytes, resident=b.block_idx in selected) for b in blocks])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    if torch.cuda.is_initialized():
        raise RuntimeError('readiness must not initialize CUDA')
    config_path = args.snapshot / 'config.json'
    config = AutoConfig.from_pretrained(args.snapshot, local_files_only=True)
    if config.model_type != 'llama' or config.tie_word_embeddings:
        raise ValueError('selected untied Llama geometry required')
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16,
                                               attn_implementation='eager')
    state = model.state_dict()
    candidates = [(15.5, 3, 'legacy'), (34, 2, 'exact'), (36, 2, 'exact')]
    result = dict(schema='djinn70b-layout-readiness/1', gpu_executed=False,
        checkpoint_payload_verified=False, config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        snapshot=str(args.snapshot.resolve()), layouts=[layout(state, int(g*2**30), s, z) for g,s,z in candidates],
        scope='geometry only; ring sizes are explicit candidates, not observed VMU reservations')
    if torch.cuda.is_initialized():
        raise RuntimeError('layout screen unexpectedly initialized CUDA')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'readiness.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({**result, 'layouts': [{k:v for k,v in q.items() if k != 'blocks'} for q in result['layouts']]}))


if __name__ == '__main__':
    main()
