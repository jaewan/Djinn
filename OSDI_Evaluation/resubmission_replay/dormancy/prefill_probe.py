"""Standalone generation-backend attribution, not an end-to-end serving timer.

CUDA runs require an explicit device, checkpoint and captured token IDs. No
downloads, worker startup or device selection happens on import. CPU self-check:
  python -m OSDI_Evaluation.resubmission_replay.dormancy.prefill_probe --tiny-cpu
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from djinn.server.generation_projection import run_generation_with_projection


def profile_generation(model, input_ids, *, steps, projection):
    device = next(model.parameters()).device
    if input_ids.device != device:
        raise ValueError('inputs and model must have the same device')
    if type(steps) is not int or steps < 2:
        raise ValueError('at least two steps required to separate prefill and decode')
    cuda = device.type == 'cuda'
    rows, events = [], []
    active = None

    def before(module, args, kwargs):
        nonlocal active
        row = dict(input_tokens=int(kwargs['input_ids'].shape[-1]))
        event = torch.cuda.Event(enable_timing=True) if cuda else None
        if event is not None:
            event.record(torch.cuda.current_stream(device))
        active = (row, time.perf_counter(), event)

    def after(module, args, kwargs, output):
        nonlocal active
        if active is None:
            return
        row, start, event = active
        row['host_forward_ms'] = (time.perf_counter() - start) * 1000
        if event is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record(torch.cuda.current_stream(device))
            events.append((event, end))
        rows.append(row)
        active = None

    handles = [model.register_forward_pre_hook(before, with_kwargs=True),
               model.register_forward_hook(after, with_kwargs=True, always_call=True)]
    try:
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = run_generation_with_projection(model, {'input_ids': input_ids},
            {'max_new_tokens': steps, 'do_sample': False, 'stop_on_eos': False,
             'generation_projection': projection})
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        for row, (begin, end) in zip(rows, events):
            row['device_forward_ms'] = begin.elapsed_time(end)
        ids = result['generated_ids'].detach().cpu()
        logits = result['logits'][:, -1:, :].detach().float().cpu().contiguous()
        return dict(scope='standalone backend; excludes queue, restore, transport and publication',
                    device=str(device), dtype=str(next(model.parameters()).dtype),
                    attention=model.config._attn_implementation, projection=projection,
                    prompt_tokens=input_ids.shape[-1], steps=steps,
                    complete_generation_seconds=elapsed,
                    prefill=rows[0], decode=rows[1:], generated_ids=ids.tolist(),
                    final_logits_fp32_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                    host_forward_ms_is_enqueue_time_on_cuda=True)
    finally:
        for handle in reversed(handles):
            handle.remove()
        # Also drain a partially launched failing standalone forward. This
        # diagnostic owns its model; it is not a VMU completion implementation.
        if cuda:
            torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tiny-cpu', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--input-json', help='JSON array of captured prompt token IDs')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--projection', choices=['full', 'qwen2_last_position_v1'],
                        default='qwen2_last_position_v1')
    parser.add_argument('--attention', choices=['eager', 'sdpa'], default='sdpa')
    args = parser.parse_args()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    if args.tiny_cpu:
        if args.device != 'cpu' or args.checkpoint or args.input_json:
            parser.error('--tiny-cpu cannot be combined with checkpoint/input/device overrides')
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(73)
        config = Qwen2Config(vocab_size=73, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=256)
        config._attn_implementation = args.attention
        model = Qwen2ForCausalLM(config).eval()
        ids = torch.arange(3, 67).unsqueeze(0)
    else:
        if not args.checkpoint or not args.input_json:
            parser.error('checkpoint and captured input JSON required')
        model = Qwen2ForCausalLM.from_pretrained(args.checkpoint,
            local_files_only=True, torch_dtype=torch.float16,
            attn_implementation=args.attention).eval().to(args.device)
        tokens = json.loads(Path(args.input_json).read_text())
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
            parser.error('input JSON must be a nonempty array of integer IDs')
        ids = torch.tensor([tokens], dtype=torch.long, device=args.device)
    # Record warmup separately rather than passing it off as a measured repeat.
    warmup = profile_generation(model, ids, steps=args.steps, projection=args.projection)
    measured = profile_generation(model, ids, steps=args.steps, projection=args.projection)
    assert warmup['generated_ids'] == measured['generated_ids']
    print(json.dumps(dict(warmup=warmup, measured=measured), indent=2))


if __name__ == '__main__':
    main()
