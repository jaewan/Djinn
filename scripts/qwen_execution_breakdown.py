"""Separate timing and intrusive operator diagnostics for actual Qwen7B.

Standalone resident execution, not service latency. No production hooks installed.
CUDA synchronization occurs only at experiment boundaries, equally in controls.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM
from djinn.server.generation_projection import run_generation_with_projection
from OSDI_Evaluation.resubmission_replay.dormancy.driver import session_prompt, turn_suffix
from OSDI_Evaluation.resubmission_replay.dormancy.workload import Workload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    out = Path(args.output)
    fixture = json.loads(Path(args.fixture).read_text())
    work = Workload(sessions=1, suffix_tokens=8)
    model = AutoModelForCausalLM.from_pretrained(fixture['model'], revision=fixture['revision'],
        local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa',
        device_map={'': 'cuda'}).eval()
    prompt = torch.tensor([session_prompt(work, fixture['prompt_ids'], 0)], device='cuda')
    params = {'max_new_tokens': 32, 'generation_projection': 'qwen2_last_position_v1'}
    report = {'scope': __doc__, 'torch': torch.__version__, 'model': fixture['model'],
              'revision': fixture['revision'], 'cells': []}
    os.environ['DJINN_QWEN2_NATIVE_GQA'] = '0'
    with torch.no_grad():
        seed = run_generation_with_projection(model, {'input_ids': prompt}, params)
    cache = seed['past_key_values']
    if hasattr(cache, 'to_legacy_cache'):
        cache = cache.to_legacy_cache()
    pending = torch.tensor([[int(seed['generated_ids'][0, -1])] + turn_suffix(work, fixture['prompt_ids'])], device='cuda')
    del seed
    for phase in ('prefill_and_decode', 'continuation_and_decode'):
        for native in (0, 1):
            os.environ['DJINN_QWEN2_NATIVE_GQA'] = str(native)
            inputs = {'input_ids': prompt} if phase.startswith('prefill') else {'input_ids': pending, 'past_key_values': cache}
            reference = None
            cell = {'phase': phase, 'native_gqa': native, 'runs': []}
            report['cells'].append(cell)
            for mode in ('control_before', 'profile', 'control_after'):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                started = time.perf_counter()
                if mode == 'profile':
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA],
                                                record_shapes=False, profile_memory=False,
                                                with_stack=False) as prof:
                        with torch.no_grad():
                            result = run_generation_with_projection(model, inputs, params)
                        torch.cuda.synchronize()
                else:
                    with torch.no_grad():
                        result = run_generation_with_projection(model, inputs, params)
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                ids = result['generated_ids'].cpu().tolist()
                logits = result['logits'].detach().cpu()
                if reference is None:
                    reference = (ids, logits)
                row = {'mode': mode, 'seconds': elapsed, 'extra_peak_bytes': torch.cuda.max_memory_allocated()-before,
                       'exact_ids_vs_control': ids == reference[0],
                       'exact_logits_vs_control': bool(torch.equal(logits, reference[1]))}
                if mode == 'profile':
                    events = prof.key_averages()
                    row['operators'] = [{'name': e.key, 'calls': e.count,
                        'self_cpu_ms': e.self_cpu_time_total/1000,
                        'self_device_ms': e.self_device_time_total/1000,
                        'inclusive_device_ms': e.device_time_total/1000}
                        for e in events]
                    trace = out.with_name(f'{out.stem}_{phase}_gqa{native}.trace.json')
                    prof.export_chrome_trace(str(trace))
                    row['trace'] = str(trace)
                cell['runs'].append(row)
                del result
                out.write_text(json.dumps(report, indent=2))
                print(phase, native, mode, round(elapsed, 4), flush=True)


if __name__ == '__main__':
    main()
