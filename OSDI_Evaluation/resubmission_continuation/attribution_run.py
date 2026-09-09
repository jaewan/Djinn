"""R9-F1 frozen local-forward diagnostic; fresh process per factorial cell."""
import argparse
from contextlib import ExitStack
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback
import torch
import transformers
import nnsight
from evidence import snapshot, seal, verify, digest, write_json
from comparison_run import incumbent_sources, process_resources
from attribution_policy import pin_offload_weights, materialization_policy


def checks(row, output, target, *, kind, frontend, pinned, clear):
    c = {'full_output_exact': output.shape == target.shape and output.dtype == target.dtype
         and bool(torch.isfinite(output).all()) and torch.equal(output, target),
         'positive_time': row['elapsed_ms'] > 0,
         'gpu_budget': row['resources']['cuda_peak_allocated'] <= 40 * 1024**3,
         'host_budget': row['resources']['VmHWM'] <= 112 * 1024**3}
    if row['mode'] == 'qualify':
        obs = row['observation']; copies = obs['copies']
        c['full_inner_trace'] = row['visits'] == list(range(12 if kind == 'gpt2' else 48))
        c['offloaded_or_resident'] = bool(copies) if kind == 'opt' else not copies
        c['clear_policy'] = (obs['cache_clear_calls'] > 0) if kind == 'opt' and clear else obs['cache_clear_calls'] == 0
        c['pinned_policy'] = all(x['source_pinned'] == pinned for x in copies)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', type=Path, required=True); ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--frontend', choices=['native', 'nnsight'], required=True)
    ap.add_argument('--policy', choices=['default', 'no_clear', 'pinned', 'pinned_no_clear'], required=True)
    ap.add_argument('--mode', choices=['qualify', 'pilot'], required=True); ap.add_argument('--block', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(1); verify(a.scope); verify(a.reference)
    out = snapshot(a.out, incumbent_sources({'baseline_backend': 'nnsight', 'worker_python': sys.executable}))
    config = json.loads(Path(__file__).with_name('attribution_protocol.json').read_text())
    protocol = json.loads((a.scope / 'protocol.json').read_text()); kind = protocol['model'].get('architecture', 'gpt2')
    cases = json.loads((a.scope / 'cases.json').read_text())
    write_json(out / 'protocol.json', config)
    write_json(out / 'inputs.json', {k: {'path': str(v), 'sha256': digest(v / 'manifest.json')} for k, v in [('scope', a.scope), ('reference', a.reference)]})
    write_json(out / 'environment.json', {'python': sys.version, 'versions': {k: importlib.metadata.version(k)
        for k in ('torch', 'transformers', 'accelerate', 'nnsight')}, 'frontend': a.frontend,
        'policy': a.policy, 'mode': a.mode, 'block': a.block, 'model': kind})
    report = {'rows': [], 'completed': False, 'qualified': False}
    pinned, clear = a.policy.startswith('pinned'), a.policy not in ('no_clear', 'pinned_no_clear')
    try:
        root = json.loads((a.scope / 'environment.json').read_text())['model_snapshot']
        model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float16,
            attn_implementation='eager', device_map='auto', max_memory={0: 37 * 1024**3, 'cpu': 112 * 1024**3}).eval()
        pin_record = pin_offload_weights(model) if pinned else None
        write_json(out / 'placement.json', {'device_map': getattr(model, 'hf_device_map', None),
            'pinning': pin_record, 'resources': process_resources()})
        # No wrapper is ever constructed in a native process.
        wrapped = nnsight.NNsight(model) if a.frontend == 'nnsight' else None
        layers = list(model.transformer.h if kind == 'gpt2' else model.model.decoder.layers)
        names = {id(module): name for name, module in model.named_modules()}
        tasks = ([(True, i) for i in config['warmup_case_ids']] if a.mode == 'pilot' else [])
        tasks += [(False, i) for i in config['qualification_case_ids' if a.mode == 'qualify' else 'pilot_case_ids']]
        with (out / 'events.jsonl').open('x') as log:
            for serial, (warmup, case_id) in enumerate(tasks):
                case = cases[case_id]; ids = torch.tensor([case['clean_ids']], device='cuda')
                ref = torch.load(a.reference / f'{kind}_{case_id:02d}_{protocol["cuts_zero_based"][0]:02d}.pt', map_location='cpu', weights_only=True)
                visits = []
                with ExitStack() as stack, torch.no_grad():
                    if a.mode == 'qualify':
                        for i, layer in enumerate(layers):
                            inner = layer.attn.c_attn if kind == 'gpt2' else layer.self_attn.q_proj
                            stack.callback(inner.register_forward_pre_hook(lambda _m, _a, i=i: visits.append(i)).remove)
                    with materialization_policy(clear_cache=clear, observe=a.mode == 'qualify', names=names) as obs:
                        torch.cuda.synchronize(); started = time.perf_counter_ns()
                        if wrapped is None:
                            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True).logits.cpu()
                        else:
                            with wrapped.trace(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True):
                                value = wrapped.output.logits.save()
                            output = value.cpu()
                        torch.cuda.synchronize(); elapsed = (time.perf_counter_ns() - started) / 1e6
                row = {'serial': serial, 'case_id': case_id, 'warmup': warmup, 'mode': a.mode,
                       'elapsed_ms': elapsed, 'visits': visits, 'observation': obs if a.mode == 'qualify' else None,
                       'resources': process_resources(), 'file': f'output_{serial:03d}.pt'}
                row['checks'] = checks(row, output, ref['native_B'], kind=kind, frontend=a.frontend, pinned=pinned, clear=clear)
                row['passed'] = all(row['checks'].values())
                torch.save(output, out / row['file']); report['rows'].append(row)
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps({k: v for k, v in row.items() if k not in ('resources', 'observation', 'visits')}), flush=True)
                if not row['passed']: raise RuntimeError('qualification/measurement gate failed')
        report['completed'] = True; report['qualified'] = all(r['passed'] for r in report['rows']) and len(report['rows']) == len(tasks)
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally: write_json(out / 'result.json', report); seal(out)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
