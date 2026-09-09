"""R9-F2 same-checkpoint suffix precision sweep; no timing claim."""
import argparse
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import platform
import traceback
import torch
import transformers
from evidence import snapshot, seal, verify, digest, write_json
from comparison_run import process_resources
from precision_suffix import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('scope', 'reference', 'batch', 'out'): ap.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    for p in (a.scope, a.reference, a.batch): verify(p)
    torch.set_num_threads(1)
    if (platform.python_version(), torch.__version__, transformers.__version__) != ('3.11.0', '2.8.0+cu128', '4.44.2'):
        raise RuntimeError('precision environment drift')
    from transformers.models.gpt2 import modeling_gpt2
    from transformers.models.opt import modeling_opt
    out = snapshot(a.out, [Path(inspect.getfile(m)) for m in (modeling_gpt2, modeling_opt)])
    protocol = json.loads(Path(__file__).with_name('precision_protocol.json').read_text())
    source = json.loads((a.scope / 'protocol.json').read_text())
    kind = source['model'].get('architecture', 'gpt2')
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'inputs.json', {k: {'path': str(v), 'sha256': digest(v / 'manifest.json')}
        for k, v in [('scope', a.scope), ('reference', a.reference), ('batch', a.batch)]})
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    write_json(out / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'model': kind, 'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        'original_weight_dtype': 'torch.float16', 'precision_target': 'Suffix of the same frozen fp16 checkpoint; not full-model fp32 truth.'})
    result = {'rows': [], 'completed': False, 'qualified': False}
    try:
        root = json.loads((a.scope / 'environment.json').read_text())['model_snapshot']
        model = transformers.AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
            torch_dtype=torch.float16, attn_implementation='eager', low_cpu_mem_usage=True).eval()
        if any(p.device.type != 'cpu' or p.dtype != torch.float16 for p in model.parameters()):
            raise RuntimeError('expected CPU fp16 model')
        with (out / 'events.jsonl').open('x') as events:
            for cut in source['cuts_zero_based']:
                states, donors, saved = [], [], []
                for case_id in protocol['case_ids']:
                    ref = torch.load(a.reference / f'{kind}_{case_id:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                    states.append(ref['state_before']); donors.append(ref['donor'])
                    saved.append({u: ref['reference'][u] for u in protocol['updates']})
                acquired = {}
                for precision in protocol['precisions']:
                    dtype = getattr(torch, precision)
                    @contextmanager
                    def stage(module):
                        module.to(device='cuda', dtype=dtype)
                        try:
                            if any(p.dtype != dtype or p.device.type != 'cuda' for p in module.parameters()):
                                raise RuntimeError('actual parameter dtype/placement drift')
                            yield
                        finally:
                            module.to(device='cpu', dtype=torch.float16)
                    def progress(part, index):
                        r = process_resources()
                        if r['cuda_peak_allocated'] > 40 * 1024**3 or r['VmHWM'] > 112 * 1024**3:
                            raise RuntimeError('precision resource budget exceeded')
                        event = {'cut': cut, 'precision': precision, 'part': part, 'index': index, 'resources': r}
                        events.write(json.dumps(event) + '\n'); events.flush()
                        print(json.dumps({k: v for k, v in event.items() if k != 'resources'}), flush=True)
                    acquired[precision] = evaluate(model, states, donors, cut, device='cuda', dtype=dtype,
                                                  stage=stage, progress=progress)
                for i, case_id in enumerate(protocol['case_ids']):
                    batch = torch.load(a.batch / f'case_{case_id:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                    single = torch.cat([saved[i][u] for u in protocol['updates']])
                    payload = {precision: rows[i] for precision, rows in acquired.items()}
                    row = {'case_id': case_id, 'cut': cut, 'file': f'case_{case_id:02d}_{cut:02d}.pt',
                        'serial16_original_exact': torch.equal(payload['float16']['serial'], single),
                        'batch_three16_prior_exact': torch.equal(payload['float16']['batch_three'], batch['batch']),
                        'resources': process_resources()}
                    # Numerical cross-batch/precision differences are not failures.
                    row['qualified'] = row['serial16_original_exact'] and row['batch_three16_prior_exact']
                    torch.save(payload, out / row['file']); result['rows'].append(row)
            result['completed'] = True
            result['qualified'] = len(result['rows']) == 48 and all(r['qualified'] for r in result['rows'])
    except BaseException as exc: result.update(error=repr(exc), traceback=traceback.format_exc())
    finally: write_json(out / 'result.json', result); seal(out)
    print(json.dumps({'qualified': result['qualified'], 'rows': len(result['rows']), 'error': result.get('error')}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
