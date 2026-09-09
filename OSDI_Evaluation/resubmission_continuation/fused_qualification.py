"""R9-M development-only correctness/work-count acquisition; never a timing arm."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import resource
import traceback

from evidence import REPO, digest, seal, snapshot, verify, write_json


def freeze(out, cpu_gate):
    import transformers.models.gpt2.modeling_gpt2 as provider
    verify(cpu_gate)
    command = json.loads((cpu_gate / 'command.json').read_text())
    if command['returncode'] != 0 or not any('test_fused_probe.py' in x for x in command['command']):
        raise ValueError('passing fused CPU command required')
    scope = REPO / 'artifacts/resubmission/20260908_r9j_head_scope_v1'
    reference = REPO / 'artifacts/resubmission/20260908_r9j_head_screen_v1'
    verify(scope); verify(reference)
    sources = [Path(__file__).resolve(), Path(__file__).with_name('fused_probe.py').resolve(),
               Path(provider.__file__).resolve()]
    # CPU evidence must actually contain the helper being qualified.
    entries = json.loads((cpu_gate / 'source_manifest.json').read_text())['files']
    helper = sources[1]
    if not any(e['original'] == str(helper) and e['sha256'] == digest(helper) for e in entries):
        raise ValueError('CPU-tested helper differs from current helper')
    cases = json.loads((scope / 'cases.json').read_text())
    cohort = [c['id'] for c in cases if c['split'] == 'development']
    if len(cohort) != 24 or len(set(cohort)) != 24:
        raise ValueError('unexpected development cohort')
    out = snapshot(out, sources)
    write_json(out / 'protocol.json', {
        'schema': 'r9m-fused-qualification/1', 'case_ids': cohort,
        'scope': str(scope), 'scope_manifest_sha256': digest(scope / 'manifest.json'),
        'reference': str(reference), 'reference_manifest_sha256': digest(reference / 'manifest.json'),
        'cpu_gate': str(cpu_gate), 'cpu_manifest_sha256': digest(cpu_gate / 'manifest.json'),
        'sources': {str(p): digest(p) for p in sources},
        'dtype': 'float32', 'attention': 'eager', 'tf32': False,
        'resolution_nat': 0.05, 'gpu_live_gib': 4, 'host_hwm_gib': 16,
        'expected_attention_rows': [[l, 2 + 12 * (l + 1)] for l in range(12)],
        'map': [[[l, h]] for l in range(12) for h in range(12)],
        'acquisitions': 1, 'timing': False, 'confirmation': False,
        'limits': 'Expressibility and declared score/effect resolution only. No service, capacity, speedup, new task validation or necessity claim for adaptive work.'})
    seal(out)
    print(out)


def run(out, frozen):
    import torch
    import transformers
    from fused_probe import fused
    verify(frozen)
    protocol = json.loads((frozen / 'protocol.json').read_text())
    for name in ('scope', 'reference', 'cpu_gate'):
        verify(protocol[name])
        key = 'cpu_manifest_sha256' if name == 'cpu_gate' else name + '_manifest_sha256'
        if digest(Path(protocol[name]) / 'manifest.json') != protocol[key]:
            raise ValueError('frozen dependency drift')
    for path, expected in protocol['sources'].items():
        if digest(path) != expected:
            raise ValueError('qualified source drift')
    scope = Path(protocol['scope'])
    spec = json.loads((scope / 'protocol.json').read_text())
    identity = json.loads((scope / 'identity.json').read_text())
    for entry in identity['files'].values():
        if digest(entry['path']) != entry['sha256']:
            raise ValueError('checkpoint drift')
    out = snapshot(out, [Path(p) for p in protocol['sources']])
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'binding.json', {'frozen': str(frozen), 'manifest_sha256': digest(frozen / 'manifest.json')})
    report = {'schema': 'r9m-fused-acquisition/1', 'completed': False, 'cases': [],
              'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                           'transformers': transformers.__version__}, 'timing': False}
    try:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        model = transformers.AutoModelForCausalLM.from_pretrained(spec['snapshot'], local_files_only=True,
            torch_dtype=torch.float32, attn_implementation='eager').eval().cuda()
        report['device'] = torch.cuda.get_device_name()
        cases = {c['id']: c for c in json.loads((scope / 'cases.json').read_text())}
        for case_id in protocol['case_ids']:
            c = cases[case_id]; visits = []
            with ExitStack() as hooks:
                for layer, block in enumerate(model.transformer.h):
                    hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                        lambda _m, args, layer=layer: visits.append([layer, int(args[0].shape[0])])).remove)
                data = fused(model, torch.tensor([c['clean_ids']], device='cuda'),
                    torch.tensor([c['corrupt_ids']], device='cuda'), protocol['map'], c['answer_ids'])
            torch.cuda.synchronize()
            filename = f'case_{case_id:03d}.pt'
            torch.save(data, out / filename)
            report['cases'].append({'case_id': case_id, 'file': filename, 'attention_rows': visits})
            print(json.dumps({'case_id': case_id, 'block_rows': sum(n for _, n in visits)}), flush=True)
        report['resources'] = {'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'host_hwm_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        for path, expected in protocol['sources'].items():
            if digest(path) != expected:
                raise ValueError('source changed during execution')
        report['completed'] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        write_json(out / 'result.json', report)
        seal(out)
    return 0 if report['completed'] else 2


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    f = sub.add_parser('freeze'); f.add_argument('--out', type=Path, required=True); f.add_argument('--cpu-gate', type=Path, required=True)
    r = sub.add_parser('run'); r.add_argument('--out', type=Path, required=True); r.add_argument('--frozen', type=Path, required=True)
    a = ap.parse_args()
    if a.action == 'freeze': freeze(a.out, a.cpu_gate)
    else: raise SystemExit(run(a.out, a.frozen))
