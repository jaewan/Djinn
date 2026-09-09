"""Independent saved-tensor reduction for the single R9-M feasibility acquisition."""
import argparse
import copy
import json
import math
from pathlib import Path

import torch

from evidence import digest, seal, snapshot, verify, write_json


def check_guard(status, samples, capture, frozen):
    command = status.get('command', [])
    for option, expected in (('--out', capture), ('--frozen', frozen)):
        if command.count(option) != 1 or command.index(option) + 1 >= len(command):
            raise ValueError('missing/duplicate guard command option')
        if Path(command[command.index(option) + 1]).resolve() != Path(expected).resolve():
            raise ValueError('unrelated guard command')
    script = Path(__file__).with_name('fused_qualification.py').resolve()
    if len(command) < 3 or Path(command[1]).resolve() != script or command[2] != 'run':
        raise ValueError('wrong guarded program')
    if (status.get('returncode') != 0 or status.get('failure') is not None or
            status.get('exclusive_host') is not True or status.get('final_gpu_census') != []):
        raise ValueError('failed/exclusive-resource guard')
    elapsed = status.get('elapsed_s')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('invalid guard elapsed')
    if len(samples) < 2 or samples[0].get('processes') != []:
        raise ValueError('missing census or dirty initial GPU')
    previous = -1
    for sample in samples:
        now = sample.get('elapsed_s')
        if (type(now) not in (int, float) or not math.isfinite(now) or not previous < now <= elapsed
                or sample.get('foreign') != [] or not isinstance(sample.get('processes'), list)):
            raise ValueError('invalid/foreign GPU census')
        previous = now


def check_case(data, reference, score_ids, rows, expected_rows, resolution):
    if rows != expected_rows:
        raise ValueError('actual attention work differs')
    if set(data) != {'clean', 'corrupt', 'scores'}:
        raise ValueError('missing/extra result fields')
    expected = {'clean': reference['clean'][:, -1, score_ids],
                'corrupt': reference['corrupt'][:, -1, score_ids],
                'scores': reference['head_answer_logits']}
    errors = {}
    margins = {}; reference_margins = {}
    for name in expected:
        x, y = data[name], expected[name]
        if not isinstance(x, torch.Tensor) or x.shape != y.shape or not torch.isfinite(x).all():
            raise ValueError('invalid result tensor')
        if x.dtype != torch.float32 or not torch.isfinite(y).all():
            raise ValueError('invalid precision/reference')
        margins[name] = x.double()[..., 0] - x.double()[..., 1]
        reference_margins[name] = y.double()[..., 0] - y.double()[..., 1]
        errors[name] = float((margins[name] - reference_margins[name]).abs().max())
    errors['effect'] = float(((margins['scores'] - margins['corrupt']) -
                              (reference_margins['scores'] - reference_margins['corrupt'])).abs().max())
    if any(not math.isfinite(x) or x > resolution for x in errors.values()):
        raise ValueError('unresolved scientific precision')
    return errors


def reduce(capture, guard_log):
    verify(capture)
    p = json.loads((capture / 'protocol.json').read_text())
    binding = json.loads((capture / 'binding.json').read_text())
    frozen = Path(binding['frozen']); verify(frozen)
    if digest(frozen / 'manifest.json') != binding['manifest_sha256'] or p != json.loads((frozen / 'protocol.json').read_text()):
        raise ValueError('frozen protocol mismatch')
    guard_status = guard_log.with_suffix('.status.json')
    guard_census = guard_log.with_suffix('.census.jsonl')
    status = json.loads(guard_status.read_text())
    samples = [json.loads(line) for line in guard_census.read_text().splitlines()]
    check_guard(status, samples, capture, frozen)
    if p['schema'] != 'r9m-fused-qualification/1' or p['timing'] is not False or p['confirmation'] is not False:
        raise ValueError('wrong packet')
    if p['resolution_nat'] != 0.05 or p['expected_attention_rows'] != [[l, 2+12*(l+1)] for l in range(12)]:
        raise ValueError('changed scientific gate')
    entries = json.loads((capture / 'source_manifest.json').read_text())['files']
    for source, expected in p['sources'].items():
        matching = [e for e in entries if e['original'] == source]
        if len(matching) != 1 or digest(capture / matching[0]['file']) != expected:
            raise ValueError('executed source mismatch')
    for name in ('scope', 'reference', 'cpu_gate'):
        verify(p[name])
        key = 'cpu_manifest_sha256' if name == 'cpu_gate' else name + '_manifest_sha256'
        if digest(Path(p[name]) / 'manifest.json') != p[key]:
            raise ValueError('reference/scope mismatch')
    r = json.loads((capture / 'result.json').read_text())
    cases = json.loads((Path(p['scope']) / 'cases.json').read_text())
    cohort = [c for c in cases if c['split'] == 'development']
    ids = [c['id'] for c in cohort]
    if r['completed'] is not True or r['timing'] is not False or ids != p['case_ids'] or [c['case_id'] for c in r['cases']] != ids:
        raise ValueError('incomplete/duplicate/wrong cases')
    for key, cap in [('gpu_peak_allocated_bytes', p['gpu_live_gib']), ('host_hwm_bytes', p['host_hwm_gib'])]:
        value = r['resources'][key]
        if type(value) is not int or not 0 < value <= cap * 1024**3:
            raise ValueError('resource gate')
    results = []; mutation_count = 0
    for c, row in zip(cohort, r['cases']):
        path = capture / row['file']
        if path.name != f'case_{c["id"]:03d}.pt' or path.parent != capture:
            raise ValueError('wrong case output path')
        data = torch.load(path, map_location='cpu', weights_only=True)
        reference = torch.load(Path(p['reference']) / path.name, map_location='cpu', weights_only=True, mmap=True)
        args = (reference, c['answer_ids'], row['attention_rows'], p['expected_attention_rows'], p['resolution_nat'])
        errors = check_case(data, *args)
        results.append({'case_id': c['id'], 'errors_nat': errors, 'block_rows': sum(n for _, n in row['attention_rows'])})
        mutants = []
        for name in ('clean', 'corrupt', 'scores'):
            bad = {k: v.clone() for k, v in data.items()}; bad[name][..., 0] += 1
            mutants.append((bad, row['attention_rows']))
        bad = {k: v.clone() for k, v in data.items()}; bad['scores'][0, 0] = float('nan')
        mutants.append((bad, row['attention_rows']))
        mutants.append(({k: v for k, v in data.items() if k != 'clean'}, row['attention_rows']))
        wrong_rows = copy.deepcopy(row['attention_rows']); wrong_rows[0][1] -= 1
        mutants.append((data, wrong_rows))
        for bad, rows in mutants:
            try: check_case(bad, reference, c['answer_ids'], rows, p['expected_attention_rows'], p['resolution_nat'])
            except ValueError: mutation_count += 1
            else: raise ValueError('non-discriminating reducer mutation')
    return {'qualified': True, 'timing_claim': False, 'cases': results,
        'mutation_rejections': mutation_count, 'resources': r['resources'],
        'maximum_error_nat': max(v for c in results for v in c['errors_nat'].values()),
        'capture': str(capture), 'capture_manifest_sha256': digest(capture / 'manifest.json'),
        'guard': {'log': str(guard_log), 'status': str(guard_status), 'census': str(guard_census),
                  'status_sha256': digest(guard_status), 'census_sha256': digest(guard_census),
                  'samples': len(samples), 'bound_capture': str(capture), 'bound_frozen': str(frozen)},
        'claim_limit': 'Static development singleton-map expressibility without saved deep prefixes; not complete application, public path, speedup, capacity or adaptive decision equivalence.'}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--capture', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--guard-log', type=Path, required=True)
    a = ap.parse_args()
    summary = reduce(a.capture, a.guard_log)
    out = snapshot(a.out, [a.guard_log, a.guard_log.with_suffix('.status.json'), a.guard_log.with_suffix('.census.jsonl')])
    for name in ('status', 'census'):
        if digest(summary['guard'][name]) != summary['guard'][name + '_sha256']:
            raise ValueError('guard changed during audit')
    write_json(out / 'summary.json', summary); seal(out)
    print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}))
