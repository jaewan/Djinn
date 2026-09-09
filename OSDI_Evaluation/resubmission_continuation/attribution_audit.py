"""Independent R9-F1 saved-output, policy observation and complete-matrix audit."""
import argparse
import copy
import json
import math
from pathlib import Path
import shlex
import statistics
import torch
from evidence import snapshot, seal, verify, digest, write_json

CRITICAL = {'attribution_run.py', 'attribution_policy.py', 'attribution_protocol.json',
            'comparison_run.py', 'evidence.py', 'run_guarded.py'}


def campaign_audit(path, captures):
    verify(path)
    plan = json.loads((path / 'planned_commands.json').read_text())
    result = json.loads((path / 'campaign.json').read_text())
    checks = {'completed': result['completed'] and 'error' not in result,
        'frozen_commands': result['planned_sha256'] == digest(path / 'planned_commands.json'),
        'ordered_captures': [Path(j['capture']).resolve() for j in plan] == [p.resolve() for p in captures],
        'all_executed': [(r['index'], r['name'], r['returncode']) for r in result['executions']]
            == [(i, j['name'], 0) for i, j in enumerate(plan)]}
    guards = []
    for j in plan:
        cmd = shlex.split(j['cmd']); log = Path(cmd[cmd.index('--log') + 1])
        status_path, census_path = log.with_suffix('.status.json'), log.with_suffix('.census.jsonl')
        status = json.loads(status_path.read_text())
        census = [json.loads(line) for line in census_path.read_text().splitlines()]
        checks[j['name']] = (status['returncode'] == 0 and status['failure'] is None
            and status['exclusive_host'] and not status['final_gpu_census']
            and bool(census) and not any(x['foreign'] for x in census)
            and status['command'] == cmd[cmd.index('--') + 1:])
        guards.append({'status': str(status_path), 'sha256': digest(status_path),
                       'census': str(census_path), 'census_sha256': digest(census_path)})
    return {'path': str(path), 'manifest_sha256': digest(path / 'manifest.json'), 'checks': checks, 'guards': guards}


def row_checks(row, output, target, env):
    c = {'output': output.shape == target.shape and output.dtype == target.dtype
         and bool(torch.isfinite(output).all()) and torch.equal(output, target),
         'time': isinstance(row['elapsed_ms'], (int, float)) and math.isfinite(row['elapsed_ms']) and row['elapsed_ms'] > 0,
         'gpu': 0 < row['resources']['cuda_peak_allocated'] <= 40 * 1024**3,
         'host': 0 < row['resources']['VmHWM'] <= 112 * 1024**3}
    if env['mode'] == 'qualify':
        obs = row['observation']; copies = obs['copies']; opt = env['model'] == 'opt'
        c['full_trace'] = row['visits'] == list(range(48 if opt else 12))
        c['weight_movement'] = bool(copies) and all(x['bytes'] > 0 for x in copies) if opt else not copies
        c['pinning'] = all(type(x['source_pinned']) is bool and x['source_pinned'] == env['policy'].startswith('pinned') for x in copies)
        clear = env['policy'] not in ('no_clear', 'pinned_no_clear')
        c['cache_clear'] = obs['cache_clear_calls'] > 0 if opt and clear else obs['cache_clear_calls'] == 0
    else:
        c['no_timed_observer'] = row['observation'] is None and row['visits'] == []
    return c


def reduce_capture(path):
    verify(path)
    env = json.loads((path / 'environment.json').read_text()); protocol = json.loads((path / 'protocol.json').read_text())
    identities = json.loads((path / 'inputs.json').read_text()); raw = json.loads((path / 'result.json').read_text())
    for info in identities.values():
        p = Path(info['path']); verify(p)
        if digest(p / 'manifest.json') != info['sha256']: raise ValueError('input identity drift')
    scope, reference = [Path(identities[k]['path']) for k in ('scope', 'reference')]
    p = json.loads((scope / 'protocol.json').read_text())
    expected = ([(True, i) for i in protocol['warmup_case_ids']] if env['mode'] == 'pilot' else [])
    expected += [(False, i) for i in protocol['qualification_case_ids' if env['mode'] == 'qualify' else 'pilot_case_ids']]
    coverage = [(r['warmup'], r['case_id']) for r in raw['rows']] == expected
    rows, controls = [], []
    for r in raw['rows']:
        output = torch.load(path / r['file'], map_location='cpu', weights_only=True)
        target = torch.load(reference / f'{env["model"]}_{r["case_id"]:02d}_{p["cuts_zero_based"][0]:02d}.pt', map_location='cpu', weights_only=True)['native_B']
        checks = row_checks(r, output, target, env)
        rows.append({'case_id': r['case_id'], 'warmup': r['warmup'], 'checks': checks})
        mutations = ['output', 'time', 'resource']
        if env['mode'] == 'qualify':
            mutations += ['trace', 'clear']
            if env['model'] == 'opt': mutations += ['copies', 'pin']
        else: mutations += ['observer']
        for name in mutations:
            mutated = copy.deepcopy(r); value = output
            if name == 'output': value = output.clone() + 1
            elif name == 'time': mutated['elapsed_ms'] = -1
            elif name == 'resource': mutated['resources']['cuda_peak_allocated'] = 999 * 1024**3
            elif name == 'trace': mutated['visits'] = []
            elif name == 'clear': mutated['observation']['cache_clear_calls'] = 0 if r['observation']['cache_clear_calls'] else 1
            elif name == 'copies': mutated['observation']['copies'] = []
            elif name == 'pin': mutated['observation']['copies'][0]['source_pinned'] = not mutated['observation']['copies'][0]['source_pinned']
            else: mutated['observation'] = {}
            rejected = not all(row_checks(mutated, value, target, env).values())
            controls.append({'case_id': r['case_id'], 'name': name, 'rejected': rejected})
    ok = raw['completed'] and 'error' not in raw and coverage and all(all(r['checks'].values()) for r in rows) and all(c['rejected'] for c in controls)
    sources = json.loads((path / 'source_manifest.json').read_text())['files']
    return {'path': str(path), 'manifest_sha256': digest(path / 'manifest.json'), 'environment': env,
        'protocol_sha256': digest(path / 'protocol.json'), 'inputs': identities, 'rows': rows, 'mutations': controls,
        'sources': {x['original']: x['sha256'] for x in sources if Path(x['original']).name in CRITICAL or '/site-packages/' in x['original']},
        'placement': json.loads((path / 'placement.json').read_text())['device_map'],
        'copy_bytes': [sum(x['bytes'] for x in r['observation']['copies']) for r in raw['rows']] if env['mode'] == 'qualify' else [],
        'coverage': coverage, 'qualified': ok}, raw, protocol


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--captures', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--individual', action='store_true')
    ap.add_argument('--campaign', type=Path)
    a = ap.parse_args()
    if a.captures is None:
        if a.campaign is None: ap.error('--captures or --campaign required')
        a.captures = [Path(j['capture']) for j in json.loads((a.campaign / 'planned_commands.json').read_text())]
    torch.set_num_threads(1); out = snapshot(a.out)
    pairs = [reduce_capture(p) for p in a.captures]; protocol = pairs[0][2]
    envs = [x[0]['environment'] for x in pairs]; mode = envs[0]['mode']
    keys = [(e['model'], e['frontend'], e['policy'], e['block']) for e in envs]
    blocks = range(protocol['blocks']) if mode == 'pilot' else (0,)
    expected = {(m, f, p, b) for m in protocol['model_kinds'] for f in protocol['frontends'] for p in protocol['policies'] for b in blocks}
    checks = {'all_captures_qualified': all(x[0]['qualified'] for x in pairs),
        'single_mode': all(e['mode'] == mode for e in envs),
        'common_protocol': len({x[0]['protocol_sha256'] for x in pairs}) == 1,
        'common_execution_sources': len({json.dumps(x[0]['sources'], sort_keys=True) for x in pairs}) == 1,
        'pinned_environment': all(e['versions'] == {'torch': '2.8.0+cu128', 'transformers': '5.15.0', 'accelerate': '1.14.0', 'nnsight': '0.7.0'} for e in envs),
        'distinct_capture_keys': len(keys) == len(set(keys)),
        'matrix': a.individual or set(keys) == expected}
    for model in {e['model'] for e in envs}:
        members = [x[0] for x in pairs if x[0]['environment']['model'] == model]
        checks[model + '_common_inputs'] = len({json.dumps(x['inputs'], sort_keys=True) for x in members}) == 1
        checks[model + '_common_placement'] = len({json.dumps(x['placement'], sort_keys=True) for x in members}) == 1
        if mode == 'qualify':
            checks[model + '_common_copy_volume'] = len({v for x in members for v in x['copy_bytes']}) == 1
    campaign = campaign_audit(a.campaign, a.captures) if a.campaign else None
    checks['guarded_campaign'] = bool(campaign and all(campaign['checks'].values())) if not a.individual else campaign is None or all(campaign['checks'].values())
    cells = []
    for audit, raw, _ in pairs:
        e = audit['environment']; rs = [r for r in raw['rows'] if not r['warmup']]
        cells.append({'model': e['model'], 'frontend': e['frontend'], 'policy': e['policy'], 'block': e['block'],
            'mean_ms': statistics.mean(r['elapsed_ms'] for r in rs),
            'elapsed_ms': [r['elapsed_ms'] for r in rs],
            'peak_gpu_gib': max(r['resources']['cuda_peak_allocated'] for r in rs) / 1024**3,
            'peak_host_hwm_gib': max(r['resources']['VmHWM'] for r in rs) / 1024**3,
            'warm_rss_gib': [r['resources']['VmRSS'] / 1024**3 for r in rs]})
    summary = {'arms': [x[0] for x in pairs], 'campaign': campaign, 'checks': checks, 'qualified': all(checks.values()),
        'cells': cells if mode == 'pilot' else [], 'scope': 'Local forward factorial. Qualification elapsed times are not pilot observations.'}
    write_json(out / 'summary.json', summary); seal(out)
    print(json.dumps({'qualified': summary['qualified'], 'checks': checks, 'arms': len(pairs),
                      'rows': sum(len(x[0]['rows']) for x in pairs), 'mutations': sum(len(x[0]['mutations']) for x in pairs)}))
    return 0 if summary['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
