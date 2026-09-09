"""R9-D post-acquisition arithmetic and numerical characterization, not a new gate.

Recompute campaign arithmetic directly from raw rows without importing its
reducer. Recompute batch task effects and CPU hook-probe outcomes from tensors.
No fitted epsilon, new timed measurements, or publication acceptance follows.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import torch
from evidence import REPO, snapshot, seal, verify, digest, write_json


def read(path, name='result.json'):
    verify(path)
    return json.loads((path / name).read_text())


def characterize_batch(path):
    raw = read(path)
    identities = json.loads((path / 'inputs.json').read_text())
    scope = Path(identities['scope']['path']); verify(scope)
    if digest(scope / 'manifest.json') != identities['scope']['sha256']:
        raise ValueError('scope identity drift')
    cases = {c['id']: c for c in json.loads((scope / 'cases.json').read_text())}
    rows = []
    for row in raw['rows']:
        values = torch.load(path / row['file'], weights_only=True, map_location='cpu')
        case = cases[row['case_id']]
        deltas = {name: [float(x[i, -1, case['a_id']].float() - x[i, -1, case['b_id']].float()) for i in range(3)]
                  for name, x in values.items() if name in ('single', 'batch', 'full_batch')}
        if deltas != row['task_deltas']:
            raise ValueError('recorded task deltas do not reproduce')
        batch, single = values['batch'], values['single']
        effects = {name: [v[1] - v[0], v[2] - v[0]] for name, v in deltas.items()}
        rows.append({'case_id': row['case_id'], 'cut': row['cut'],
            'same_checkpoint_replay_exact': torch.equal(batch, values['replay']),
            'original_single_exact': torch.equal(batch, single),
            'max_logit_abs': float((batch.float() - single.float()).abs().max()),
            'argmax_positions_changed': int((batch.argmax(-1) != single.argmax(-1)).sum()),
            'positions': int(batch.shape[0] * batch.shape[1]), 'effects': effects,
            'strict_effect_sign_flips': [i for i in range(2) if effects['batch'][i] * effects['single'][i] < 0],
            'effect_sign_changes_including_zero': [i for i in range(2) if
                ((effects['batch'][i] > 0) - (effects['batch'][i] < 0)) !=
                ((effects['single'][i] > 0) - (effects['single'][i] < 0))],
            'max_effect_abs_change': max(abs(effects['batch'][i] - effects['single'][i]) for i in range(2)),
            'one_batched_suffix_weight_bytes': row['weight_bytes']})
    cells = []
    for cut in sorted({r['cut'] for r in rows}):
        selected = [r for r in rows if r['cut'] == cut]
        cells.append({'cut': cut, 'cases': len(selected),
            'replay_exact': sum(r['same_checkpoint_replay_exact'] for r in selected),
            'cross_batch_exact': sum(r['original_single_exact'] for r in selected),
            'max_logit_abs': max(r['max_logit_abs'] for r in selected),
            'max_effect_abs_change': max(r['max_effect_abs_change'] for r in selected),
            'strict_effect_sign_flips_of_32': sum(len(r['strict_effect_sign_flips']) for r in selected),
            'effect_sign_changes_including_zero_of_32': sum(len(r['effect_sign_changes_including_zero']) for r in selected),
            'argmax_positions_changed': sum(r['argmax_positions_changed'] for r in selected),
            'positions': sum(r['positions'] for r in selected),
            'single_batched_suffix_gib': sorted({r['one_batched_suffix_weight_bytes'] / 1024**3 for r in selected})})
    return {'path': str(path), 'rows': rows, 'cells': cells,
        'scope': 'Descriptive numerical sensitivity, not evidence that changed weak effects are harmless; no tolerance selected.'}


def characterize_ring(path):
    raw = read(path); rows = []
    for row in raw['rows']:
        values = torch.load(path / row['file'], weights_only=True, map_location='cpu')
        exact = torch.equal(values['output'], values['reference'])
        full_exact = torch.equal(values['full_output'], values['full_reference'])
        if exact != row['exact'] or full_exact != row['full_control_exact']:
            raise ValueError('CPU ring producer verdict does not reproduce')
        rows.append({**row, 'recomputed_exact': exact, 'recomputed_full_exact': full_exact})
    return {'path': str(path), 'rows': rows, 'cells': [
        {'slots': slots, 'rows': len(rs := [r for r in rows if r['slots'] == slots]),
         'output_exact': sum(r['recomputed_exact'] for r in rs),
         'native_full_control_exact': sum(r['recomputed_full_exact'] for r in rs),
         'full_bytes': sorted({r['full_bytes'] for r in rs}), 'skip_bytes': sorted({r['skip_bytes'] for r in rs})}
        for slots in (1, 2, 3)],
        'scope': 'Tiny projected OPT, CPU, newer Transformers environment. Raw full-pass order is unqualified; not a production-build or GPU-speed finding.'}


def characterize_campaign(audit_path):
    audit = read(audit_path, 'summary.json')
    if not audit['qualified']: raise ValueError('cannot synthesize an unqualified campaign')
    cells, indexed = [], {}
    raw_by_key = {}
    for arm in audit['arms']:
        raw = read(Path(arm['path']))
        raw_by_key[arm['model'], arm['block'], arm['configuration']] = raw
        for cut in sorted({r['cut'] for r in raw['rows']}):
            rs = [r for r in raw['rows'] if r['cut'] == cut and not r['warmup']]
            cell = {'model': arm['model'], 'block': arm['block'], 'configuration': arm['configuration'], 'cut': cut,
                    'episodes': len(rs), 'mean_ms': sum(r['episode_ms'] for r in rs) / len(rs),
                    'peak_live_gpu_gib': max(r['resources']['cuda_peak_allocated'] for r in rs) / 1024**3,
                    'peak_host_hwm_sum_gib': max(r['resources']['VmHWM'] + r['client_resources']['VmHWM'] for r in rs) / 1024**3}
            key = (arm['model'], arm['block'], arm['configuration'], cut)
            if key in indexed: raise ValueError('duplicate cell')
            indexed[key] = cell; cells.append(cell)
    for cell in audit['cells']:
        key = (cell['model'], cell['block'], cell['configuration'], cell['cut'])
        if not math.isclose(cell['mean_ms'], indexed[key]['mean_ms'], rel_tol=1e-14, abs_tol=1e-10):
            raise ValueError('campaign cell arithmetic differs')
    contrasts = []
    for contrast in audit['contrasts']:
        ratios = [indexed[contrast['model'], b, contrast['left'], contrast['cut']]['mean_ms'] /
                  indexed[contrast['model'], b, contrast['right'], contrast['cut']]['mean_ms'] for b in range(3)]
        geomean = math.prod(ratios) ** (1/3)
        if not math.isclose(geomean, contrast['geomean'], rel_tol=1e-14): raise ValueError('contrast differs')
        contrasts.append({**contrast, 'independently_recomputed': geomean, 'min': min(ratios), 'max': max(ratios)})
    resource_cells = []
    for model, config in sorted({(c['model'], c['configuration']) for c in cells}):
        cs = [c for c in cells if c['model'] == model and c['configuration'] == config]
        resource_cells.append({'model': model, 'configuration': config,
            'peak_live_gpu_gib': max(c['peak_live_gpu_gib'] for c in cs),
            'peak_host_hwm_sum_gib': max(c['peak_host_hwm_sum_gib'] for c in cs)})
    layouts = {(a['model'], a['block'], a['configuration']): a.get('weight_layouts') for a in audit['arms']}
    matching = all(len(layouts['opt', b, 'djinn_matched']) == 1 and
                   layouts['opt', b, 'djinn_matched'] == layouts['opt', b, 'retained_bundled'] for b in range(3))
    if not matching: raise ValueError('Djinn/shared-ring OPT placement differs')
    measured = sum(c['episodes'] for c in cells)
    total = sum(len(r['rows']) for r in raw_by_key.values())
    return {'cells': cells, 'contrasts': contrasts, 'resources': resource_cells,
            'episodes': total, 'measured': measured, 'warmup': total-measured,
            'mutations_rejected': sum(sum(m['rejected'] for m in a['mutations']) for a in audit['arms']),
            'opt_shared_ring_placement_equal': matching,
            'scope': 'Frozen lifecycle endpoint; HWM sum is an upper-bound aggregate of process peaks, not simultaneous unique physical RAM.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); torch.set_num_threads(1); out = snapshot(a.out)
    base = REPO / 'artifacts/resubmission'
    names = ['20260907_r9d_pilot_audit_v1', '20260907_r9d_batch_gpt2_v2', '20260907_r9d_batch_opt_v1',
             '20260907_r9d_nn_ring_raw_tensor_v1', '20260907_r9d_nn_ring_ordered_tensor_v1']
    result = {'inputs': [{'path': str(base / n), 'sha256': digest(base / n / 'manifest.json')} for n in names],
        'campaign': characterize_campaign(base / names[0]),
        'batch': {k: characterize_batch(base / n) for k, n in zip(('gpt2', 'opt'), names[1:3])},
        'ring': {k: characterize_ring(base / n) for k, n in zip(('raw', 'ordered'), names[3:])}}
    write_json(out / 'summary.json', result); seal(out)
    print(json.dumps({'campaign_episodes': result['campaign']['episodes'], 'resources': result['campaign']['resources'],
        'batch_cells': {k: v['cells'] for k, v in result['batch'].items()},
        'ring_cells': {k: v['cells'] for k, v in result['ring'].items()}}))
    return 0


if __name__ == '__main__': raise SystemExit(main())
