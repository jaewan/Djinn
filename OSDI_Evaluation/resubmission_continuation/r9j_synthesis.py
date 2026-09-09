"""Claim-sized R9-J result, reconstructed from independent audits and raw rows."""
import argparse
import json
from pathlib import Path
import statistics
from evidence import REPO, digest, seal, snapshot, verify, write_json
from headroom_observations import observed_gpu_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); root = REPO/'artifacts/resubmission'
    names = {'screen': '20260908_r9j_head_screen_audit_v1',
             'qualification': '20260908_r9j_head_qualification_audit_v3',
             'pilot': '20260908_r9j_pilot_audit_v1',
             'confirmation': '20260908_r9j_confirmation_audit_v1',
             'regression': '20260908_r9j_regressions_audit_v2',
             'kv': '20260908_r9j_regressions_kv_v2',
             'cpu': '20260908_r9j_final_cpu_v1'}
    values, identities = {}, {}
    for key, name in names.items():
        p = root/name; verify(p)
        file = 'command.json' if key == 'cpu' else 'result.json' if key == 'kv' else 'summary.json'
        values[key] = json.loads((p/file).read_text())
        identities[key] = {'path': str(p), 'manifest_sha256': digest(p/'manifest.json')}
    for key in ('qualification', 'pilot', 'confirmation', 'regression', 'kv'):
        if not values[key]['qualified']: raise ValueError('failed '+key+' gate')
    if values['cpu']['returncode'] != 0 or not values['screen']['scientific_screen_pass']:
        raise ValueError('CPU/scientific gate failed')
    arms = values['confirmation']['arms']
    if len(arms) != 10 or any(not r['numerically_resolved'] or not r['scientific']['passes_task_criterion'] for r in arms):
        raise ValueError('confirmation task/precision incomplete')
    rows, costs, backing = [], [], []
    for block in range(5):
        pair = {r['arm']: r for r in arms if r['block'] == block}
        if set(pair) != {'djinn', 'nnsight'}: raise ValueError('missing paired arm')
        rows.append({'block': block, **{arm+'_ms': r['complete_analysis_ms'] for arm, r in pair.items()},
                     'ratio': pair['djinn']['complete_analysis_ms']/pair['nnsight']['complete_analysis_ms']})
        for arm, r in pair.items():
            capture = Path(r['capture']); verify(capture)
            if digest(capture/'manifest.json') != r['manifest_sha256']: raise ValueError('audit/capture mismatch')
            raw = json.loads((capture/'result.json').read_text())
            if arm == 'djinn':
                reported = []
                for row in raw['rows']:
                    replies = [row['donor'], row['recipient'], *row['outputs'].values()]
                    reported.append(sum(reply['metrics']['executor_time_ms'] for reply in replies))
                    backing.append(sum(row[key]['metrics']['continuation']['tensor_bytes'] for key in ('donor', 'recipient')))
                    if any(reply['metrics']['continuation']['start_layer'] != 0 for reply in row['outputs'].values()):
                        raise ValueError('unexpected retained deep-prefix use')
                costs.append({'block': block, 'mean_case_ms': statistics.mean(row['elapsed_ms'] for row in raw['rows']),
                    'mean_reported_executor_ms': statistics.mean(reported),
                    'mean_other_endpoint_ms': statistics.mean(row['elapsed_ms']-t for row, t in zip(raw['rows'], reported)),
                    'interpretation': 'unattributed endpoint remainder, not pure RPC or causal bottleneck attribution'})
    regression_memory = []
    for arm in values['regression']['arms']:
        path = Path(arm['path']); verify(path)
        raw = json.loads((path/'result.json').read_text())
        memory = observed_gpu_memory(raw['rows'], nn=False)
        if not memory['observed_ceiling_pass'] or not memory['djinn_registration_and_between_request_peak_complete']:
            raise ValueError('final regression startup peak not covered/in budget')
        regression_memory.append({'model': arm['model'], 'memory': memory})
    result = {'disposition': 'NARROW', 'strong_resubmission_core_established': False,
        'inputs': identities, 'confirmation_blocks': rows,
        'confirmation_geomean_djinn_over_nnsight': statistics.geometric_mean(r['ratio'] for r in rows),
        'confirmation_ratio_range': [min(r['ratio'] for r in rows), max(r['ratio'] for r in rows)],
        'quality_cases_per_arm_per_block': 48,
        'confirmation_max_effect_error_nat': max(r['precision']['maximum_effect_error'] for r in arms),
        'scientific_effects': arms[0]['scientific'], 'selected_heads': arms[0]['selection'],
        'gpu_live_peak_bytes': {arm: [min(r['resources']['cumulative_peak_allocated'] for r in arms if r['arm'] == arm),
                                     max(r['resources']['cumulative_peak_allocated'] for r in arms if r['arm'] == arm)] for arm in ('djinn', 'nnsight')},
        'retained_bytes_per_case': [min(backing), max(backing)], 'deep_prefixes_needed_by_selected_algorithm': False,
        'cost_partition': costs, 'final_regression_memory': regression_memory,
        'capacity_or_pressure_advantage': False, 'complete_or_novel_circuit_claim': False,
        'c3': 'new producer reuses continuation/store lifecycle; KV backing remains distinct. No developer-effort or system-level reuse advantage measured.',
        'performance_scope': 'Five unpooled fresh-process pairs, fixed application and selected algorithms. Wide variation retained; no universal optimality, pure-RPC tax, or cause of between-block drift established.',
        'decision': 'Keep the stronger bounded implementation/application evidence; stop this map as a C2/E5 advantage candidate. Do not promote old abstract claims or fund cloud scaling from this result. A new core experiment requires useful retained-state demand plus a capable comparator, not more slot tuning.'}
    out = snapshot(a.out); write_json(out/'summary.json', result); seal(out)
    print(json.dumps({k: result[k] for k in ('disposition', 'strong_resubmission_core_established',
        'confirmation_geomean_djinn_over_nnsight', 'confirmation_ratio_range', 'gpu_live_peak_bytes', 'retained_bytes_per_case')}))


if __name__ == '__main__': main()
