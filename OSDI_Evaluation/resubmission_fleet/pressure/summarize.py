"""Offline S3 re-reduction; incomplete cohorts never become latency speedups."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fleet_common import REPO, capture, digest, seal, verify, write_json
from r9s_histories import extract_incumbent
from r9s_schedule import check_gate
from r9s_stage_gate import launcher_gate, oracle_gate
from r9s_pressure import baseline_timed_gate, matrix, read, require
from reduce_cell import compare_delivered_vectors, public_delivery_audit, reuse_numerical_scores


def public_timing_breakdown(report):
    """Disjoint serial wall intervals, not GPU-kernel or DMA measurements."""
    visits, operations = 0., dict(request=0., park=0., restore=0., close=0.)
    for row in report['rows']:
        duration = row['visit_with_phase_and_close_ms'] / 1000
        visits += duration
        parts = {'request': row.get('request_ms', 0.) / 1000}
        intervals = [(row['submitted_at'], row['response_at'])] if 'request_ms' in row else []
        if intervals:
            require(math.isclose(intervals[0][1] - intervals[0][0], parts['request'], abs_tol=1e-6),
                    'request timestamps differ from duration')
        for phase in ('park', 'restore', 'close'):
            parts[phase] = row[phase + '_ended_at'] - row[phase + '_started_at'] if phase + '_started_at' in row else 0.
            if phase + '_started_at' in row:
                intervals.append((row[phase + '_started_at'], row[phase + '_ended_at']))
        intervals.sort()
        require(all(a[1] <= b[0] + 1e-6 for a, b in zip(intervals, intervals[1:])),
                'serial operation intervals overlap')
        require(all(math.isfinite(v) and v >= 0 for v in parts.values()) and sum(parts.values()) <= duration + 1e-6,
                'operation intervals exceed serial visit duration')
        for key, value in parts.items():
            operations[key] += value
    barriers = sum(r['observation_ended_at'] - r['work_ended_at'] for r in report['round_timings'])
    total = report['cohort_s']
    require(math.isfinite(total) and total > 0 and barriers >= 0 and visits + barriers <= total + 1e-6,
            'visits/barriers exceed cohort')
    return {'cohort_wall_s': total, 'serial_visit_wall_s': visits, 'within_visit_operations_wall_s': operations,
            'other_visit_wall_s': visits - sum(operations.values()), 'round_barrier_wall_s': barriers,
            'other_cohort_wall_s': total - visits - barriers,
            'scope': 'disjoint serial host-wall accounting; API wait includes backend work; phase wait is not pure DMA',
            'gpu_compute_or_transfer_time_isolated': False}


def summarize_cells(rows):
    """Pure accounting over already revalidated cells, not producer pass flags."""
    planned = matrix()
    require(len(rows) <= len(planned), 'extra cells')
    for index, row in enumerate(rows):
        require(row['cell'] == planned[index], 'missing, reordered or duplicate cell')
        n, completed, seconds = row['cell']['n'], row['complete_correct_sessions'], row['cohort_s']
        require(type(completed) is int and 0 <= completed <= n, 'bad completion denominator')
        require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, 'bad cohort timing')
    result = {'schema': 'r9s-pressure-summary/1', 'scheduled_cells': len(planned),
              'revalidated_cells': len(rows), 'complete_matrix': len(rows) == len(planned),
              'offered_sessions_in_revalidated_cells': sum(r['cell']['n'] for r in rows),
              'complete_correct_sessions': sum(r['complete_correct_sessions'] for r in rows),
              'cells': rows, 'comparisons': [], 'service_objective': None,
              'scope': 'instrumented fixed-work cohorts; no SLO, arrival-rate, maximum-density or novelty conclusion'}
    # A stopped campaign must not silently select its favorable completed prefix.
    if not result['complete_matrix']:
        result['comparison_withheld_reason'] = 'matrix incomplete; report attempts without selected-subset ratios'
        return result
    book = {(r['cell']['block'], r['cell']['context'], r['cell']['n'], r['cell']['arm']): r for r in rows}
    for context in (512, 8192):
        for n in (8, 80):
            for arm in ('djinn_resident', 'djinn_park'):
                pairs, incomplete = [], []
                for block in range(3):
                    left, right = (book[block, context, n, a] for a in (arm, 'incumbent_lmcache'))
                    if left['complete_correct_sessions'] != n or right['complete_correct_sessions'] != n:
                        incomplete.append(block)
                        continue
                    pairs.append({'block': block, 'djinn_seconds': left['cohort_s'],
                                  'incumbent_seconds': right['cohort_s'],
                                  'djinn_over_incumbent': left['cohort_s'] / right['cohort_s']})
                comparison = {'context': context, 'n': n, 'djinn_arm': arm,
                              'incomplete_blocks': incomplete, 'eligible': not incomplete}
                if not incomplete:
                    ratios = [p['djinn_over_incumbent'] for p in pairs]
                    comparison.update(pairs=pairs, ratio_geomean=statistics.geometric_mean(ratios),
                                      ratio_min=min(ratios), ratio_max=max(ratios),
                                      interpretation='Djinn/incumbent cohort seconds; above 1 means Djinn slower',
                                      statistical_significance_established=False)
                else:
                    comparison['reason'] = 'at least one matched cohort unfinished; no latency ratio for this profile'
                result['comparisons'].append(comparison)
    return result


def audit(campaign):
    """Re-read sealed raw histories, vectors, scores and launcher observations."""
    campaign = Path(campaign)
    verify(campaign)
    protocol = read(campaign / 'protocol.json')
    require(protocol['matrix'] == matrix(), 'matrix differs from selected protocol')
    gate = Path(protocol['workload_gate'])
    require(check_gate(gate, 'workload') == protocol['workload_gate_manifest_sha256'], 'workload gate changed')
    spec = read(gate / 'input.json')
    journal = [json.loads(line) for line in (campaign / 'events.jsonl').read_text().splitlines()]
    saved = read(campaign / ('failure.json' if (campaign / 'failure.json').exists() else 'result.json'))
    attempted = saved.get('attempted_cells', saved.get('results', []))
    rows = []
    for index, record in enumerate(attempted):
        cell = record['cell']
        require(index < len(matrix()) and cell == matrix()[index], 'attempt order/identity differs')
        name = f'b{cell["block"]}_c{cell["context"]}_n{cell["n"]}_{cell["arm"]}'
        require(record['name'] == name, 'cell name differs')
        if not record.get('completed'):
            require(index == len(attempted) - 1 and (campaign / 'failure.json').exists(), 'skipped incomplete cell')
            break
        acquired = campaign / name
        verify(acquired)
        require(digest(acquired / 'manifest.json') == record['acquisition_manifest_sha256'], 'acquisition changed')
        source = read(acquired / 'source_manifest.json')
        census = [json.loads(line) for line in (campaign / 'logs' / (name + '.census.jsonl')).read_text().splitlines()]
        launcher_gate(read(campaign / 'logs' / (name + '.status.json')), census, acquired, REPO, source['invocation'])
        for item in source['files']:
            if Path(item['original']).suffix == '.py':
                require(protocol['frozen_sources'].get(item['original']) == item['sha256'], 'executed Python outside source freeze')
        entries = [e for e in journal if e.get('kind') == 'cell_completed' and e.get('name') == name]
        require(len(entries) == 1 and {k: v for k, v in entries[0].items() if k not in ('kind', 't')} == record,
                'completed cell differs from durable journal')
        refcell = spec['contexts'][str(cell['context'])]
        native = REPO / refcell['acquisitions']['reference']['capture']
        reference = read(native / 'reference.json')
        native_scores = read(REPO / refcell['oracles']['reference']['capture'] / 'scores.json')
        report = read(acquired / 'client_report.json')
        if cell['arm'].startswith('djinn_'):
            delivery = public_delivery_audit(report, reference, native_scores, cell['n'])
            vectors = compare_delivered_vectors(report, acquired, native)
            require(delivery['valid_capture'] and vectors['qualified'], 'actual public output/lifetime gate failed')
            complete = delivery['pilot']['complete_correct_sessions']
            details = {'errors': delivery['pilot']['errors'], 'worker_observations': report.get('observations', {}),
                       'timing': public_timing_breakdown(report)}
        else:
            fixture = read(campaign / 'fixtures' / f'c{cell["context"]}_n{cell["n"]}.json')
            events = [json.loads(line) for line in (acquired / 'events.jsonl').read_text().splitlines()]
            histories = baseline_timed_gate(fixture, report, read(acquired / 'ready.json'), events)
            oracle = Path(record['oracle'])
            verify(oracle)
            if record.get('fresh_fp32_acquisition') is True:
                require(oracle == campaign / ('fp32_' + name), 'fresh oracle outside expected acquisition')
                oracle_status = read(campaign / 'logs' / ('fp32_' + name + '.status.json'))
                oracle_census = [json.loads(line) for line in (campaign / 'logs' / ('fp32_' + name + '.census.jsonl')).read_text().splitlines()]
                launcher_gate(oracle_status, oracle_census, oracle, REPO, read(oracle / 'source_manifest.json')['invocation'])
                oracle_gate(histories, read(oracle / 'scores.json'), read(oracle / 'input.json'),
                            read(oracle / 'environment.json'))
            else:
                baseline = REPO / refcell['acquisitions']['incumbent_lmcache']['capture']
                require(oracle == REPO / refcell['oracles']['incumbent_lmcache']['capture'], 'wrong reused oracle')
                original = extract_incumbent(reference['fixture'], read(baseline / 'client_report.json'))
                require(reuse_numerical_scores(histories, original, read(oracle / 'scores.json'))['complete'], 'reused scores do not cover actual histories')
            complete = cell['n']
            details = {'phase_observations': report['phase_observations'],
                       'fresh_fp32_acquisition': record['fresh_fp32_acquisition']}
        require(complete == record['complete_correct_sessions'] and report['cohort_s'] == record['cohort_s'],
                'summary completion/timing differs from raw evidence')
        rows.append(dict(cell=cell, name=name, complete_correct_sessions=complete,
                         cohort_s=report['cohort_s'], details=details))
    result = summarize_cells(rows)
    result.update(campaign=str(campaign), campaign_manifest_sha256=digest(campaign / 'manifest.json'),
                  failed_attempts_preserved=saved.get('attempted_cells', []),
                  workload_gate_manifest_sha256=protocol['workload_gate_manifest_sha256'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = capture(args.out, extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
    try:
        write_json(out / 'summary.json', audit(args.campaign.resolve()))
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc)})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    main()
