"""Validate matched off/on/off captures before reporting observer overhead."""
import argparse
import copy
import json
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.dormancy.reduce_cohort_wire_probe import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', required=True)
    args = parser.parse_args()
    directory = Path(args.directory)
    results = {}
    for arm in ('combined', 'original'):
        reports = [json.loads((directory/f'{arm}_{mode}.json').read_text())
                   for mode in ('before','observed','after')]
        normalized = copy.deepcopy(reports)
        for report in normalized:
            report['environment'].pop('DJINN_RESIDENT_PROFILE_PATH', None)
        checks = [compare(normalized[0], r) for r in normalized]
        if not all(r['numerical_gate'] and all(c['max_abs'] == 0 for c in r['logit_comparisons']) for r in checks):
            raise ValueError('observer/controls fail numerical gate')
        if not all(r['cells'][0]['batch_sizes'] == checks[0]['cells'][0]['batch_sizes'] for r in checks):
            raise ValueError('batching changed with observer')
        cells = [r['cells'][0] for r in checks]
        values = {}
        for key in ('initial_p99_seconds','resumed_p99_seconds','p99_seconds'):
            before, observed, after = [c[key] for c in cells]
            values[key] = dict(before=before, observed=observed, after=after,
                observer_delta_fraction=observed/((before+after)/2)-1,
                control_drift_fraction=after/before-1)
        request_drift = []
        for turn in range(len(reports[0]['cells'][0]['turns'])):
            triples = [r['cells'][0]['turns'][turn]['responses'] for r in reports]
            request_drift.append({'turn': turn,
                'control_max_request_delta_seconds': max(abs(a['seconds']-b['seconds'])
                    for a,b in zip(triples[0],triples[2])),
                'mean_request_seconds': [sum(r['seconds'] for r in responses)/len(responses)
                                         for responses in triples]})
        results[arm] = {'request_order_sensitivity': request_drift,
                        'matched_numerical_gate': True, 'exact_logits_within_arm': True, 'latencies': values,
                        'batch_sizes': cells[0]['batch_sizes'],
                        'scope': 'off/on/off screening; not confidence intervals'}
    (directory/'observer_overhead.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
