"""Read sealed R9-1 captures, compare repeats, and mutate copies of REAL evidence."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import torch

from evidence import digest, seal, snapshot, verify, write_json
from reduce import equal_tree, reduce_capture, reduce_wire_capture, reduce_wire_case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--first', type=Path, required=True)
    ap.add_argument('--second', type=Path, required=True)
    ap.add_argument('--stepwise', type=Path, required=True)
    ap.add_argument('--bundled', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    captures = [a.first, a.second, a.stepwise, a.bundled]
    for capture in captures:
        verify(capture)
    out = snapshot(a.out)
    results = {str(p): json.loads((p / 'result.json').read_text()) for p in captures}
    first, second = results[str(a.first)], results[str(a.second)]
    reductions = {'first': reduce_capture(a.first), 'second': reduce_capture(a.second),
                  'stepwise': reduce_wire_capture(a.stepwise, a.first), 'bundled': reduce_wire_capture(a.bundled, a.first)}
    repeat = []
    for one, two in zip(first['rows'], second['rows']):
        same_key = (one['case_id'], one['cut']) == (two['case_id'], two['cut'])
        p = torch.load(a.first / one['tensors'], map_location='cpu', weights_only=True)
        q = torch.load(a.second / two['tensors'], map_location='cpu', weights_only=True)
        repeat.append({'case_id': one['case_id'], 'cut': one['cut'], 'same_key': same_key, 'all_saved_tensors_exact': equal_tree(p, q)})
    # A successful real row is a prerequisite, so an always-failing reducer
    # cannot pass these negative-control checks vacuously.
    wire_row = results[str(a.stepwise)]['rows'][0]
    values = torch.load(a.stepwise / wire_row['tensors'], map_location='cpu', weights_only=True)
    ref = torch.load(a.first / f'gpt2_{wire_row["case_id"]:02d}_{wire_row["cut"]:02d}.pt', map_location='cpu', weights_only=True)
    length = values['identity'].shape[1]
    if not all(reduce_wire_case(wire_row, values, ref, cut=wire_row['cut'], length=length).values()):
        raise RuntimeError('unmodified evidence does not pass')
    mutations = []
    for name in ('wrong_resume', 'empty_resume', 'missing_B', 'full_prefix_executed', 'close_leak', 'park_noop'):
        row, mutated = copy.deepcopy(wire_row), copy.deepcopy(values)
        if name == 'wrong_resume':
            mutated['donor_all_channels'].fill_(123)
        elif name == 'empty_resume':
            mutated['donor_first_half_channels'] = torch.empty(0)
        elif name == 'missing_B':
            del mutated['B']
        elif name == 'full_prefix_executed':
            row['visits']['identity'] = list(range(12))
        elif name == 'close_leak':
            row['observations']['closed']['donor_entries'] = 1
        else:
            row['observations']['parked']['device_bytes'] = row['observations']['parked']['host_bytes']
        try:
            checks = reduce_wire_case(row, mutated, ref, cut=row['cut'], length=length)
            mutations.append({'mutation': name, 'rejected': not all(checks.values()),
                              'failed_checks': [k for k, v in checks.items() if not v]})
        except KeyError as exc:
            mutations.append({'mutation': name, 'rejected': True, 'missing_field': str(exc)})
    task_effects = []
    for cut in (3, 6, 9):
        rows = [r for r in first['rows'] if r['cut'] == cut]
        for update in ('donor_all_channels', 'donor_first_half_channels'):
            effects = [r['task_deltas'][update] - r['task_deltas']['corrupt'] for r in rows]
            task_effects.append({'cut': cut, 'update': update, 'cases': len(effects), 'effects': effects,
                                'mean': statistics.mean(effects), 'positive': sum(v > 0 for v in effects)})
    report = {'schema': 'r9-reference-audit/1', 'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in captures],
              'qualification': {k: {'qualified': v['qualified'], 'rows': len(v['rows'])} for k, v in reductions.items()},
              'repeat': repeat, 'real_artifact_mutations': mutations, 'task_effects': task_effects,
              'recipient_host_bytes': sorted({r['parked']['host_bytes'] for r in first['rows']}),
              'scope': 'reference and competent baseline qualified; no Djinn/C2/C3/performance/capacity result'}
    report['passed'] = (all(v['qualified'] for v in reductions.values()) and len(repeat) == 48
        and all(r['same_key'] and r['all_saved_tensors_exact'] for r in repeat) and all(m['rejected'] for m in mutations))
    write_json(out / 'audit.json', report)
    seal(out)
    print(json.dumps({k: v for k, v in report.items() if k not in ('repeat', 'task_effects', 'inputs')}))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
