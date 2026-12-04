"""Freeze the coarsest calibrated interval before replaying development offers."""
import argparse
import hashlib
import json
from pathlib import Path

import score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration(run, arm, group, oracle, expected):
    client = score.rows(run / 'client.jsonl')
    rows = [row for row in client if row['event'] == 'calibration']
    alone = [row for row in client if row['event'] == 'owner_alone']
    assert len(rows) == len(expected) == 3 and len(alone) == 1
    assert {(r['suffix_tokens'], r['reader_doc'], r['prefix_tokens']) for r in rows} == expected
    trace_path = run / ('deferred-transfers.jsonl' if arm == 'djinn' else 'native-handoff.jsonl')
    windows = [r for r in score.rows(trace_path)
               if r.get('event') == 'handoff_window' and r['owner'].startswith(f'cal-{group}-')]
    assert len(windows) == len(rows)
    for r, window in zip(rows, windows):
        assert r['arm'] == arm and r['group'] == group and r['handoff_granted']
        assert oracle[r['reader_doc'], r['suffix_tokens']] == r['token']
        assert len(window['attempts']) == 1 and window['group_layers'] == group
        attempt = window['attempts'][0]
        assert attempt['layer'] % group == 0 and attempt['reader_tokens'] == r['suffix_tokens']
        assert attempt['free_bytes'] >= attempt['required_bytes'] + attempt['margin_bytes']
        assert attempt['workspace_allowance'] == 512 << 20
        assert attempt['released'] >= attempt['granted']
        assert 0 < r['memory_peak_mb'] <= 512
    passed = all(r['reader_ms'] <= 179 and r['owner_ms'] <= 2582.4 for r in rows)
    passed &= alone[0]['owner_ms'] <= 2582.4
    return {'run': run.name, 'pass': bool(passed), 'cases': rows, 'owner_alone': alone[0],
            'client_sha256': digest(run / 'client.jsonl'), 'trace_sha256': digest(trace_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='recompute without changing the frozen choice')
    args = parser.parse_args()
    score.verify_inputs()
    _, runs = score.ledger(args.results)
    docs = json.loads((score.HERE / 'inputs/quality-dev.json').read_text())['documents']
    examples = sorted((len(q['suffix']), doc, index, len(row['ids']))
                      for doc, row in docs.items() for index, q in enumerate(row['questions']))
    longest = max(docs, key=lambda name: len(docs[name]['ids']))
    last = max(item for item in examples if item[1] == longest)
    cases = (examples[0], examples[-1], last)
    expected = {(length, doc, prefix) for length, doc, _, prefix in cases}
    all_oracles = {(r['doc'], r['q']): r['token']
                   for r in json.loads((score.HERE / 'inputs/isolation-scores.json').read_text())}
    oracle = {(doc, length): all_oracles[doc, q] for length, doc, q, _ in cases}
    evidence = {}
    selected = None
    for group in (4, 2, 1):
        evidence[str(group)] = {}
        for arm in ('djinn', 'hf'):
            key = ('calibration', arm, '24', str(group))
            if key in runs:
                evidence[str(group)][arm] = calibration(runs[key], arm, group, oracle, expected)
        if all(arm in evidence[str(group)] and evidence[str(group)][arm]['pass']
               for arm in ('djinn', 'hf')):
            selected = group
            break
        # A missing native run is permitted only when the Djinn run already
        # proves that this coarser interval cannot be selected.
        if ('hf' not in evidence[str(group)] and
                ('djinn' not in evidence[str(group)] or evidence[str(group)]['djinn']['pass'])):
            raise AssertionError(f'interval {group} needs native calibration')
    result = {'selected_group_layers': selected, 'reader_budget_ms': 179,
              'owner_budget_ms': 2582.4, 'allowance_bytes': 512 << 20,
              'selection_evidence': evidence}
    path = args.results / 'handoff-selection.json'
    if args.verify:
        assert json.loads(path.read_text()) == result, 'frozen choice or calibration evidence changed'
    else:
        assert not path.exists(), 'the interval must be frozen only once'
        path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'selected_group_layers': selected, 'path': str(path)}))


if __name__ == '__main__':
    main()
