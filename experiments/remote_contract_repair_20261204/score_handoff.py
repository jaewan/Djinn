"""Re-score the frozen-interval handoff from CPU receipts and deferred traces."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import score


def timely(row):
    return row['deadline'] is None or row['received'] - row['intended'] <= row['deadline']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_comparative_runs(runs, group):
    required = [(kind, arm, '24', variant)
                for arm in ('djinn', 'hf')
                for kind, variant in (('dispatch', 'concurrent'), ('prototype', str(group)))]
    missing = [key for key in required if key not in runs]
    if missing:
        raise ValueError(f'missing required comparative runs: {missing}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    score.verify_inputs()
    ledger, runs = score.ledger(root)
    selection_path = root / 'handoff-selection.json'
    selection = json.loads(selection_path.read_text())
    group = selection['selected_group_layers']
    assert group in (1, 2, 4)
    require_comparative_runs(runs, group)
    for arms in selection['selection_evidence'].values():
        for arm, evidence in arms.items():
            run = root / evidence['run']
            trace = run / ('deferred-transfers.jsonl' if arm == 'djinn' else 'native-handoff.jsonl')
            assert digest(run / 'client.jsonl') == evidence['client_sha256']
            assert digest(trace) == evidence['trace_sha256']
    records = score.rows(root / 'gpu-time.jsonl')
    replay_starts = [r for r in records if r['event'] == 'start' and r['action'] == 'prototype']
    assert all(r['utc'] >= selection_path.stat().st_mtime and r['variant'] == str(group)
               for r in replay_starts)
    docs = json.loads((score.HERE / 'inputs/quality-dev.json').read_text())['documents']
    protocol = json.loads((score.HERE / 'inputs/quality-power-protocol.json').read_text())
    report = {'selected_group_layers': group, 'gpu_ledger': ledger, 'arms': {}}
    combined = {'dispatch': {}}
    for arm in ('djinn', 'hf'):
        base_key = ('dispatch', arm, '24', 'concurrent')
        candidate_key = ('prototype', arm, '24', str(group))
        base = score.dispatch(runs[base_key], protocol, docs)
        candidate = score.dispatch(runs[candidate_key], protocol, docs)
        combined['dispatch'][arm + '-baseline'] = base
        combined['dispatch'][arm + '-handoff'] = candidate
        indexed = [{(r['episode'], r['sid'], r['op']): r for r in x['timeline']}
                   for x in (base, candidate)]
        base_rows, new_rows = indexed
        episodes = [entry['id'] for entry in protocol['episodes']]
        joint = [{episode: all(timely(r) for r in result['timeline'] if r['episode'] == episode)
                  for episode in episodes} for result in (base, candidate)]
        recovered = [e for e in episodes if not joint[0][e] and joint[1][e]]
        new_misses = [dict(episode=k[0], sid=k[1], doc=old['doc'])
                      for k, old in base_rows.items() if k[2] == 'open'
                      and (old['hit'] is False or new_rows[k]['hit'] is False)
                      and timely(old) and not timely(new_rows[k])]
        path = runs[candidate_key] / ('deferred-transfers.jsonl' if arm == 'djinn' else 'native-handoff.jsonl')
        loans = []
        for window in score.rows(path):
            if window.get('event') != 'handoff_window':
                continue
            assert window['group_layers'] == group
            grants = [a for a in window['attempts'] if 'granted' in a]
            assert len(grants) <= 1
            for grant in grants:
                assert grant['released'] >= grant['granted']
                assert grant['free_bytes'] >= grant['required_bytes'] + grant['margin_bytes']
                assert grant['workspace_allowance'] == selection['allowance_bytes']
                owner = window['owner']
                if owner.startswith('e') and '-r' in owner:
                    episode = int(owner[1:owner.index('-')])
                    old = new_rows[episode, owner, 'open']
                    loans.append(dict(episode=episode, reader=grant['peer'], cold_doc=old['doc'],
                                      layer=grant['layer'], scratch_bytes=grant['scratch_bytes']))
        with_loan = [e for e in recovered if any(r['episode'] == e for r in loans)]
        linked = [r for r in loans if r['episode'] in recovered and any(
            (r['episode'], r['reader'], r['cold_doc']) ==
            (b['episode'], b['reader'], b['cold_doc']) for b in base['bottlenecks'])]
        client = score.rows(runs[candidate_key] / 'client.jsonl')
        writer = [r for r in client if r['event'] == 'protected_writer_control']
        if arm == 'djinn':
            assert len(writer) == 1 and writer[0]['grant_before'] == writer[0]['grant_after']
            assert writer[0]['tokens'] == 256 and writer[0]['version'] == 2 and writer[0]['handoff_granted']
            writer_window = next(w for w in score.rows(path)
                                 if w.get('event') == 'handoff_window' and w['owner'] == 'handoff-writer-opener')
            writer_loan = next(a for a in writer_window['attempts'] if 'granted' in a)
            sid = 'handoff-protected-writer'
            assert writer_loan['grants_at_cut'][sid] == writer[0]['grant_before']
            assert writer_loan['grants_before_resume'][sid] == writer[0]['grant_before']
            opener = 'handoff-writer-opener'
            assert writer_loan['grants_at_cut'][opener] == writer_loan['grants_before_resume'][opener]
        counts = {kind: Counter(timely(r) for r in candidate['timeline'] if r['op'] == kind)
                  for kind in ('open', 'answer')}
        report['arms'][arm] = dict(
            baseline_run=runs[base_key].name, handoff_run=runs[candidate_key].name,
            baseline_joint=base['joint'], handoff_joint=candidate['joint'],
            recovered_joint_episodes=recovered, recovered_with_loan=with_loan,
            linked_recoveries=linked, new_cold_opener_misses=new_misses,
            successful_loans=loans, timely={k: {'yes': v[True], 'no': v[False]} for k, v in counts.items()},
            protected_writer=writer[0] if writer else None)
    if 'djinn' in report['arms']:
        dj = report['arms']['djinn']
        episodes = {r['episode'] for r in dj['linked_recoveries']}
        cold_docs = {r['cold_doc'] for r in dj['linked_recoveries']}
        report['advance_scheduling'] = (len(episodes) >= 2 and len(cold_docs) >= 2
                                        and not dj['new_cold_opener_misses'])
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    (args.output.parent / 'handoff-paired-timelines.json').write_text(
        json.dumps(score.paired_timelines(combined), indent=2) + '\n')


if __name__ == '__main__':
    main()
