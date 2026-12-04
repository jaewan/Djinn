"""Recompute development gates from the retained CPU and worker receipts."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ('commit-full', 'commit-compact', 'read-full', 'read-compact')
COPY = {'d2h': 'copy_submit_bytes_cuda_cpu', 'h2d': 'copy_submit_bytes_cpu_cuda'}


def verify_inputs():
    for line in (HERE / 'inputs/SHA256SUMS').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ledger(root):
    entries = rows(root / 'gpu-time.jsonl')
    starts = {r['run']: r for r in entries if r['event'] == 'start'}
    ends = {r['run']: r for r in entries if r['event'] == 'end'}
    assert starts.keys() == ends.keys(), 'an A40 attempt has no terminal ledger entry'
    seconds = sum(r['seconds'] for r in ends.values())
    assert seconds <= 3600
    stage = {name: sum(r['seconds'] for r in ends.values() if r['stage'] == name)
             for name in ('features', 'dispatch', 'prototype')}
    assert stage['features'] <= 1500 and stage['dispatch'] <= 900 and stage['prototype'] <= 1200
    runs, superseded = {}, []
    for name, start in starts.items():
        end = ends[name]
        for filename in ('source.json', 'runtime-source.json'):
            manifest = json.loads((root / name / filename).read_text())
            for digest in manifest.get('files', manifest).values():
                data = (root / 'source-versions' / digest).read_bytes()
                assert hashlib.sha256(data).hexdigest() == digest, (name, filename, digest)
        if end['status'] == 'ok' and not end['owners']:
            key = (start['action'], start['arm'], start['budget'], start['variant'])
            if key in runs:
                superseded.append(runs[key].name)
            runs[key] = root / name
    return dict(seconds=seconds, stages=stage,
                failed=[name for name in ends if ends[name]['status'] != 'ok' or ends[name]['owners']],
                superseded=superseded), runs


def qualification(run, *, expected=43):
    oracle = {(r['doc'], r['q']): (r['token'], r['scores'])
              for r in json.loads((HERE / 'inputs/isolation-scores.json').read_text())}
    trace = {row['sid']: row for row in rows(run / 'backing-lifetime.jsonl')
             if row['event'] == 'choice_scores'}
    records = rows(run / 'client.jsonl')
    counts, bytes_by_mode, wire_by_mode = Counter(), {}, {}
    for row in records:
        if row['event'] != 'qualified':
            continue
        mode, result, isolated = row['variant'], row['result'], row['isolated']
        assert (isolated['token'], isolated['scores']) == oracle[row['doc'], row['q']]
        scores = trace[row['sid']]['scores'] if mode.endswith('compact') else result['scores']
        assert scores == isolated['scores'] and result['token'] == isolated['token'], row
        if mode.endswith('compact'):
            assert trace[row['sid']]['chosen'] == isolated['token']
        counts[mode] += 1
        bytes_by_mode.setdefault(mode, []).append(result['logits_d2h_bytes'])
        wire_by_mode.setdefault(mode, []).append(result['wire_bytes'])
    appends = [row for row in records if row['event'] == 'append_qualified']
    assert counts == dict.fromkeys(MODES, expected) and len(appends) == expected
    assert all(row['tokens'] == 256 and row['version'] == 2 for row in appends)
    full, compact = (median(bytes_by_mode[x]) for x in ('read-full', 'read-compact'))
    wire_full, wire_compact = (median(wire_by_mode[x]) for x in ('read-full', 'read-compact'))
    return dict(scores_and_choices=dict(counts), protected_appends=len(appends),
                frozen_isolated_score_matches=expected,
                logits_d2h_bytes=dict(full=full, compact=compact),
                logits_reduction=1 - compact / full,
                response_bytes=dict(full=wire_full, compact=wire_compact),
                response_reduction=1 - wire_compact / wire_full)


def isolated_scores(run):
    return {(r['doc'], r['q']): (r['isolated']['token'], r['isolated']['scores'])
            for r in rows(run / 'client.jsonl')
            if r['event'] == 'qualified' and r['variant'] == 'commit-full'}


def transfer(run):
    final = rows(run / 'prefix-physical.jsonl')[-1]
    assert final['gpu']['unique_backing_bytes'] == final['host']['unique_backing_bytes'] == 0
    return {name: final['counters'].get(key, 0) for name, key in COPY.items()}


def quality(run, protocol, docs):
    records = rows(run / 'client.jsonl')
    offers = {(r['episode'], r['sid'], r['op']): r for r in records if r['event'] == 'offer'}
    receipts = {(r['episode'], r['sid'], r['op']): r for r in records if r['event'] == 'receipt'}
    closes = {(r['episode'], r['sid']): r for r in records if r['event'] == 'close'}
    refused = [r for r in records if r['event'] in ('refused', 'close_error')]
    assert not refused, refused
    assert len(closes) == len(protocol['episodes']) * 5
    digests, timely, joint = {}, Counter(), {}
    for episode in protocol['episodes']:
        joint[episode['id']] = True
        for offer in episode['offers']:
            for op in ('open', 'answer'):
                receipt = receipts[episode['id'], offer['sid'], op]
                offered = offers[episode['id'], offer['sid'], op]
                assert offered['limit'] == protocol['deadline'][op]
                on_time = receipt['received'] - offered['intended'] <= offered['limit']
                timely[op] += on_time
                joint[episode['id']] &= on_time
                result = receipt['result']
                assert result['version'] == (1 if op == 'open' else 2)
                digests[f"{episode['id']}/{offer['sid']}/{op}"] = result['digest']
                if op == 'answer':
                    q = docs[offer['doc']]['questions'][offer['q']]
                    assert result['letter'] == protocol['reference'][q['id']]
    return dict(episodes=len(protocol['episodes']), sessions=len(closes), refusals=len(refused),
                timely=dict(timely), joint=sum(joint.values()), transfers=transfer(run), digests=digests)


def witness(run):
    client = rows(run / 'client.jsonl')
    active = next(r['observation'] for r in client if r['event'] == 'active_skip')
    five = next(r['observation'] for r in client if r['event'] == 'five_idle_entrant_admitted')
    returning = [r for r in client if r['event'] == 'return_verified']
    assert len(returning) == 5 and all(r['version'] == 1 and r.get('append_version') == 2
                                       and r.get('append_digest') for r in returning)
    assert len({r['append_digest'] for r in returning}) == 1
    inputs = json.loads((HERE / 'inputs/witness.json').read_text())
    read_tokens, opening_tokens = len(inputs['writes'][1]), len(inputs['prefixes'][0])
    assert read_tokens == 3
    assert any(r['event'] == 'active_verified' and r['version'] == 1 and r['writer_version'] == 2 for r in client)
    assert any(r['event'] == 'active_drained' for r in client)
    assert any(r['event'] == 'five_idle_drained' for r in client)
    assert all(o['refusal']['free'] < o['refusal']['required'] + o['refusal']['margin']
               for o in (active, five))
    assert active['grants'] == active['grants_after'] and active['peer']['bytes'] == 64 << 20
    trace = rows(run / 'backing-lifetime.jsonl')
    lengths = []
    for row in returning:
        changes = [r for r in trace if r['sid'] == row['sid']
                   and r['event'] in ('update_kv_begin', 'update_kv_end')
                   and r['owners'].get(row['sid'], {}).get('version') in (1, 2)]
        before = next(r['owners'][row['sid']] for r in changes
                      if r['event'] == 'update_kv_begin' and r['owners'][row['sid']]['version'] == 1)
        after = next(r['owners'][row['sid']] for r in changes
                     if r['event'] == 'update_kv_end' and r['owners'][row['sid']]['version'] == 2)
        kv_before, kv_after = before.get('kv_length'), after.get('kv_length')
        if kv_before is not None or kv_after is not None:
            assert (kv_before, kv_after) == (opening_tokens, opening_tokens + read_tokens)
            assert (row['kv_length_before'], row['kv_length_after'], row['append_input_tokens']) == (
                kv_before, kv_after, read_tokens)
        lengths.append(dict(sid=row['sid'], append_input_tokens=read_tokens,
                            kv_length_before=kv_before, kv_length_after=kv_after,
                            allocation_bytes_before=before['logical_bytes'],
                            allocation_bytes_after=after['logical_bytes']))
    skipped = [r for r in trace if r['event'] == 'retained' and r.get('ineligible')
               and any(r['owners'][sid]['request_borrows'] for sid in r['ineligible'])]
    assert skipped, 'no traced skip while a co-owner held a live request'
    assert len([r for r in five['after_owners'].values() if r['parked']]) == 5
    assert five['peer']['bytes'] == five['seed']['bytes']
    return dict(active_skips=len(skipped), protected_writer=True, independent_peer=True,
                five_idle_returned=len(returning), entrant_bytes=five['peer']['bytes'],
                five_idle_append_observations=lengths)


def guardrails(run):
    records = rows(run / 'client.jsonl')
    values = {(r['role'], r['seed']): r['seconds'] for r in records if r['event'] == 'guardrail'}
    assert len(values) == 36
    assert sum(r['event'] == 'guardrail_verified' for r in records) == 12
    assert sum(r['event'] == 'guardrail_drained' for r in records) == 12
    return values


def guard_comparison(base, candidate):
    assert base.keys() == candidate.keys()
    rng = random.Random(20261204)
    out = {}
    for role in ('peer', 'resident_chat', 'protected_writer'):
        pairs = [(base[role, seed], candidate[role, seed]) for seed in range(12)]
        def p95(values):
            return sorted(values)[math.ceil(.95 * len(values)) - 1]
        def effect(sample):
            return p95([b for _, b in sample]) / p95([a for a, _ in sample]) - 1
        draws = sorted(effect(rng.choices(pairs, k=len(pairs))) for _ in range(10000))
        out[role] = dict(pairs=12, p95_slowdown=effect(pairs),
                         descriptive_bootstrap_upper_95=draws[9499])
    return out


def dispatch(run, protocol, docs):
    records = rows(run / 'client.jsonl')
    receipts = {(r['episode'], r['sid'], r['op']): r for r in records if r['event'] == 'receipt'}
    closes = {(r['episode'], r['sid']): r for r in records if r['event'] == 'close'}
    assert len(closes) == 60 and len(receipts) == 120
    assert all(r['result']['closed'] for r in closes.values())
    assert any(r['event'] == 'open_replay_verified' for r in records)
    timeline, joint, bottlenecks, host_collisions = [], {}, [], []
    for episode in protocol['episodes']:
        ok = True
        current = []
        for offer in episode['offers']:
            worker_epoch = None
            for op in ('open', 'answer'):
                row = receipts[episode['id'], offer['sid'], op]
                result = row['result']
                assert result['version'] == 1
                if worker_epoch is None:
                    worker_epoch = result['worker_epoch']
                    assert isinstance(worker_epoch, str) and worker_epoch
                else:
                    assert result['worker_epoch'] == worker_epoch
                assert row['deadline'] == protocol['deadline'][op]
                if op == 'answer':
                    question = docs[offer['doc']]['questions'][offer['q']]
                    assert result['letter'] == protocol['reference'][question['id']]
                ok &= row['received'] - row['intended'] <= row['deadline']
                item = dict(episode=episode['id'], sid=offer['sid'], doc=offer['doc'], op=op,
                            intended=row['intended'], queued=row['queued'], dispatched=row['dispatched'],
                            client_send=result.get('client_send', row['dispatched']), received=row['received'],
                            deadline=row['deadline'], worker=result.get('worker_timing') or {},
                            hit=result.get('hit'), token=result.get('token'))
                current.append(item)
                timeline.append(item)
        joint[episode['id']] = bool(ok and all((episode['id'], o['sid']) in closes for o in episode['offers']))
        for offer in episode['offers']:
            closed = closes[episode['id'], offer['sid']]
            timeline.append(dict(episode=episode['id'], sid=offer['sid'], doc=offer['doc'], op='close',
                                 intended=closed['queued'], queued=closed['queued'],
                                 dispatched=closed['dispatched'], client_send=closed['dispatched'],
                                 received=closed['received'], deadline=None, worker={}, hit=None, token=None))
        opens = [r for r in current if r['op'] == 'open' and not r['hit']]
        for reader in (r for r in current if r['op'] == 'answer'):
            timing = reader['worker']
            ing, start, end, terminal = (timing.get(k) for k in ('ingress', 'gpu_start', 'gpu_complete', 'terminal'))
            if any(v is None for v in (ing, start, end, terminal)):
                continue
            # Causality bounds the worker/client clock offset between the
            # worker's terminal vs client receipt and ingress vs client send.
            latest_ingress = ing - (terminal - reader['received'])
            enough = reader['intended'] + reader['deadline'] - latest_ingress >= end - start
            late = reader['received'] - reader['intended'] > reader['deadline']
            for opening in opens:
                if opening['sid'] == reader['sid']:
                    continue
                ot = opening['worker']
                span = ot.get('gpu_stream_ms')
                if (ot.get('gpu_start') is not None and ot.get('gpu_complete') is not None
                        and ot['gpu_start'] <= ing < ot['gpu_complete'] <= start and enough and late):
                    host_collisions.append(dict(episode=episode['id'], reader=reader['sid'],
                                                cold_doc=opening['doc'],
                                                worker_wait_ms=1000 * (start - ing),
                                                service_ms=1000 * (end - start)))
                # Device event elapsed time bounds a guaranteed busy interval:
                # completion minus span is the latest possible GPU start;
                # executor entry plus span is the earliest possible GPU end.
                if (ot.get('gpu_start') is not None and ot.get('gpu_complete') is not None
                        and span is not None and span > 0
                        and ot['gpu_complete'] - span / 1000 + .001 <= ing
                        < ot['gpu_start'] + span / 1000 - .001
                        and ot['gpu_complete'] <= start and enough and late):
                    bottlenecks.append(dict(episode=episode['id'], reader=reader['sid'], cold_doc=opening['doc'],
                                            worker_wait_ms=1000 * (start - ing),
                                            service_ms=1000 * (end - start)))
    transfers = Counter()
    path = run / 'deferred-transfers.jsonl'
    if path.exists():
        for event in rows(path):
            if event.get('event') == 'placement_transfer':
                transfers[event['direction']] += int(event.get('bytes') or 0)
    return dict(joint=sum(joint.values()), episodes=len(joint), bottlenecks=bottlenecks,
                worker_interval_collisions=host_collisions,
                placement_reported_bytes=dict(transfers), timeline=timeline)


def paired_timelines(report):
    paired = {}
    for arm, result in report.get('dispatch', {}).items():
        for row in result['timeline']:
            key = (row['episode'], row['sid'], row['op'])
            entry = paired.setdefault(key, dict(episode=row['episode'], sid=row['sid'],
                                                doc=row['doc'], op=row['op'], arms={}))
            assert entry['doc'] == row['doc']
            entry['arms'][arm] = dict(
                intended=row['intended'], client_send=row['client_send'], received=row['received'],
                response_ms=1000 * (row['received'] - row['intended']),
                deadline_ms=1000 * row['deadline'] if row['deadline'] is not None else None,
                worker=row['worker'],
                token=row['token'])
    return [paired[key] for key in sorted(paired)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    verify_inputs()
    root = args.results
    gpu, runs = ledger(root)
    docs = json.loads((HERE / 'inputs/quality-dev.json').read_text())['documents']
    quality_protocol = json.loads((HERE / 'inputs/quality-protocol.json').read_text())
    offers = json.loads((HERE / 'inputs/quality-power-protocol.json').read_text())
    report = {'gpu_ledger': gpu}
    key = ('qualification', 'djinn', '24', '')
    if key in runs:
        report['qualification'] = qualification(runs[key])
        baseline = root / '20261204T211629670738-qualification-djinn-24'
        if baseline.exists() and runs[key] != baseline:
            assert isolated_scores(runs[key]) == isolated_scores(baseline)
            report['qualification']['previous_isolated_score_matches'] = 43
    key = ('witness', 'djinn', '24', 'retain')
    if key in runs:
        report['witness'] = witness(runs[key])
    for budget in ('24', 'full'):
        for mode in ('baseline', 'retain'):
            key = ('quality', 'djinn', budget, mode)
            if key in runs:
                report.setdefault('placement', {})[budget + '-' + mode] = quality(runs[key], quality_protocol, docs)
    if {'24-baseline', '24-retain'} <= report.get('placement', {}).keys():
        assert report['placement']['24-baseline']['digests'] == report['placement']['24-retain']['digests']
        base, candidate = (report['placement'][x]['transfers'] for x in ('24-baseline', '24-retain'))
        report['kv_transfer_reduction'] = 1 - sum(candidate.values()) / sum(base.values())
    if {'full-baseline', 'full-retain'} <= report.get('placement', {}).keys():
        assert report['placement']['full-baseline']['digests'] == report['placement']['full-retain']['digests']
    base_guard = ('guardrails', 'djinn', '24', 'baseline')
    candidate_guard = ('guardrails', 'djinn', '24', 'retain')
    if base_guard in runs and candidate_guard in runs:
        report['guardrails'] = guard_comparison(guardrails(runs[base_guard]), guardrails(runs[candidate_guard]))
    for arm in ('djinn', 'hf'):
        for mode in ('serial', 'concurrent'):
            key = ('dispatch', arm, '24', mode)
            if key in runs:
                report.setdefault('dispatch', {})[arm + '-' + mode] = dispatch(runs[key], offers, docs)
    report['prototype_gate'] = False
    if 'djinn-concurrent' in report.get('dispatch', {}):
        collisions = report['dispatch']['djinn-concurrent']['bottlenecks']
        report['prototype_gate'] = (len({r['episode'] for r in collisions}) >= 2
                                    and len({r['cold_doc'] for r in collisions}) >= 2)
    output = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(output)
        (args.output.parent / 'paired-timelines.json').write_text(
            json.dumps(paired_timelines(report), indent=2) + '\n')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
