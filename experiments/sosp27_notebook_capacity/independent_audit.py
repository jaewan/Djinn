"""Independent CPU audit of the registered notebook pilot's raw receipts."""
import hashlib
import json
import math
from pathlib import Path
import struct

study = Path(__file__).resolve().parent
root = study.parents[2]
results = study / 'pilot-development'
plans = json.loads((results / 'pilot-schedules.json').read_text())['schedules']
grids = json.loads((root / 'workload_validation_20261203/worker_grid_a40/oracle.json').read_text())
peers = json.loads((root / 'workload_validation_20261203/scheduling_a40/peer_oracle.json').read_text())
chat = json.loads((results / '20261204T233605128616-oracle/chat-oracle.json').read_text())
refs = {x['index']: x['row'] for x in chat['rows']}
arms = ('retained', 'release', 'native')
selected = {}
for folder in results.iterdir():
    if not folder.is_dir() or not (folder / 'trial.json').exists() or not (folder / 'schedule.json').exists():
        continue
    metadata = json.loads((folder / 'trial.json').read_text())
    plan = json.loads((folder / 'schedule.json').read_text())
    if metadata.get('status') != 'ok' or plan not in plans:
        continue
    key = (plan['block'], metadata['arm'])
    if key in selected:
        raise ValueError(f'duplicate successful paired worker {key}')
    selected[key] = folder
assert set(selected) == {(p['block'], a) for p in plans for a in arms}
manifests = [json.loads((folder / 'source-hashes.json').read_text()) for folder in selected.values()]
assert all(x == manifests[0] for x in manifests)
pack = struct.Struct('<if')
out = {'schema': 'independent-capacity-audit/1', 'blocks': [], 'errors': [],
       'source_manifest_sha256': hashlib.sha256(json.dumps(manifests[0], sort_keys=True).encode()).hexdigest()}
for plan in plans:
    block = {'block': plan['block'], 'arms': {}}
    for arm in arms:
        folder = selected[plan['block'], arm]
        meta = json.loads((folder / 'trial.json').read_text())
        obs = json.loads((folder / 'observations.json').read_text())
        assert obs['registered'] == plan and obs['completed'] and not meta['gpu_after']
        assert meta['runtime_base'] == 'ccd2ff81683831d3a30a9ce896d2a301a605d3f6'
        assert {p[0] for sample in meta['samples'] for p in sample['owners']} == {meta['worker']['pid']}
        assert meta['release']['cuda_peak_allocated'] <= 4 * 1024**3
        assert obs['host_samples'] and len(obs['kernels']) == 96
        wire = [json.loads(line) for line in (folder / 'wire.jsonl').read_text().splitlines()]
        assert wire[-1]['event'] == 'final' and wire[-1]['active_connections'] == 0
        assert set(obs['offers']) == {offer['id'] for offer in plan['offers']}
        totals = {str(load): {'offered': 0, 'joint': 0, 'peer_latencies_s': [],
                              'wrong_output': 0, 'frontend_unavailable': 0} for load in plan['loads']}
        for spec in plan['offers']:
            item = obs['offers'][spec['id']]
            due = {name: obs['origin_ns'] + round(spec[name + '_s'] * 1e9)
                   for name in ('workflow', 'peer', 'inspect')}
            assert item['scheduled_ns'] == due
            result = {}
            for name, key in (('workflow', 'workflow'), ('peer', 'peer'), ('inspection', 'inspect')):
                value = item[name]
                assert value['scheduled_ns'] == due[key]
                if 'error' in value:
                    msg = str(value['error'])
                    assert not any(s in msg.upper() for s in ('STATE_VERSION_CONFLICT', 'GPU_COMPLETION_UNKNOWN',
                                                              'MODEL_STEP_OUTCOME_UNKNOWN'))
                    totals[str(spec['load'])]['frontend_unavailable'] += msg == 'frontend_unavailable'
                    result[name] = (False, math.inf, {})
                else:
                    assert value['sent_ns'] >= due[key] and value['returned_ns'] >= value['sent_ns']
                    result[name] = (True, (value['returned_ns'] - due[key]) / 1e9, value['observation'])
            main, peer, inspection = (result[x][2] for x in ('workflow', 'peer', 'inspection'))
            rows = grids['primary'][spec['case']]['rows']
            display = hashlib.sha256(b''.join(pack.pack(r['id'], r['probability']) for r in rows)).hexdigest()
            checks = [(main, 'display_digest', display), (peer, 'row', peers['peer'][spec['peer']]['row']),
                      (inspection, 'full', rows[len(rows) // 2]['full'])]
            wrong = sum(bool(receipt) and receipt.get(field) != expected for receipt, field, expected in checks)
            if arm != 'native' and main:
                versions = main['donor_versions_before']
                assert versions and all(v == 0 for v in versions.values())
                assert versions == main['donor_versions_after'] and main['model_rpc_count'] == 3
                assert main['display_metrics']['prepared_recipient'] is True
                if inspection:
                    assert inspection['donor_versions'] == versions and inspection['model_rpc_count'] == 1
                    assert inspection['metrics']['prepared_recipient'] == (arm == 'retained')
            if inspection and peer:
                assert item['inspection']['sent_ns'] >= item['peer']['returned_ns']
            close = item['close'].get('observation', {}).get('status') == 'success'
            assert close, f'missing close receipt: {folder.name} / {spec["id"]}'
            eligible = (not wrong and close and all(v[0] for v in result.values()) and
                        result['workflow'][1] <= 2 and result['peer'][1] <= .25 and result['inspection'][1] <= 2)
            cell = totals[str(spec['load'])]
            cell['offered'] += 1
            cell['joint'] += bool(eligible)
            cell['wrong_output'] += wrong
            cell['peer_latencies_s'].append(result['peer'][1])
        assert all(x['wrong_output'] == 0 and x['frontend_unavailable'] == 0 for x in totals.values())
        if arm != 'native':
            assert len(obs['resident_chat']) == 12
            for spec, row in zip(obs['resident_chat_intended'], obs['resident_chat']):
                assert row['index'] == spec['index'] and spec['chat_ns'] == spec['grid_ns'] + 25_000_000
                assert row['open']['observation']['version'] == 1
                assert row['chat']['observation'] == {'row': refs[spec['index']], 'version': 2}
                assert row['chat_close']['observation']['status'] == 'success'
                assert row['alice_close']['observation']['status'] == 'success'
                case = grids['primary'][spec['case']]['rows']
                assert row['inspection']['observation']['full'] == case[len(case) // 2]['full']
                assert row['inspection']['observation']['metrics']['prepared_recipient'] == (arm == 'retained')
        block['arms'][arm] = {'run': folder.name, 'seconds': meta['elapsed_s'], 'loads': totals,
                              'bytes_to_worker': wire[-1]['to_worker'], 'bytes_from_worker': wire[-1]['from_worker']}
    out['blocks'].append(block)
print(json.dumps(out, indent=2, allow_nan=False))
