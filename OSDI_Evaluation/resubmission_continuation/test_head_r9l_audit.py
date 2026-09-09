"""Small CPU controls for R9-L's numerical, graph and campaign boundaries."""
import copy
import json

import pytest
import torch

from head_application_audit import application_contrasts, application_matrix, one
from head_service_audit import EXECUTION_FILES, INPUT_KEYS, R9L_SCHEMA, audit, capture_binding, restored_members
from test_head_application_audit import fixture as application_fixture


def qualification_fixture(schedule='growing'):
    p = {'schema': R9L_SCHEMA, 'schedules': ['all', 'growing'], 'qualification_case_ids': [0, 24],
         'precision': {'worker_dtype': 'float32', 'algorithm_effect_resolution': .05},
         'limits': {'gpu_live_gib': 4, 'host_hwm_sum_gib': 16}, 'nn_state_placement': 'device'}
    study = {'layers': 2, 'heads': 2}
    cases = [{'id': 0, 'split': 'development'}, {'id': 24, 'split': 'confirmation'}]
    selection = {'selected': [[0, 0]], 'deepest': [[1, 1]], 'random': [[0, 1]]}
    closed = {'records': 0, 'host_bytes': 0, 'device_state_bytes': 0}
    report = {'completed': True, 'mode': 'qualify', 'arm': 'nnsight', 'schedule': schedule,
              'client_cuda_initialized': False, 'client_resources': {'VmHWM': 100},
              'resources': {'cumulative_peak_allocated': 100, 'cumulative_peak_reserved': 200,
                            'observed_resets': 0, 'VmHWM': 100}, 'rows': []}
    data, refs = {}, {}
    for case in cases:
        key = 'heads-0' if case['split'] == 'development' else 'confirmation'
        growing = schedule == 'growing' and case['split'] == 'development'
        target = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        data[f'case-{case["id"]}.pt'] = {'donor': torch.ones(1, 2), 'recipient': torch.zeros(1, 2),
                                        'outputs': {key: target.clone()}}
        refs[case['id']] = {'clean': torch.ones(1, 2), 'corrupt': torch.zeros(1, 2),
                           'outputs': {mode: {key: target.clone()} for mode in ('all', 'growing')}}
        full = {'visits': [0, 1], 'batch_visits': [[0, 1], [1, 1]]}
        report['rows'].append({'case_id': case['id'], 'donor': copy.deepcopy(full), 'recipient': copy.deepcopy(full),
            'outputs': {key: {'visits': [0, 1], 'batch_visits': [[0, 2 if growing else 4], [1, 4]]}},
            'controls': [{'kind': kind, 'error': 'refused'} for kind in ('foreign', 'role')],
            'close': closed, 'observations': {'closed': closed, 'recipient': {'records': 2, 'device_state_bytes': 20}}})
    return p, study, cases, selection, report, data, refs


@pytest.mark.parametrize('schedule,case_id,delta,expected', [
    ('all', 0, 0., True), ('all', 0, .001, False),
    ('growing', 0, .001, True), ('growing', 0, .1, False),
    ('growing', 24, .001, False),
])
def test_growing_resolution_does_not_relax_fixed_or_confirmation(schedule, case_id, delta, expected):
    p, study, cases, selection, report, data, refs = qualification_fixture(schedule)
    next(iter(data[f'case-{case_id}.pt']['outputs'].values()))[0, 0] += delta
    result = audit(p, study, cases, selection, report, data.__getitem__, refs.__getitem__)
    assert result['qualified'] is expected


@pytest.mark.parametrize('mutation', ['rows', 'duplicate_frame', 'clean', 'peak'])
def test_growing_qualification_rejects_wrong_work_or_missing_obligations(mutation):
    p, study, cases, selection, report, data, refs = qualification_fixture()
    if mutation == 'rows': report['rows'][0]['outputs']['heads-0']['batch_visits'][0][1] = 4
    elif mutation == 'duplicate_frame': report['rows'][0]['outputs']['heads-0']['batch_visits'].append([1, 4])
    elif mutation == 'clean': data['case-0.pt']['donor'][0, 0] += .001
    else: report['resources']['cumulative_peak_allocated'] = 5*1024**3
    if mutation == 'peak':
        with pytest.raises(ValueError, match='ceiling'):
            audit(p, study, cases, selection, report, data.__getitem__, refs.__getitem__)
    else:
        assert not audit(p, study, cases, selection, report, data.__getitem__, refs.__getitem__)['qualified']


@pytest.mark.parametrize('kind', ['clean', 'corrupt_and_outputs'])
def test_application_gates_initial_margins_even_when_effects_are_unchanged(kind):
    p, study, cohort, reference, raw, data, target = application_fixture()
    if kind == 'clean': data['donor'][0, 0] += 1
    else:
        data['recipient'][0, 0] += 1
        data['outputs']['heads-0'][:, 0] += 1
    result = one(p, study, cohort, reference, {}, raw, lambda _: data, lambda _: target)
    assert result['acquisition_valid'] and result['precision']['maximum_effect_error'] == 0
    assert not result['numerically_resolved']


def matrix_fixture():
    order = ['djinn:all', 'nnsight:growing', 'djinn:growing', 'nnsight:all']
    p = {'application_orders': [order[i % 4:]+order[:i % 4] for i in range(5)]}
    times = {'djinn:all': 120., 'djinn:growing': 90., 'nnsight:all': 100., 'nnsight:growing': 70.}
    rows = [{'block': b, 'arm': s.split(':')[0], 'schedule': s.split(':')[1], 'mode': 'application',
             'complete_analysis_ms': times[s]*(b+1)} for b, order in enumerate(p['application_orders']) for s in order]
    return p, rows


def test_four_contrasts_use_each_schedule_in_all_five_blocks():
    p, rows = matrix_fixture()
    actual = application_contrasts(p, rows)
    assert [c['geomean'] for c in actual] == pytest.approx([.75, .7, 1.2, 9/7])
    assert all(len(c['block_ratios']) == 5 for c in actual)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate_schedule', 'order', 'block', 'only_four_blocks'])
def test_campaign_requires_the_exact_twenty_ordered_cells(mutation):
    p, rows = matrix_fixture()
    if mutation == 'missing': rows.pop()
    elif mutation == 'duplicate_schedule': rows[2]['schedule'] = 'all'
    elif mutation == 'order': rows[0], rows[1] = rows[1], rows[0]
    elif mutation == 'block': rows[-1]['block'] = 3
    else: p['application_orders'].pop(); rows = rows[:16]
    with pytest.raises(ValueError, match='matrix|orders'):
        application_matrix(p, rows)


def binding_fixture(tmp_path):
    capture = tmp_path/'capture'; capture.mkdir()
    p, identities = {}, {}
    from evidence import digest, seal
    for key in INPUT_KEYS:
        path = tmp_path/key; path.mkdir(); (path/'payload').write_text(key); seal(path)
        p[key] = str(path)
        identities[key] = {'path': str(path), 'manifest_sha256': digest(path/'manifest.json')}
    (capture/'protocol.json').write_text(json.dumps(p))
    (capture/'inputs.json').write_text(json.dumps(identities))
    entries = [{'original': '/repo/evaluation/'+name, 'sha256': name} for name in EXECUTION_FILES]
    entries += [{'original': '/repo/djinn/server/'+name, 'sha256': name} for name in
                ('head_continuation.py', 'continuation_contract.py', 'continuation_executor.py')]
    entries += [{'original': '/repo/evaluation/head_service_audit.py', 'sha256': 'old-audit'}]
    for i, entry in enumerate(entries):
        entry['file'] = f'source-{i}.py'
        copied = capture/entry['file']; copied.write_text(entry['original'])
        entry['sha256'] = digest(copied)
    (capture/'source_manifest.json').write_text(json.dumps({'files': entries}))
    return capture, p, identities, entries


@pytest.mark.parametrize('mutation', ['protocol', 'input', 'input_contents', 'missing_runtime', 'false_source_digest'])
def test_capture_binding_rejects_input_protocol_or_source_gaps(tmp_path, mutation):
    capture, p, identities, entries = binding_fixture(tmp_path)
    assert capture_binding(capture, p)['sources']
    if mutation == 'protocol': p['other'] = True
    elif mutation == 'input':
        identities['scope']['manifest_sha256'] = 'wrong'
        (capture/'inputs.json').write_text(json.dumps(identities))
    elif mutation == 'input_contents':
        (capture.parent/'scope'/'payload').write_text('changed without changing manifest')
    elif mutation == 'missing_runtime':
        entries = [e for e in entries if not e['original'].endswith('/head_continuation.py')]
        (capture/'source_manifest.json').write_text(json.dumps({'files': entries}))
    else:
        entries[0]['sha256'] = 'not-the-copied-source'
        (capture/'source_manifest.json').write_text(json.dumps({'files': entries}))
    with pytest.raises(ValueError): capture_binding(capture, p)


def test_audits_can_evolve_but_runtime_signature_cannot(tmp_path):
    capture, p, _, entries = binding_fixture(tmp_path)
    original = capture_binding(capture, p)['sources']
    entries[-1]['sha256'] = 'new-audit'
    (capture/'source_manifest.json').write_text(json.dumps({'files': entries}))
    assert capture_binding(capture, p)['sources'] == original
    entry = next(e for e in entries if e['original'].endswith('/head_continuation.py'))
    (capture/entry['file']).write_text('changed-runtime')
    from evidence import digest
    entry['sha256'] = digest(capture/entry['file'])
    (capture/'source_manifest.json').write_text(json.dumps({'files': entries}))
    assert capture_binding(capture, p)['sources'] != original


@pytest.mark.parametrize('growing', [False, True])
@pytest.mark.parametrize('missing', [None, 'prefix', 'donor', 'context'])
def test_restore_set_requires_every_used_original_and_keeps_unused_prefix_parked(growing, missing):
    recipient = {'head_checkpoints': {'0': 'p0', '1': 'p1'}, 'versions': {'p0': 1, 'p1': 1, 'mask': 1}}
    donor = {'head_donors': {'0': 'd0', '1': 'd1'}}
    original = {key: torch.ones(1) for key in ('p0', 'p1', 'mask', 'd0', 'd1')}
    entries = {key: {'device_bytes': 4 if growing or key != 'p1' else 0} for key in original}
    if missing: entries[{'prefix': 'p1' if growing else 'p0', 'donor': 'd1', 'context': 'mask'}[missing]]['device_bytes'] = 0
    assert restored_members(entries, original, recipient, donor, [[[0, 0]], [[1, 0]]], growing=growing) is (missing is None)
