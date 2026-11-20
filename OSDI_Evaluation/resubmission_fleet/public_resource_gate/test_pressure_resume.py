"""CPU controls for the explicitly selected useful-work pressure tail."""
import asyncio
from copy import deepcopy

import pytest

from OSDI_Evaluation.resubmission_fleet.public_resource_gate import audit, public_gate
from OSDI_Evaluation.resubmission_fleet.public_resource_gate.test_audit import pressure_fixture, shutdown_fixture, fixture, numerical


@pytest.mark.parametrize('enabled', [False, True])
def test_acquisition_retains_pressure_then_resumes_original_owners_one_at_a_time(monkeypatch, enabled):
    actions, priors = [], {}

    class IO:
        run_id = '123456abcdef'
        active_sessions = set()
        report = {'rows': []}
        async def close(self, sid):
            actions.append(('close', sid.rsplit('-', 1)[1]))
        async def observe(self, tag):
            actions.append(('observe', tag))
            return {}
        async def phase(self, sid, phase):
            actions.append((phase, sid.rsplit('-', 1)[1]))
        async def command(self, tag, operation, **kwargs):
            actions.append((operation, tag))

    async def first(io, case, name, *, opted_in, label=None):
        row = {'label': label or name + '_v0', 'decoded_responses': ['actual-receipt']}
        io.report['rows'].append(row)
        actions.append(('first', row['label']))
        if label == 'target_refused':
            raise RuntimeError('selected refusal')
        priors[name] = row
        return row

    async def resume(io, case, name, prior, *, opted_in):
        assert prior is priors[name]
        actions.append(('resume', name))

    monkeypatch.setattr(public_gate, 'first', first)
    monkeypatch.setattr(public_gate, 'resume', resume)
    monkeypatch.setattr(public_gate, 'require_placement', lambda *a, **kw: None)
    asyncio.run(public_gate.acquire_pressure(IO(), {}, resume_blockers=enabled))
    close_b = actions.index(('close', 'target'))
    expected = []
    for index in range(4):
        owner = f'blocker{index}'
        if enabled:
            expected.extend([('COMPUTE', owner), ('observe', 'restored_' + owner), ('resume', owner)])
        expected.append(('close', owner))
    assert actions[close_b + 1:-1] == expected
    assert actions[-1][0] == 'pressure_release'
    assert actions.index(('first', 'target_refused')) < actions.index(('IO_WAIT', 'blocker0'))
    assert actions.index(('IO_WAIT', 'blocker3')) < actions.index(('first', 'target_v0'))


def test_new_inventory_does_not_change_historical_pressure():
    assert public_gate.offered_labels('pressure') == [s['label'] for s in audit.call_inventory('pressure')]
    assert len(audit.call_inventory('pressure')) == 9
    assert public_gate.offered_labels('pressure_resume') == [s['label'] for s in audit.call_inventory('pressure_resume')]
    assert len(audit.call_inventory('pressure_resume')) == 13


def test_current_public_gate_uses_existing_owning_observer_and_captures_its_sources():
    from OSDI_Evaluation.resubmission_fleet.merged_replay.observer import DecodedCapture
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate import run
    assert public_gate.DecodedCapture is DecodedCapture
    paths = {str(p) for p in run.sources()}
    for suffix in ('merged_replay/observer.py', 'merged_replay/test_observer.py',
                   'retirement/owned_capture.py', 'retirement/test_owned_capture.py'):
        assert any(p.endswith(suffix) for p in paths)


@pytest.mark.parametrize('field,value', [('received_frame_sha256', '0' * 64),
    ('receive_hashing', False), ('observer_schema', 'legacy')])
def test_pressure_resume_reader_requires_actual_owned_frame_binding(field, value):
    data = fixture('pressure_resume')
    data['report']['rows'][0]['decoded_responses'][0][field] = value
    result = numerical(data)
    assert not result['valid']
    assert result['checks']['warm_v0.owning_receive_evidence'] is False


def test_public_host_policy_overrides_inherited_opt_ins(monkeypatch):
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate.run import pressure_resume_environment
    import os
    monkeypatch.setenv('DJINN_HOST_PAYLOAD_LIMIT_BYTES', str(8 * audit.GIB))
    monkeypatch.setenv('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', '1')
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES', '1')
    selected = dict(os.environ, **pressure_resume_environment())
    assert selected['DJINN_HOST_PAYLOAD_LIMIT_BYTES'] == str(32 * audit.GIB)
    assert selected['DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES'] == str(16 * audit.MIB)
    assert selected['DJINN_RETAIN_IMMUTABLE_HOST_SOURCES'] == '0'
    assert selected['DJINN_ENABLE_RING_TURNOVER'] == '0'
    assert selected['DJINN_RING_TURNOVER_ALLOWED_MODELS'] == ''


def test_pressure_resume_full_pressure_reader_positive():
    result = audit.pressure_facts(*pressure_fixture('pressure_resume'))
    assert result['valid'], [k for k, v in result['checks'].items() if not v]


@pytest.mark.parametrize('change', ['missing_tail', 'release_early', 'different_ballast', 'host_floor',
    'gpu_cap', 'lower_highwater', 'retry', 'missing_a_execution', 'early_executor', 'unbound_snapshot'])
def test_pressure_resume_rejects_incomplete_or_changed_tail(change):
    raw, report, decoded = pressure_fixture('pressure_resume')
    tag = 'restored_blocker0'
    value = raw['snapshots'][tag]
    if change == 'missing_tail': del raw['snapshots'][tag]
    if change == 'release_early': raw['snapshots']['ballast_released']['monotonic_ns'] = value['monotonic_ns']
    if change == 'different_ballast': value['ballast_bytes'] -= audit.MIB
    if change == 'host_floor': value['host_available_bytes'] = 7 * audit.GIB
    if change == 'gpu_cap': value['peak_allocated'] = 42 * audit.GIB
    if change == 'lower_highwater': value['controller']['workspace_highwater_bytes']['prefill'] = 1
    if change == 'retry': value['controller']['retry_count'] = 1
    if change == 'missing_a_execution': raw['executions'].pop()
    if change == 'early_executor': value['executor_begins'] += 1
    if change != 'unbound_snapshot':
        report['observations'][tag]['pressure_observation'] = deepcopy(raw['snapshots'].get(tag))
    else:
        report['observations'][tag]['pressure_observation']['ballast_bytes'] -= audit.MIB
    assert not audit.pressure_facts(raw, report, decoded)['valid']


def test_shutdown_requires_four_actual_restore_receipts():
    complete, selected = shutdown_fixture('pressure_resume')
    result = audit.shutdown_facts(complete, selected)
    assert result['valid'], [k for k, v in result['checks'].items() if not v]
    raw, report = shutdown_fixture('pressure')
    report['stage'] = 'pressure_resume'
    assert not audit.shutdown_facts(raw, report)['checks']['exact_actual_dma_call_inventory']


def lifecycle_tail():
    _, report, _ = pressure_fixture('pressure_resume')
    sid = lambda name: f"r9w-{report['run_id']}-{name}"
    owners = ['warm', *[f'blocker{i}' for i in range(4)], 'target']
    specs = [s for s in audit.call_inventory('pressure_resume') if not s['refused']]
    final = dict(sessions={}, host_mappings={}, executions=[dict(id=sid(s['owner']), dtype='torch.float16',
        revision=audit.REVISION, attention='sdpa', success=True, started=i, ended=i + .5) for i, s in enumerate(specs)])
    obs = report['observations']
    obs.update(before=dict(sessions={}, host_mappings={}), final=deepcopy(final))
    report['close'] = {sid(owner): dict(status='success', session_id=sid(owner)) for owner in owners}
    obs[sid('warm') + ':closed'] = dict(t=25, sessions={}, host_mappings={})
    report['phases'] = [dict(id=sid(f'blocker{i}'), phase='IO_WAIT', ack=True, started_at=65 + i, ended_at=65.5 + i) for i in range(4)]

    def placement(resident, parked, t):
        return dict(t=t, host_mappings={sid(o): n * audit.KV_BYTES_PER_TOKEN for o, n in parked.items()},
            sessions={sid(o): dict(cache_len=n if o in resident else None, kv_resident=o in resident,
                is_swapped=o in parked, device_bytes=n * audit.KV_BYTES_PER_TOKEN if o in resident else 0)
                for o, n in {**resident, **parked}.items()})

    obs[sid('target') + ':closed'] = placement({}, {f'blocker{i}': 8193 for i in range(4)}, 100)
    rows = {r['label']: r for r in report['rows']}
    for index in range(4):
        owner, begin = f'blocker{index}', 110 + 10 * index
        parked = {f'blocker{i}': 8193 for i in range(index + 1, 4)}
        report['phases'].append(dict(id=sid(owner), phase='COMPUTE', ack=True, started_at=begin, ended_at=begin + 1))
        obs['restored_' + owner] = placement({owner: 8193}, parked, begin + 2)
        rows[owner + '_v1'].update(submitted_at=begin + 3, response_at=begin + 4)
        obs['continued_' + owner] = placement({owner: 8203}, parked, begin + 5)
        obs[sid(owner) + ':closed'] = placement({}, parked, begin + 6)
    return report, final


def test_tail_lifecycle_requires_one_at_a_time_placements_and_complete_continuations():
    result = audit.public_lifecycle_facts(*lifecycle_tail())
    assert result['valid'], [k for k, v in result['checks'].items() if not v]


@pytest.mark.parametrize('change', ['b_still_live', 'other_a_resident', 'wrong_cache', 'resume_before_restore',
    'restore_before_b_close', 'restore_before_previous_close', 'missing_compute_ack', 'missing_final_execution'])
def test_tail_lifecycle_rejects_broken_composition(change):
    report, final = lifecycle_tail()
    obs, run = report['observations'], report['run_id']
    restored = obs['restored_blocker0']
    if change == 'b_still_live': restored['sessions'][f'r9w-{run}-target'] = {}
    if change == 'other_a_resident': restored['sessions'][f'r9w-{run}-blocker1']['kv_resident'] = True
    if change == 'wrong_cache': restored['sessions'][f'r9w-{run}-blocker0']['cache_len'] = 8192
    if change == 'resume_before_restore': report['rows'][-4]['submitted_at'] = 1
    if change == 'restore_before_b_close': report['phases'][4]['started_at'] = 99
    if change == 'restore_before_previous_close': report['phases'][5]['started_at'] = 111
    if change == 'missing_compute_ack': report['phases'].pop()
    if change == 'missing_final_execution': final['executions'].pop()
    assert not audit.public_lifecycle_facts(report, final)['valid']
