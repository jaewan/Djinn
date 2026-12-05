"""Exercise denominator, version, and confirmation-gate failures on CPU."""

import hashlib
import importlib.util
import math
from pathlib import Path
import struct

import pytest


STUDY = Path(__file__).resolve().parents[1] / 'experiments/sosp27_notebook_capacity'


def load(name):
    spec = importlib.util.spec_from_file_location('capacity_' + name, STUDY / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


schedule, score = load('schedule'), load('score')


def example():
    rows = [{'id': 4, 'probability': .5, 'full': 'full-output'}]
    grid = {'primary': [{'rows': rows} for _ in range(3)]}
    peers = {'peer': [{'row': 'peer-output'}]}
    plan = {'block': 1, 'loads': [.5, 1., 1.25], 'workflow_deadline_s': 2.,
            'peer_deadline_s': .25, 'offers': [
                {'id': str(i), 'case': 0, 'peer': 0, 'load': load,
                 'workflow_s': float(i), 'peer_s': i + .025, 'inspect_s': i + 1.}
                for i, load in enumerate((.5, 1., 1.25))]}
    origin = 2_000_000_000
    record = {'block': 1, 'arm': 'retained', 'completed': True, 'origin_ns': origin,
              'registered': plan, 'offers': {}}
    display = hashlib.sha256(struct.pack('<if', 4, .5)).hexdigest()
    for offer in plan['offers']:
        due = {key: origin + round(offer[key + '_s'] * 1e9)
               for key in ('workflow', 'peer', 'inspect')}
        receipt = lambda target, value: {'scheduled_ns': target, 'sent_ns': target,
                                          'returned_ns': target + 1_000_000,
                                          'observation': value}
        record['offers'][offer['id']] = {
            'scheduled_ns': due,
            'workflow': receipt(due['workflow'], {'display_digest': display, 'lifecycle': 'retained',
                                 'donor_versions_before': {'0': 0}, 'donor_versions_after': {'0': 0},
                                 'display_metrics': {'prepared_recipient': True}}),
            'peer': receipt(due['peer'], {'row': 'peer-output'}),
            'inspection': receipt(due['inspect'], {'full': 'full-output',
                                  'donor_versions': {'0': 0}, 'metrics': {'prepared_recipient': True}}),
            'close': {'observation': {'status': 'success'}},
        }
    return plan, record, grid, peers


def test_schedule_is_reproducible_and_uses_independent_blocks():
    a = schedule.make_schedule(2., 1)
    assert a == schedule.make_schedule(2., 1)
    assert a != schedule.make_schedule(2., 2)
    assert a['primary_load'] == 1. and {o['load'] for o in a['offers']} == {.5, 1., 1.25}
    assert all(o['peer_s'] == pytest.approx(o['workflow_s'] + .025) and
               o['inspect_s'] == pytest.approx(o['workflow_s'] + 1.) for o in a['offers'])
    with pytest.raises(ValueError):
        schedule.make_schedule(float('nan'), 1)


def test_scoring_keeps_late_and_unavailable_offers_in_the_denominator():
    plan, record, grid, peers = example()
    entries = record['offers']
    entries['1']['peer']['returned_ns'] += 300_000_000
    target = entries['2']['workflow']['scheduled_ns']
    entries['2']['workflow'] = {'scheduled_ns': target, 'error': 'frontend_unavailable'}
    got = score.audit_arm(plan, record, grid, peers, 'retained')
    assert [len(got['loads'][v]) for v in plan['loads']] == [1, 1, 1]
    assert [got['loads'][v][0]['success'] for v in plan['loads']] == [True, False, False]
    assert got['frontend_unavailable'] == 1


def test_bad_versions_abort_scoring_and_missing_arm_cannot_be_ignored():
    plan, record, grid, peers = example()
    record['offers']['0']['inspection']['observation']['donor_versions'] = {'0': 1}
    with pytest.raises(ValueError, match='wrong donor version'):
        score.audit_arm(plan, record, grid, peers, 'retained')
    with pytest.raises(ValueError, match='all three arms'):
        score.paired_estimates([{'block': n, 'arms': {}} for n in range(4)], resamples=100)


def test_timed_model_rpc_count_must_match_the_control():
    plan, record, grid, peers = example()
    for entry in record['offers'].values():
        entry['workflow']['observation']['model_rpc_count'] = 3
        entry['inspection']['observation']['model_rpc_count'] = 1
    score.audit_arm(plan, record, grid, peers, 'retained', require_rpc_counts=True)
    record['offers']['0']['workflow']['observation']['model_rpc_count'] = 2
    with pytest.raises(ValueError, match='three model RPCs'):
        score.audit_arm(plan, record, grid, peers, 'retained', require_rpc_counts=True)


def test_confirmation_fails_closed_when_chat_or_other_guards_are_missing():
    args = dict(correct=True, closed=True, traces=True, resources=True, wire=True,
                resident_chat=False, paired_blocks=4, projected_joint_power=.95,
                estimated_confirmation_seconds=21000)
    assert not score.confirmation_gate(**args)['confirmation_released']
    args['resident_chat'] = True
    assert score.confirmation_gate(**args)['confirmation_released']
    args['projected_joint_power'] = math.nan
    assert not score.confirmation_gate(**args)['confirmation_released']


def test_low_mechanism_effect_stops_framework_without_inventing_zero_power(monkeypatch):
    estimate = dict(status='estimated', release_difference=0., native_lower=.1,
                    release_lower=0., peer_p95_ratio_upper=1., chat_p95_ratio_upper=1.)
    monkeypatch.setattr(score, 'paired_estimates', lambda *args, **kwargs: estimate)
    blocks = [{'block': i} for i in range(4)]
    stopped = score.project_joint_power(blocks, 4, 'framework', outer=100, inner=100)
    assert stopped['status'] == 'stop'
    assert stopped['projected_joint_power'] is None
    assert 'not simulated' in stopped['reason']
    # A separately preregistered performance-lead claim does not require
    # attribution to retention and must not be stopped by the framework rule.
    lead = score.project_joint_power(blocks, 4, 'performance_lead', outer=100, inner=100)
    assert lead['status'] == 'estimated'
    assert lead['projected_joint_power'] == 1.
