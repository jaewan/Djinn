"""Raw-journal binding controls; synthetic clocks are not serving evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest

FLEET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLEET))
from evidence_buffering import audit


def put(root, name, value):
    (root / name).write_text(json.dumps(value))


def journal(root, name, rows):
    (root / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))


def public_fixture(tmp_path):
    s = 10**9
    rounds = [dict(visit=0, ready_ns=6*s, observation_ended_ns=7*s),
              dict(visit=1, ready_ns=8*s, observation_ended_ns=9*s)]
    report = dict(cohort_started_ns=4*s, cohort_ended_ns=13*s, cohort_s=9., round_timings=rounds,
        service_complete=dict(started_monotonic_ns=4*s, ended_monotonic_ns=10*s, duration_s=6.),
        evidence_durable=dict(monotonic_ns=13*s))
    put(tmp_path, 'episode.json', dict(started_monotonic_ns=2*s, ended_monotonic_ns=18*s, completed=True))
    put(tmp_path, 'buffering_receipt.json', dict(flush_started_ns=11*s, flush_ended_ns=12*s))
    journal(tmp_path, 'client_evidence.jsonl', [dict(event='cohort_start', cohort_started_ns=4*s),
        *[dict(event='round', timing=row) for row in rounds]])
    journal(tmp_path, 'client_events.jsonl', [dict(event='cohort_end', cohort_started_ns=4*s,
        cohort_ended_ns=13*s, cohort_s=9.)])
    children = [dict(event=event, monotonic_ns=ns*s) for event, ns in (
        ('public_worker_started', 3), ('public_cohort_begin', 5), ('service_complete', 11),
        ('public_cohort_end', 14), ('worker_shutdown_requested', 15), ('public_worker_body_end', 16),
        ('public_client_exit', 17), ('public_worker_exit', 19), ('public_evidence_durable', 12))]
    children[2]['service_complete_ns'] = 10*s
    return report, dict(started_ns=s, clock_boot_id='boot', clock_host='a402'), [dict(event='monitor_start', boot_id='boot')], children


def test_actual_separate_journals_positive_control(tmp_path):
    report, attempt, events, children = public_fixture(tmp_path)
    timing, facts = audit.timing_facts(tmp_path, 'djinn_park', report, attempt, events, children)
    assert facts['valid'] and facts['raw_client_and_process_markers_bound']
    assert timing['service_s'] == 6 and timing['durable_s'] == 9 and timing['episode_s'] == 16


@pytest.mark.parametrize('mutation', [
    lambda report, children: report['service_complete'].update(duration_s=1.),
    lambda report, children: report['service_complete'].update(ended_monotonic_ns=8*10**9),
    lambda report, children: report['evidence_durable'].update(monotonic_ns=10*10**9),
    lambda report, children: report.update(cohort_s=1.),
    lambda report, children: children.append(copy.deepcopy(children[2])),
    lambda report, children: children.pop(2),
    lambda report, children: children[2].update(service_complete_ns=9*10**9),
    lambda report, children: children[7].update(monotonic_ns=17*10**9),
    lambda report, children: children[6].update(monotonic_ns=20*10**9),
    lambda report, children: children[2].update(monotonic_ns=12*10**9),
    lambda report, children: children[-1].update(monotonic_ns=11*10**9),
])
def test_timestamp_aliases_and_missing_process_markers_refuse(tmp_path, mutation):
    report, attempt, events, children = public_fixture(tmp_path)
    mutation(report, children)
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, 'djinn_park', report, attempt, events, children)


@pytest.mark.parametrize('mutation', ['round', 'start', 'duplicate', 'missing', 'boot'])
def test_raw_journal_not_summary_is_authority(tmp_path, mutation):
    report, attempt, events, children = public_fixture(tmp_path)
    rows = audit.lines(tmp_path / 'client_evidence.jsonl')
    if mutation == 'round':
        rows[1]['timing']['ready_ns'] += 1
    elif mutation == 'start':
        rows[0]['cohort_started_ns'] += 1
    elif mutation == 'duplicate':
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == 'missing':
        rows.pop()
    else:
        events[0]['boot_id'] = 'another-boot'
    journal(tmp_path, 'client_evidence.jsonl', rows)
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, 'djinn_park', report, attempt, events, children)


def test_safe_bytes_loader(tmp_path):
    (tmp_path / 'actual.json').write_bytes(b'original')
    load = audit.bytes_loader(tmp_path)
    assert load('actual.json') == b'original'
    for name in ('../actual.json', '/tmp/actual.json', './actual.json', 'folder/../actual.json', '', '..', 'a\\b'):
        with pytest.raises(ValueError):
            load(name)


def test_failed_missing_or_foreign_audit_cannot_make_ratios(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.launch, 'ROOT', tmp_path)
    for paths in ([], [tmp_path], [tmp_path / 'absent1', tmp_path / 'absent2']):
        result = audit.compare_audits(paths, {'source': 'f'*64})
        assert result['qualified'] is False and result['ratios'] is None and result['errors']


def test_cell_fail_closed_without_passing_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.launch, 'ROOT', tmp_path)
    result = audit.reduce_capture(tmp_path / 'absent', {})
    assert result['qualified'] is False and result['failures']


def baseline_fixture(tmp_path):
    report, attempt, events, _ = public_fixture(tmp_path)
    s = 10**9
    report = dict(service_complete=report['service_complete'], evidence_durable=report['evidence_durable'],
        complete_cohort=dict(started_monotonic_ns=4*s, ended_monotonic_ns=13*s, duration_s=9.),
        phase_observations={'visit0': {'batch_s': 1.}, 'visit1': {'batch_s': 1.}},
        rows=[dict(visit=v, phase=f'visit{v}', id=f's{i:03d}', submitted_prompt_ids=[i],
            batch_submitted_at=6.+2*v, batch_response_at=7.+2*v) for v in (0, 1) for i in range(80)])
    put(tmp_path, 'episode.json', dict(started_monotonic_ns=2*s, ended_monotonic_ns=18*s,
        duration_s=16., worker_pid=200, client_pid=201, worker_exitcode=0, client_exitcode=0))
    put(tmp_path, 'episode_started.json', dict(started_monotonic_ns=2*s))
    put(tmp_path, 'setup.json', dict(started_monotonic_ns=2*s))
    put(tmp_path, 'exit.json', dict(worker=0, client=0))
    put(tmp_path, 'worker_identity.json', dict(pid=200))
    put(tmp_path, 'client_identity.json', dict(pid=201))
    rows = []
    for v in (0, 1):
        phase = f'visit{v}'
        selected = [r for r in report['rows'] if r['visit'] == v]
        rows.extend([dict(kind='phase_submitted', phase=phase, visit=v,
            requests=[dict(id=r['id'], prompt_ids=r['submitted_prompt_ids']) for r in selected], skipped=[]),
            dict(kind='phase_response', phase=phase, rows=selected, batch_s=1.),
            dict(kind='phase_observations', phase=phase, batch_s=1.)])
    journal(tmp_path, 'client_evidence.jsonl', rows)
    children = [dict(event=event, monotonic_ns=ns*s) for event, ns in (
        ('worker_ready', 3), ('cohort_started', 5), ('service_complete', 11),
        ('cohort_receipt_durable', 12), ('shutdown_requested', 15), ('worker_shutdown_receipt', 16),
        ('client_exit_observed', 17), ('worker_exit_observed', 19))]
    children[2]['service_complete_ns'] = 10*s
    return report, attempt, events, children


def test_baseline_immutable_phase_journals_positive_control(tmp_path):
    report, attempt, events, children = baseline_fixture(tmp_path)
    timing, facts = audit.timing_facts(tmp_path, 'incumbent_lmcache', report, attempt, events, children)
    assert facts['valid'] and timing['service_s'] == 6 and timing['durable_s'] == 9


@pytest.mark.parametrize('mutation', ['dropped_response', 'changed_prompt', 'different_batch',
    'fake_durability', 'early_exit', 'changed_launch', 'wrong_pid', 'duplicate_phase'])
def test_baseline_raw_boundary_mutations(tmp_path, mutation):
    report, attempt, events, children = baseline_fixture(tmp_path)
    if mutation == 'dropped_response':
        report['rows'].pop()
    elif mutation == 'changed_prompt':
        report['rows'][0]['submitted_prompt_ids'] = [999]
    elif mutation == 'different_batch':
        report['rows'][0]['batch_submitted_at'] += .1
    elif mutation == 'fake_durability':
        children[3]['monotonic_ns'] = 11*10**9
    elif mutation == 'early_exit':
        children[-1]['monotonic_ns'] = 17*10**9
    elif mutation == 'changed_launch':
        put(tmp_path, 'episode_started.json', dict(started_monotonic_ns=1))
    elif mutation == 'wrong_pid':
        put(tmp_path, 'worker_identity.json', dict(pid=999))
    else:
        rows = audit.lines(tmp_path / 'client_evidence.jsonl')
        journal(tmp_path, 'client_evidence.jsonl', rows + [rows[0]])
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, 'incumbent_lmcache', report, attempt, events, children)


def ready_fixture():
    return dict(resolved=dict(worker_extension_cls='small_matched.incumbent.R9XWorkerObservation',
        allow_insecure_serialization=False,
        compilation_config="{'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', CUDAGraphMode.FULL_AND_PIECEWISE}"),
        observation=dict(worker_extension_cls='small_matched.incumbent.R9XWorkerObservation',
            rpc_method='r9x_allocator_observation', allow_insecure_serialization=False))


def test_actual_compiled_ready_not_unbound_summary():
    ready = ready_fixture()
    report = dict(server_info=copy.deepcopy(ready))
    assert audit.require_baseline_ready(report, ready)
    ready['resolved']['new_field_not_in_summary'] = True
    with pytest.raises(ValueError, match='ready differs'):
        audit.require_baseline_ready(report, ready)


@pytest.mark.parametrize('value', ["VLLM_COMPILE FULL_AND_PIECEWISE", '',
    "{'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'eager', CUDAGraphMode.FULL_AND_PIECEWISE}",
    "{'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', CUDAGraphMode.NONE}"])
def test_misconfigured_compiled_backend_not_qualified(value):
    ready = ready_fixture()
    ready['resolved']['compilation_config'] = value
    with pytest.raises(ValueError, match='compiled baseline'):
        audit.require_baseline_ready(dict(server_info=copy.deepcopy(ready)), ready)
