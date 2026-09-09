"""CPU custody/process/timing unit controls; synthetic, not GPU evidence."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from OSDI_Evaluation.resubmission_fleet.small_matched import audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('name', ['.', '..', '../outside.pt', 'nested/result.pt', '/absolute.pt'])
def test_tensor_loader_refuses_nonlocal_names_before_load(tmp_path, name):
    with pytest.raises(ValueError, match='unsafe'):
        audit.loader(tmp_path)(name)


def test_tensor_loader_forces_cpu_and_refuses_symlink_escape(tmp_path):
    inside, outside = tmp_path / 'capture', tmp_path / 'outside.pt'
    inside.mkdir()
    tensor = torch.tensor([1.0, 2.0])
    torch.save(tensor, inside / 'actual.pt')
    assert torch.equal(audit.loader(inside)('actual.pt'), tensor)
    torch.save(tensor, outside)
    (inside / 'escape.pt').symlink_to(outside)
    with pytest.raises(ValueError, match='escaping'):
        audit.loader(inside)('escape.pt')
    assert not torch.cuda.is_initialized()


def source_fixture(tmp_path):
    captured = tmp_path / 'capture'
    captured.mkdir()
    copied = captured / 'executed_source/tiny.py'
    copied.parent.mkdir()
    copied.write_text('value = 1\n')
    original = tmp_path / 'original.py'
    original.write_text('value = 1\n')
    sha = audit.digest(copied)
    rows = [{'original': str(original), 'file': 'executed_source/tiny.py', 'sha256': sha}]
    write(captured / 'source_manifest.json', {'files': rows})
    return captured, {str(original): sha}, rows


def test_source_freeze_requires_real_captured_bytes(tmp_path):
    captured, frozen, rows = source_fixture(tmp_path)
    assert audit.launch.source_bound(captured, frozen)
    (captured / rows[0]['file']).write_text('value = 2\n')
    with pytest.raises(ValueError, match='source freeze not bound'):
        audit.launch.source_bound(captured, frozen)


@pytest.mark.parametrize('mutation', ['duplicate', 'missing', 'escape', 'wrong_hash'])
def test_source_manifest_mutations_cannot_launder_a_freeze(tmp_path, mutation):
    captured, frozen, rows = source_fixture(tmp_path)
    if mutation == 'duplicate':
        rows.append(deepcopy(rows[0]))
    elif mutation == 'missing':
        rows.clear()
    elif mutation == 'escape':
        rows[0]['file'] = '../original.py'
    else:
        rows[0]['sha256'] = '0' * 64
    write(captured / 'source_manifest.json', {'files': rows})
    with pytest.raises(ValueError):
        audit.launch.source_bound(captured, frozen)


def owner_fixture(tmp_path):
    report, shutdown = {'observations': {}}, {'owner_observations': []}
    for index in range(6):
        name = f'owners/{index:04d}.json'
        observed = {'monotonic_ns': index + 1, 'sessions': {}, 'host_mappings': {}}
        write(tmp_path / 'shutdown' / name, observed)
        shutdown['owner_observations'].append({'file': name, 'monotonic_ns': index + 1})
        if index < 3:
            tag = ('before_cohort', 'barrier_parked', 'final')[index]
            report['observations'][tag] = {'resource_gate': {'shutdown': deepcopy(observed)}}
        else:
            shutdown[('owners_before_stop', 'owners_after_stop', 'owners_after_loop')[index - 3]] = deepcopy(observed)
    return report, shutdown


def test_owner_observations_bind_all_original_files_not_only_summary(tmp_path):
    report, shutdown = owner_fixture(tmp_path)
    result = audit.owner_files_bound(tmp_path, report, shutdown)
    assert result == {'valid': True, 'raw_owner_snapshots': 6}


@pytest.mark.parametrize('mutation', ['raw_changed', 'summary_changed', 'duplicate', 'unsafe', 'missing_stop'])
def test_owner_snapshot_mutations_fail(tmp_path, mutation):
    report, shutdown = owner_fixture(tmp_path)
    if mutation == 'raw_changed':
        write(tmp_path / 'shutdown/owners/0000.json', {'monotonic_ns': 1, 'sessions': {'leak': 1}})
    elif mutation == 'summary_changed':
        report['observations']['final']['resource_gate']['shutdown']['sessions'] = {'leak': 1}
    elif mutation == 'duplicate':
        shutdown['owner_observations'].append(deepcopy(shutdown['owner_observations'][0]))
    elif mutation == 'unsafe':
        shutdown['owner_observations'][0]['file'] = '../../outside.json'
    else:
        shutdown.pop('owners_after_loop')
    with pytest.raises(ValueError):
        audit.owner_files_bound(tmp_path, report, shutdown)


def process_fixture(tmp_path, arm):
    roles = ('worker', 'client')
    identities = {role: {'pid': 100 + i, 'start_time': 20 + i} for i, role in enumerate(roles)}
    exits = {'worker': 0, 'client': 0}
    if arm == 'djinn_park':
        exits.update(identities=identities, failure=None, cleanup_errors=[])
        events = [{'event': f'public_{role}_exit', role + '_pid': identities[role]['pid'],
                   'returncode': 0} for role in roles]
    else:
        for role in roles:
            write(tmp_path / (role + '_identity.json'), identities[role])
        write(tmp_path / 'owned_cleanup.json', {'managed': [dict(role=role, returncode_before=0,
            returncode=0, signals=[]) for role in roles]})
        events = [{'event': f'{role}_exit_observed', 'pid_observed': identities[role]['pid'],
                   'returncode': 0} for role in roles]
    write(tmp_path / 'exit.json', exits)
    return exits, events


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_lmcache', 'incumbent_none'])
def test_actual_parent_exit_receipts_qualify_both_raw_schemas(tmp_path, arm):
    exits, events = process_fixture(tmp_path, arm)
    assert audit.process_facts(tmp_path, arm, events)['valid']


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_none'])
@pytest.mark.parametrize('mutation', ['exit_failure', 'wrong_pid', 'duplicate_wait', 'wrong_return', 'driver_failure'])
def test_process_disappearance_or_unmatched_wait_does_not_qualify(tmp_path, arm, mutation):
    exits, events = process_fixture(tmp_path, arm)
    if mutation == 'exit_failure':
        exits['worker'] = 2
        write(tmp_path / 'exit.json', exits)
    elif mutation == 'wrong_pid':
        events[0]['worker_pid' if arm == 'djinn_park' else 'pid_observed'] = 999
    elif mutation == 'duplicate_wait':
        events.append(deepcopy(events[0]))
    elif mutation == 'wrong_return':
        events[0]['returncode'] = -15
    else:
        write(tmp_path / 'failure.json', {'failure': 'forced cleanup'})
    with pytest.raises(ValueError):
        audit.process_facts(tmp_path, arm, events)


def test_incumbent_forced_direct_child_cleanup_fails_despite_exit_summary(tmp_path):
    _, events = process_fixture(tmp_path, 'incumbent_none')
    managed = json.loads((tmp_path / 'owned_cleanup.json').read_text())
    managed['managed'][0]['signals'] = ['SIGTERM']
    write(tmp_path / 'owned_cleanup.json', managed)
    with pytest.raises(ValueError, match='forced direct-child'):
        audit.process_facts(tmp_path, 'incumbent_none', events)


def timing_fixture(tmp_path, arm):
    # Integers are synthetic nanoseconds on one logical clock, not measurements.
    begin, start, finish, end = 100_000_000, 200_000_000, 800_000_000, 1_000_000_000
    episode = {'started_monotonic_ns': begin, 'ended_monotonic_ns': end}
    attempt = {'clock_boot_id': 'synthetic-boot', 'clock_host': 'synthetic-host',
               'started_ns': 50_000_000}
    events = [{'event': 'monitor_start', 'boot_id': 'synthetic-boot'}]
    if arm == 'djinn_park':
        episode['completed'] = True
        rounds = [dict(visit=visit, ready_ns=ready, ready_at=ready / 1e9,
            work_ended_ns=work, work_ended_at=work / 1e9,
            observation_ended_ns=observed, observation_ended_at=observed / 1e9)
            for visit, ready, work, observed in ((0, 210_000_000, 400_000_000, 450_000_000),
                                               (1, 460_000_000, 750_000_000, 790_000_000))]
        report = dict(cohort_started_ns=start, cohort_started=start / 1e9, cohort_ended_ns=finish,
            cohort_ended=finish / 1e9, cohort_s=(finish - start) / 1e9, round_timings=rounds)
        journal = [{'event': 'cohort_start', 'cohort_started_ns': start, 'cohort_started': start / 1e9},
            *[{'event': 'round', 'timing': row} for row in rounds],
            {'event': 'cohort_end', **{key: value for key, value in report.items() if key != 'round_timings'}}]
        filename = 'client_events.jsonl'
    else:
        episode.update(duration_s=(end - begin) / 1e9, worker_pid=100, client_pid=101,
            worker_exitcode=0, client_exitcode=0)
        write(tmp_path / 'episode_started.json', {'started_monotonic_ns': begin})
        write(tmp_path / 'setup.json', {'started_monotonic_ns': begin, 'ready_monotonic_ns': 150_000_000})
        write(tmp_path / 'exit.json', {'worker': 0, 'client': 0})
        write(tmp_path / 'worker_identity.json', {'pid': 100})
        write(tmp_path / 'client_identity.json', {'pid': 101})
        report = {'complete_cohort': {'started_monotonic_ns': start, 'ended_monotonic_ns': finish,
                  'duration_s': (finish - start) / 1e9}, 'rows': [], 'phase_observations': {}}
        journal = []
        for visit, a, b in ((0, .3, .4), (1, .5, .7)):
            phase = f'visit{visit}'
            rows = [dict(id=f'r9r-s{i:03d}', phase=phase, visit=visit,
                submitted_prompt_ids=[1, i, visit], batch_submitted_at=a, batch_response_at=b) for i in range(80)]
            observation = dict(batch_s=b - a, before={}, after={})
            report['rows'] += rows
            report['phase_observations'][phase] = observation
            journal += [dict(kind='phase_submitted', phase=phase, visit=visit,
                requests=[{'id': row['id'], 'prompt_ids': row['submitted_prompt_ids']} for row in rows], skipped=[]),
                dict(kind='phase_response', phase=phase, rows=deepcopy(rows), batch_s=b - a),
                dict(kind='phase_observations', phase=phase, **observation)]
        filename = 'events.jsonl'
    write(tmp_path / 'episode.json', episode)
    (tmp_path / filename).write_text(''.join(json.dumps(row) + '\n' for row in journal))
    return report, attempt, {}, events, filename


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_lmcache', 'incumbent_none'])
def test_timing_accepts_actual_public_and_incumbent_episode_schemas(tmp_path, arm):
    report, attempt, status, events, _ = timing_fixture(tmp_path, arm)
    timing, reduced = audit.timing_facts(tmp_path, arm, report, attempt, status, events)
    assert reduced['valid']
    assert timing['cohort_s'] == pytest.approx(.6)
    assert timing['episode_s'] == pytest.approx(.9)
    assert reduced['elapsed']['episode_s'] == pytest.approx(.9)
    assert 'warmup_started_ns' not in timing and 'ready_ns' not in timing


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_none'])
@pytest.mark.parametrize('mutation', ['journal_changed', 'journal_duplicate', 'boot_id', 'negative_episode'])
def test_timing_requires_original_journal_clock_and_valid_episode(tmp_path, arm, mutation):
    report, attempt, status, events, filename = timing_fixture(tmp_path, arm)
    if mutation in ('journal_changed', 'journal_duplicate'):
        journal = audit.lines(tmp_path / filename)
        if mutation == 'journal_duplicate':
            journal.append(deepcopy(journal[0]))
        elif arm == 'djinn_park':
            journal[-1]['cohort_ended_ns'] -= 1
        else:
            journal[1]['rows'][0]['batch_response_at'] += .001
        (tmp_path / filename).write_text(''.join(json.dumps(row) + '\n' for row in journal))
    elif mutation == 'boot_id':
        attempt['clock_boot_id'] = 'different-machine-boot'
    else:
        episode = json.loads((tmp_path / 'episode.json').read_text())
        episode['ended_monotonic_ns'] = episode['started_monotonic_ns'] - 1
        write(tmp_path / 'episode.json', episode)
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, arm, report, attempt, status, events)


def child_events(arm):
    if arm == 'djinn_park':
        pairs = [('public_worker_started', 150), ('public_cohort_begin', 205),
            ('public_cohort_end', 810), ('worker_shutdown_requested', 820),
            ('public_client_exit', 940), ('public_worker_body_end', 960), ('public_worker_exit', 1010)]
    else:
        pairs = [('worker_ready', 150), ('cohort_started', 205), ('cohort_receipt_durable', 790),
            ('shutdown_requested', 820), ('client_exit_observed', 940),
            ('worker_shutdown_receipt', 960), ('worker_exit_observed', 1010)]
    return [{'event': event, 'monotonic_ns': millis * 1_000_000} for event, millis in pairs]


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_none'])
def test_timing_binds_actual_child_launch_cohort_and_final_wait_markers(tmp_path, arm):
    report, attempt, status, events, _ = timing_fixture(tmp_path, arm)
    _, reduced = audit.timing_facts(tmp_path, arm, report, attempt, status, events,
                                   child_events=child_events(arm))
    assert reduced['valid'] and reduced['raw_child_event_brackets_bound']


@pytest.mark.parametrize('arm', ['djinn_park', 'incumbent_none'])
@pytest.mark.parametrize('mutation', ['duplicate_begin', 'missing_exit', 'wait_before_worker', 'before_offer'])
def test_child_event_mutations_cannot_supply_imaginary_complete_episode(tmp_path, arm, mutation):
    report, attempt, status, events, _ = timing_fixture(tmp_path, arm)
    children = child_events(arm)
    if mutation == 'duplicate_begin':
        children.append(deepcopy(children[1]))
    elif mutation == 'missing_exit':
        children.pop()
    elif mutation == 'wait_before_worker':
        children[-1]['monotonic_ns'] = 980_000_000
    else:
        attempt['started_ns'] = 190_000_000
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, arm, report, attempt, status, events, child_events=children)


@pytest.mark.parametrize('mutation', ['bad_exitcode', 'wrong_start', 'wrong_pid', 'wrong_duration'])
def test_incumbent_episode_actual_fields_required_not_invented_completed_flag(tmp_path, mutation):
    report, attempt, status, events, _ = timing_fixture(tmp_path, 'incumbent_none')
    episode = json.loads((tmp_path / 'episode.json').read_text())
    assert 'completed' not in episode
    if mutation == 'bad_exitcode':
        episode['worker_exitcode'] = -15
    elif mutation == 'wrong_start':
        episode['started_monotonic_ns'] += 1
    elif mutation == 'wrong_pid':
        episode['worker_pid'] = 900
    else:
        episode['duration_s'] += 1
    write(tmp_path / 'episode.json', episode)
    with pytest.raises(ValueError):
        audit.timing_facts(tmp_path, 'incumbent_none', report, attempt, status, events)


def score_fixture(tmp_path, monkeypatch, mutation=None):
    """Numerical arithmetic mocked; custody must still inspect real source bytes."""
    from small_matched import lineage
    root = tmp_path / 'score'
    root.mkdir()
    original = tmp_path / 'scorer.py'
    original.write_text('selected_scorer = 1\n')
    copied = root / 'executed_source/scorer.py'
    copied.parent.mkdir()
    copied.write_bytes(original.read_bytes())
    source_rows = [{'original': str(original), 'file': 'executed_source/scorer.py',
                    'sha256': audit.digest(copied), 'bytes': copied.stat().st_size}]
    histories = {'rows': [{'synthetic': True}]}
    write(root / 'input.json', histories)
    input_copy = root / 'executed_source/original_input.json'
    input_copy.write_bytes((root / 'input.json').read_bytes())
    source_rows.append({'original': str(tmp_path / 'original_input.json'),
        'file': 'executed_source/original_input.json', 'sha256': audit.digest(input_copy),
        'bytes': input_copy.stat().st_size})
    scores = {'reference': audit.reference_contract('full'), 'input_file_sha256': audit.digest(input_copy)}
    if mutation == 'missing_source':
        source_rows.pop(0)
    elif mutation == 'changed_copy':
        copied.write_text('selected_scorer = 2\n')
    elif mutation == 'wrong_input_bytes':
        input_copy.write_text('{"rows":[{"different":true}]}')
        source_rows[1].update(sha256=audit.digest(input_copy), bytes=input_copy.stat().st_size)
        scores['input_file_sha256'] = audit.digest(input_copy)
    elif mutation == 'selected_projection':
        scores['reference'] = audit.reference_contract('selected')
    write(root / 'source_manifest.json', {'files': source_rows})
    write(root / 'scores.json', scores)
    write(root / 'environment.json', {})
    audit.seal(root)
    monkeypatch.setattr(lineage, 'S_SOURCES', [original])
    monkeypatch.setattr(audit, 'canonical_histories', lambda value: value['rows'])
    monkeypatch.setattr(audit, 'oracle_gate', lambda *args: {'qualified': True})
    return root


def test_score_source_binding_positive_before_assigning_current_lineage(tmp_path, monkeypatch):
    root = score_fixture(tmp_path, monkeypatch)
    source, receipt = audit.load_scores(root)
    assert receipt['source_revalidated'] is True
    assert source['oracle_lineage_sha256'] == audit.oracle_lineage()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation', ['missing_source', 'changed_copy', 'wrong_input_bytes', 'selected_projection'])
def test_score_seal_and_plausible_numeric_flag_do_not_replace_source_lineage(tmp_path, monkeypatch, mutation):
    root = score_fixture(tmp_path, monkeypatch, mutation)
    with pytest.raises(ValueError):
        audit.load_scores(root)


def test_modified_score_capture_fails_its_original_seal(tmp_path, monkeypatch):
    root = score_fixture(tmp_path, monkeypatch)
    write(root / 'scores.json', {'reference': audit.reference_contract('full'), 'tampered': True})
    with pytest.raises(ValueError, match='drift'):
        audit.load_scores(root)


def named_observer():
    value = {'worker_extension_cls': 'small_matched.incumbent.R9XWorkerObservation',
        'allow_insecure_serialization': False}
    return {'resolved': dict(value), 'observation': dict(value, rpc_method='r9x_allocator_observation')}


def test_baseline_named_observer_is_resolved_with_pickle_disabled():
    assert audit.require_named_observer(named_observer())


@pytest.mark.parametrize('part,key,value', [
    ('resolved', 'worker_extension_cls', None),
    ('observation', 'worker_extension_cls', 'unknown.Mixin'),
    ('observation', 'rpc_method', 'other_method'),
    ('resolved', 'allow_insecure_serialization', True),
    ('observation', 'allow_insecure_serialization', True),
    ('resolved', 'allow_insecure_serialization', 0),
    ('observation', 'allow_insecure_serialization', None),
])
def test_observer_or_serialization_drift_cannot_qualify(part, key, value):
    ready = named_observer()
    ready[part][key] = value
    with pytest.raises(ValueError, match='named baseline observation'):
        audit.require_named_observer(ready)
