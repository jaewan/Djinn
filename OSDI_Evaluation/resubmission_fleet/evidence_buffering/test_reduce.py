"""CPU-only adversarial evidence controls; not GPU/numerical qualifications."""
from copy import deepcopy
import hashlib
import json
import time

import pytest

from OSDI_Evaluation.resubmission_fleet.evidence_buffering import reduce as audit


def encoded(value):
    return (json.dumps(value, allow_nan=False) + '\n').encode()


def manifest(report, units):
    """Synthetic byte evidence only; X still owns tensor/numerical semantics."""
    files, metadata, records = {}, {}, []
    for observed, name, kind, payload in sorted(units, key=lambda x: x[0]):
        previous = files.get(name, b'')
        index = len(records)
        records.append(dict(index=index, path=name, kind=kind, observed_ns=observed,
            captured_ns=observed + 1, offset=len(previous), bytes=len(payload), sha256=audit.sha(payload)))
        files[name] = previous + payload
        info = metadata.setdefault(name, dict(path=name, kind=kind, record_indices=[]))
        info['record_indices'].append(index)
    service = max(r['captured_ns'] for r in records) + 10
    flush = service + 10
    for index, (name, payload) in enumerate(files.items()):
        metadata[name].update(bytes=len(payload), sha256=audit.sha(payload),
            write_started_ns=flush + index * 10, fsync_completed_ns=flush + index * 10 + 5)
    end = flush + len(metadata) * 10
    receipt = dict(schema='r9y-byte-spool/1', success=True, limit_bytes=audit.LIMIT,
        buffered_bytes=sum(len(p) for p in files.values()), record_count=len(records), records=records,
        files=list(metadata.values()), service_complete_ns=service, flush_started_ns=flush,
        flush_ended_ns=end, directory_entries_fsynced=True)
    data = deepcopy(report)
    data['service_complete'] = dict(started_monotonic_ns=90, ended_monotonic_ns=service,
        duration_s=(service - 90) / 1e9)
    data['evidence_durable'] = dict(monotonic_ns=end + 10, receipt_file='buffering_receipt.json')
    result = dict(report=data, receipt=receipt, files=files, units=deepcopy(units))
    refresh(result)
    return result


def refresh(data):
    payload = encoded(data['receipt'])
    data['files']['buffering_receipt.json'] = payload
    data['report']['evidence_durable']['receipt_sha256'] = audit.sha(payload)


def baseline():
    report = dict(schema='r9s-incumbent/1', fixture_sha256='a' * 64,
        acquisition_valid=True, all_requests_finished=True, rows=[], phase_observations={})
    units = []
    for visit in (0, 1):
        phase = f'visit{visit}'
        rows = [dict(id=f'r9r-s{i:03d}', visit=visit, phase=phase,
            submitted_prompt_ids=[10, 11, 12], generated_ids=[20, 21]) for i in range(80)]
        report['rows'].extend(rows)
        obs = report['phase_observations'][phase] = dict(before={'metrics': []}, after={'metrics': []}, batch_s=1.)
        events = [dict(kind='phase_submitted', phase=phase, visit=visit,
            requests=[dict(id=r['id'], prompt_ids=r['submitted_prompt_ids']) for r in rows], skipped=[]),
            dict(kind='phase_response', phase=phase, rows=rows, batch_s=1.),
            dict(kind='phase_observations', phase=phase, **obs)]
        units.extend((100 + 300 * visit + 100 * index, 'client_evidence.jsonl', 'jsonl', encoded(value))
                     for index, value in enumerate(events))
    units.append((700, 'complete_receipt.json', 'json', encoded(report)))
    return manifest(report, units)


def public():
    report = dict(schema='r9x-public-cohort/1', run_id='012345abcdef', rows=[], close={},
        close_calls=[], phases=[], observations={}, round_timings=[{'visit': 0}, {'visit': 1}],
        acquisition_loop_timing={'cohort_started_ns': 1200, 'cohort_ended_ns': 162000})
    units = []
    def event(stamp, kind, **values):
        value = dict(values, event=kind, monotonic_ns=stamp)
        units.append((stamp, 'client_evidence.jsonl', 'jsonl', encoded(value)))
    labels = ['warm'] + [f's{i:03d}_v{v}' for v in (0, 1) for i in range(80)]
    for index, label in enumerate(labels):
        start = (index + 1) * 1000
        sid = f'r9x-012345abcdef-{label.split("_v")[0]}'
        decoded = dict(label=label, file=label + '-decoded.pt', wire_sha256='d' * 64)
        row = dict(label=label, id=sid, submitted_at=start / 1e9, response_at=(start + 40) / 1e9,
            ended_at=(start + 80) / 1e9, response_received=True,
            returned_tensor=label + '-returned.pt', decoded_responses=[decoded])
        if not index:
            report['warmup'] = row
        else:
            report['rows'].append(row)
        event(start + 5, 'request_begin', row=dict(label=label, id=sid,
            submitted_at=row['submitted_at'], response_received=False))
        for stamp, kind, extra in [(start + 10, 'public_request_begin', {}),
                (start + 90, 'public_request_end', {'response_received': True, 'error': None})]:
            units.append((stamp, 'client_request_events.jsonl', 'jsonl', encoded(dict(
                event=kind, label=label, session_id=sid, monotonic_ns=stamp, **extra))))
        units.append((start + 20, decoded['file'], 'torch_cpu_tree', b'opaque independent tensor-loader evidence'))
        event(start + 30, 'decoded_response_saved', record=decoded)
        event(start + 45, 'request_received', row=dict(label=label, id=sid, response_received=True))
        units.append((start + 50, row['returned_tensor'], 'torch_cpu_tree', b'opaque returned CPU tensor evidence'))
        event(start + 60, 'response_saved', row=dict(label=label, id=sid, response_received=True,
            returned_tensor=row['returned_tensor'], decoded_responses=[decoded]))
        if index == 0 or index > 80:
            close = dict(id=sid, reply={'status': 'success'})
            report['close_calls'].append(close)
            report['close'][sid] = close['reply']
            event(start + 100, 'close_call', row=close)
        if index:
            phase = dict(id=sid, phase='IO_WAIT' if index <= 80 else 'COMPUTE', ack=True)
            report['phases'].append(phase)
            event(start + 105, 'phase_ack', row=phase)
            event(start + 120, 'cohort_visit_complete', row=row)
    for stamp, tag in [(1150, 'before_cohort'), (81200, 'barrier_parked'), (161200, 'final')]:
        observed = report['observations'][tag] = {'t': stamp / 1e9}
        event(stamp, 'observation', tag=tag, reply={'ok': True, 'result': observed})
    event(1200, 'cohort_start')
    event(1900, 'round_ready', visit=0)
    event(81900, 'round_ready', visit=1)
    event(81300, 'round', timing={'visit': 0})
    event(161300, 'round', timing={'visit': 1})
    event(162000, 'acquisition_loop_end')
    units.append((162100, 'client_report_preflush.json', 'json', encoded(report)))
    return manifest(report, units)


def reduce(data, arm='incumbent_lmcache'):
    return audit.evidence_facts(data['receipt'], data['files'].__getitem__, arm=arm, report=data['report'])


@pytest.mark.parametrize('arm,builder,count', [('incumbent_lmcache', baseline, 2), ('djinn_park', public, 325)])
def test_complete_reopened_immutable_evidence_positive(arm, builder, count):
    data = builder()
    result = reduce(data, arm)
    assert result['valid'], result['errors']
    assert result['actual_payload_files'] == count
    assert result['actual_payload_bytes'] == data['receipt']['buffered_bytes']
    assert result['source_manifests_verified'] is False


@pytest.mark.parametrize('change', ['failed', 'wrong_cap', 'cap_overflow', 'wrong_count',
    'bool_index', 'late_capture', 'negative_observation', 'capture_before_observation',
    'offset_gap', 'offset_overlap', 'record_hash', 'file_hash', 'missing_file', 'extra_file',
    'repeated_file', 'wrong_kind', 'wrong_file_indices', 'wrong_charge', 'early_write',
    'late_fsync', 'no_directory_fsync', 'bad_receipt_hash', 'service_after_flush', 'stale_core'])
def test_byte_or_time_failures_cannot_be_success_laundered(change):
    data = baseline()
    raw, files, report = data['receipt'], data['files'], data['report']
    if change == 'failed': raw['success'] = False
    elif change == 'wrong_cap': raw['limit_bytes'] -= 1
    elif change == 'cap_overflow': raw['buffered_bytes'] = audit.LIMIT + 1
    elif change == 'wrong_count': raw['record_count'] += 1
    elif change == 'bool_index': raw['records'][0]['index'] = False
    elif change == 'late_capture': raw['records'][-1]['captured_ns'] = raw['service_complete_ns'] + 1
    elif change == 'negative_observation': raw['records'][0]['observed_ns'] = -1
    elif change == 'capture_before_observation': raw['records'][0]['captured_ns'] = raw['records'][0]['observed_ns'] - 1
    elif change == 'offset_gap': raw['records'][1]['offset'] += 1
    elif change == 'offset_overlap': raw['records'][1]['offset'] -= 1
    elif change == 'record_hash': raw['records'][0]['sha256'] = '0' * 64
    elif change == 'file_hash': raw['files'][0]['sha256'] = '0' * 64
    elif change == 'missing_file': files.pop('client_evidence.jsonl')
    elif change == 'extra_file': raw['files'].append(dict(raw['files'][0], path='unexpected.jsonl'))
    elif change == 'repeated_file': raw['files'].append(deepcopy(raw['files'][0]))
    elif change == 'wrong_kind': raw['records'][0]['kind'] = 'torch_cpu_tree'
    elif change == 'wrong_file_indices': raw['files'][0]['record_indices'].pop()
    elif change == 'wrong_charge': raw['buffered_bytes'] -= 1
    elif change == 'early_write': raw['files'][0]['write_started_ns'] = raw['service_complete_ns'] - 1
    elif change == 'late_fsync': raw['files'][0]['fsync_completed_ns'] = raw['flush_ended_ns'] + 1
    elif change == 'no_directory_fsync': raw['directory_entries_fsynced'] = False
    elif change == 'service_after_flush': report['service_complete']['ended_monotonic_ns'] = raw['flush_ended_ns'] + 1
    elif change == 'stale_core': report['rows'][-1]['generated_ids'] = [666]
    refresh(data)
    if change == 'bad_receipt_hash': report['evidence_durable']['receipt_sha256'] = '0' * 64
    result = reduce(data)
    assert not result['valid'], change


@pytest.mark.parametrize('path', ['../escape', '/tmp/escape', 'a//b', './file', 'bad\\file', 'nul\0file'])
def test_unsafe_record_paths_refuse_without_reading_them(path):
    data = baseline()
    data['receipt']['records'][0]['path'] = path
    refresh(data)
    assert not reduce(data)['valid']


@pytest.mark.parametrize('change', ['omit_phase', 'wrong_session', 'wrong_output', 'lazy_later_value'])
def test_rehashed_consistent_bytes_still_require_real_protocol_observations(change):
    data = baseline()
    units = data['units']
    if change == 'omit_phase':
        units.pop(1)
    else:
        index = 0 if change == 'wrong_session' else 1
        when, name, kind, payload = units[index]
        value = json.loads(payload)
        if change == 'wrong_session': value['requests'][-1]['id'] = 'other-owner'
        elif change == 'wrong_output': value['rows'][-1]['generated_ids'] = []
        else: value['rows'] = deepcopy(data['report']['rows'][80:])
        units[index] = (when, name, kind, encoded(value))
    rebuilt = manifest(data['report'], units)
    assert not reduce(rebuilt)['valid']


@pytest.mark.parametrize('change', ['missing_response', 'late_mutable_start', 'missing_close', 'missing_marker', 'wrong_tensor', 'future_clock'])
def test_full_public_observation_contract_not_just_file_checksums(change):
    data = public()
    units = data['units']
    if change == 'wrong_tensor':
        index = next(i for i, unit in enumerate(units) if unit[2] == 'torch_cpu_tree')
        units.pop(index)
    else:
        for index, (when, name, kind, payload) in enumerate(units):
            if kind != 'jsonl': continue
            row = json.loads(payload)
            selected = ((change == 'missing_response' and row.get('event') == 'request_received')
                or (change == 'missing_close' and row.get('event') == 'close_call')
                or (change == 'missing_marker' and row.get('event') == 'public_request_end')
                or (change in ('late_mutable_start', 'future_clock') and row.get('event') == 'request_begin'))
            if not selected: continue
            if change == 'late_mutable_start':
                row['row']['response_received'] = True
                units[index] = (when, name, kind, encoded(row))
            elif change == 'future_clock':
                row['monotonic_ns'] += 5000
                units[index] = (when, name, kind, encoded(row))
            else: units.pop(index)
            break
    rebuilt = manifest(data['report'], units)
    assert not reduce(rebuilt, 'djinn_park')['valid']


def test_actual_sink_serializes_core_before_endpoint_and_reopens_bytes(tmp_path):
    from OSDI_Evaluation.resubmission_fleet.evidence_buffering.sink import Sink
    fixture = baseline()
    sink = Sink(tmp_path)
    core = None
    for _, name, kind, payload in fixture['units']:
        value = json.loads(payload)
        sink.record(name, value, jsonl=kind == 'jsonl')
        if name == 'complete_receipt.json': core = deepcopy(value)
    end = time.monotonic_ns()
    receipt = sink.flush(service_complete_ns=end)
    payload = encoded(receipt)
    # Test-owned metadata; real adapters fsync this file and its directory.
    (tmp_path / 'buffering_receipt.json').write_bytes(payload)
    core['service_complete'] = dict(started_monotonic_ns=end - 100, ended_monotonic_ns=end, duration_s=100 / 1e9)
    core['evidence_durable'] = dict(monotonic_ns=time.monotonic_ns(), receipt_file='buffering_receipt.json', receipt_sha256=audit.sha(payload))
    result = audit.evidence_facts(receipt, lambda name: (tmp_path / name).read_bytes(), arm='incumbent_lmcache', report=core)
    assert result['valid'], result['errors']


def timing(shift=0):
    points = [100, 110, 111, 130, 140, 150, 160, 180, 200]
    names = ('process_started_ns', 'cohort_started_ns', 'round0_started_ns', 'round0_ended_ns',
        'round1_started_ns', 'round1_ended_ns', 'service_completed_ns', 'evidence_durable_ns', 'exit_observed_ns')
    data = {key: (value + shift) * 10**9 for key, value in zip(names, points)}
    data.update(service_s=50., durable_s=70., episode_s=100., clock_host='same-host', clock_boot_id='same-boot', timings_reused_from=None)
    return data


def block():
    cells, attempts = [], []
    for index, arm in enumerate(audit.ARMS):
        cell = dict(arm=arm, capture_id=f'new_y_{index}', run_id=f'unique_run_{index}', qualified=True,
            source_manifests_verified=True, failures=[], complete_sessions=80, delivered_responses=160, scored_tokens=320,
            measurement_policy=audit.POLICY, buffer_limit_bytes=audit.LIMIT,
            device_identity=dict(name='NVIDIA A40', uuid='same-gpu', total_bytes=44 * 2**30),
            numerical_policy='r9s-full-projection-fp32-0.05nat', timing=timing(index * 200))
        cell.update({key: 'a' * 64 for key in ('capture_manifest_sha256', 'audit_manifest_sha256',
            'source_lock_sha256', 'fixture_sha256', 'oracle_lineage_sha256')})
        cells.append(cell)
        attempts.append(dict(arm=arm, capture_id=cell['capture_id'], run_id=cell['run_id'], started_ns=(99 + index * 200) * 10**9))
    return cells, attempts


def test_three_endpoints_and_exact_two_fresh_arms_positive():
    result = audit.complete_block(*block())
    assert result['valid'], result['errors']
    assert result['ratios'] == {'incumbent_lmcache': {'service_s': 1., 'durable_s': 1., 'episode_s': 1.}}
    assert result['scientific_verdict'] == 'NARROW'
    assert audit.endpoint_facts(timing())['elapsed']['deferred_evidence_s'] == 20.


@pytest.mark.parametrize('change', ['old_policy', 'old_timing', 'missing_arm', 'extra_arm', 'reversed',
    'failed', 'partial', 'unsealed', 'other_source', 'other_gpu', 'other_boot', 'run_mismatch',
    'old_ratio_import', 'early_durable', 'late_service', 'wrong_duration', 'overlap'])
def test_no_partial_old_or_mismatched_comparison(change):
    cells, attempts = block()
    if change == 'old_policy': cells[0]['measurement_policy'] = 'r9x'
    elif change == 'old_timing': cells[0]['timing'].pop('service_completed_ns')
    elif change == 'missing_arm': cells.pop()
    elif change == 'extra_arm': cells.append(deepcopy(cells[1]))
    elif change == 'reversed': cells.reverse()
    elif change == 'failed': cells[0]['qualified'] = False
    elif change == 'partial': cells[0]['delivered_responses'] = 159
    elif change == 'unsealed': cells[0]['audit_manifest_sha256'] = None
    elif change == 'other_source': cells[1]['source_lock_sha256'] = 'b' * 64
    elif change == 'other_gpu': cells[1]['device_identity']['uuid'] = 'another'
    elif change == 'other_boot': cells[1]['timing']['clock_boot_id'] = 'rebooted'
    elif change == 'run_mismatch': attempts[1]['run_id'] = 'someone-else'
    elif change == 'old_ratio_import': cells[0]['timing']['timings_reused_from'] = 'old_x_capture'
    elif change == 'early_durable': cells[0]['timing']['evidence_durable_ns'] = 150 * 10**9
    elif change == 'late_service': cells[0]['timing']['service_completed_ns'] = 210 * 10**9
    elif change == 'wrong_duration': cells[0]['timing']['service_s'] = 1.
    else: attempts[1]['started_ns'] = 101 * 10**9
    result = audit.complete_block(cells, attempts)
    assert not result['valid'] and result['ratios'] is None, change
