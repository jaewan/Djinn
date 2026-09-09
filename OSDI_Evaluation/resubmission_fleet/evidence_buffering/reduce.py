"""CPU-only independent R9-Y byte-spool and complete-work reduction.

Source custody, safe capture-root loaders, installed/runtime identity, the X
semantic/numerical/lifecycle reducers, and observed process/clock binding remain
the outer auditor's obligations. A valid byte manifest cannot by itself prove
when Python serialized an object: that requires the qualified, captured sink
implementation. This reader verifies its complete recorded byte/timing contract.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

FLEET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLEET))
from small_matched import reduce as previous

ARMS = ('djinn_park', 'incumbent_lmcache')
POLICY = 'r9y-client-evidence-buffering/1'
LIMIT = 512 * 1024**2
SCOPE = ('One fresh two-arm complete80/8K synthetic observation with client-side '
         'evidence buffering. Service-complete, evidence-durable and full episode '
         'are separate endpoints. No comparison to old R9-X durations, no '
         'instrumentation-speedup attribution without a fresh durable control, '
         'no significance, SLO, application-quality or C2/C3 novelty claim.')


def obj(value):
    return value if type(value) is dict else {}


def seq(value):
    return value if type(value) is list else []


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def ordered(*values):
    return all(number(x) for x in values) and all(x <= y for x, y in zip(values, values[1:]))


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def path_ok(value):
    return (type(value) is str and bool(value) and '\\' not in value and '\x00' not in value
        and not PurePosixPath(value).is_absolute() and str(PurePosixPath(value)) == value
        and all(part not in ('', '.', '..') for part in PurePosixPath(value).parts))


def same(left, right):
    return previous._plain_equal(left, right)


def done(checks, **extra):
    return dict(valid=bool(checks) and all(checks.values()), checks=checks,
        errors=[name for name, passed in checks.items() if not passed],
        source_manifests_verified=False, **extra)


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('non-finite JSON constant: ' + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant)


def endpoint_facts(timing):
    """Mathematical endpoints only; the outer auditor binds actual event stamps."""
    data = obj(timing)
    names = ('process_started_ns', 'cohort_started_ns', 'round0_started_ns',
        'round0_ended_ns', 'round1_started_ns', 'round1_ended_ns',
        'service_completed_ns', 'evidence_durable_ns', 'exit_observed_ns')
    checks = {'actual_integer_ordered_endpoints': all(integer(data.get(k), 1) for k in names)
            and ordered(*(data.get(k) for k in names)),
        'same_host_clock_identity': all(type(data.get(k)) is str and bool(data[k]) for k in ('clock_host', 'clock_boot_id')),
        'fresh_not_reused_timing': 'timings_reused_from' in data and data['timings_reused_from'] is None}
    elapsed = {}
    if checks['actual_integer_ordered_endpoints']:
        elapsed = dict(service_s=(data['service_completed_ns'] - data['cohort_started_ns']) / 1e9,
            durable_s=(data['evidence_durable_ns'] - data['cohort_started_ns']) / 1e9,
            episode_s=(data['exit_observed_ns'] - data['process_started_ns']) / 1e9,
            deferred_evidence_s=(data['evidence_durable_ns'] - data['service_completed_ns']) / 1e9)
        for key in ('service_s', 'durable_s', 'episode_s'):
            checks[key + '.matches_observed_bracket'] = (number(data.get(key)) and data[key] > 0
                and math.isclose(data[key], elapsed[key], rel_tol=0, abs_tol=1e-8))
    return done(checks, elapsed=elapsed,
        endpoint_scope='service includes immutable snapshot/validation; durable adds client flush; episode includes worker exit')


def _inventory(arm, report):
    if arm == 'incumbent_lmcache':
        return {'client_evidence.jsonl': 'jsonl', 'complete_receipt.json': 'json'}
    if arm != 'djinn_park':
        raise ValueError('unselected arm')
    rows = [obj(report.get('warmup'))] + seq(report.get('rows'))
    labels = ['warm'] + [f's{i:03d}_v{visit}' for visit in (0, 1) for i in range(80)]
    if [obj(row).get('label') for row in rows] != labels:
        raise ValueError('expected warm and all160 public rows')
    result = {'client_evidence.jsonl': 'jsonl', 'client_request_events.jsonl': 'jsonl',
              'client_report_preflush.json': 'json'}
    for row in rows:
        decoded = seq(row.get('decoded_responses'))
        if len(decoded) != 1:
            raise ValueError('expected exactly one actual decoded response')
        for name in (row.get('returned_tensor'), obj(decoded[0]).get('file')):
            if not path_ok(name) or name in result:
                raise ValueError('missing/duplicate/unsafe public tensor file')
            result[name] = 'torch_cpu_tree'
    return result


def _public_journal(report, journal, request_events):
    """Bind immutable observations to final rows without demanding future fields."""
    data = obj(report)
    rows = [obj(data.get('warmup'))] + seq(data.get('rows'))
    labels = [obj(r).get('label') for r in rows]
    by_label = {obj(row).get('label'): obj(row) for row in rows}
    required = dict(request_begin=161, decoded_response_saved=161, request_received=161,
        response_saved=161, close_call=81, observation=3, cohort_start=1,
        round_ready=2, phase_ack=160, cohort_visit_complete=160, round=2, acquisition_loop_end=1)
    checks = {'public_exact_observation_inventory': Counter(obj(e).get('event') for e in journal) == Counter(required)}
    for event in ('request_begin', 'request_received', 'response_saved', 'cohort_visit_complete'):
        snapshots = [obj(obj(e).get('row')) for e in journal if obj(e).get('event') == event]
        wanted = labels[1:] if event == 'cohort_visit_complete' else labels
        checks[event + '.all_actual_rows'] = [r.get('label') for r in snapshots] == wanted
        for index, row in enumerate(snapshots):
            final = by_label.get(row.get('label'), {})
            excluded = {'response_received'} if event == 'request_begin' else set()
            checks[f'{event}.{index}.immutable_observation_matches'] = (bool(row)
                and all(k in final and same(v, final[k]) for k, v in row.items() if k not in excluded)
                and (row.get('response_received') is False if event == 'request_begin' else row.get('response_received') is True))
    captured = [obj(obj(e).get('record')) for e in journal if obj(e).get('event') == 'decoded_response_saved']
    checks['decoded_receipts_bound'] = same(captured, [obj(r).get('decoded_responses', [None])[0] for r in rows])
    by_event = {kind: {obj(obj(e).get('record') if kind == 'decoded_response_saved' else obj(e).get('row')).get('label'): obj(e)
        for e in journal if obj(e).get('event') == kind}
        for kind in ('request_begin', 'decoded_response_saved', 'request_received', 'response_saved')}
    for index, row in enumerate(rows):
        label = row.get('label')
        stamps = {kind: obj(values.get(label)).get('monotonic_ns') for kind, values in by_event.items()}
        checks[f'row{index}.recorded_observation_order'] = (all(integer(x, 1) for x in stamps.values())
            and all(number(row.get(k)) for k in ('submitted_at', 'response_at', 'ended_at'))
            and ordered(row['submitted_at'] * 1e9, stamps['request_begin'], stamps['decoded_response_saved'],
                row['response_at'] * 1e9, stamps['request_received'], stamps['response_saved'], row['ended_at'] * 1e9))
    for event, field in (('close_call', 'close_calls'), ('phase_ack', 'phases')):
        checks[event + '.actual_receipts_bound'] = same([obj(e).get('row') for e in journal if obj(e).get('event') == event], data.get(field))
    observations = [obj(e) for e in journal if obj(e).get('event') == 'observation']
    checks['actual_barrier_observations_bound'] = ([e.get('tag') for e in observations] == ['before_cohort', 'barrier_parked', 'final']
        and all(obj(e.get('reply')).get('ok') is True and same(obj(e.get('reply')).get('result'),
            obj(data.get('observations')).get(e.get('tag'))) for e in observations))
    checks['actual_round_receipts_bound'] = same([obj(e).get('timing') for e in journal if obj(e).get('event') == 'round'], data.get('round_timings'))
    expected_requests = [(label, event) for label in labels for event in ('public_request_begin', 'public_request_end')]
    checks['all_actual_request_markers'] = [(obj(e).get('label'), obj(e).get('event')) for e in request_events] == expected_requests
    for index, row in enumerate(rows):
        begin = obj(request_events[2 * index]) if 2 * index < len(request_events) else {}
        end = obj(request_events[2 * index + 1]) if 2 * index + 1 < len(request_events) else {}
        checks[f'request{index}.observed_completion_markers'] = (begin.get('session_id') == row.get('id') == end.get('session_id')
            and end.get('response_received') is True and end.get('error') is None
            and number(row.get('submitted_at')) and number(row.get('ended_at'))
            and ordered(row['submitted_at'] * 1e9, begin.get('monotonic_ns'), row['ended_at'] * 1e9, end.get('monotonic_ns')))
    return checks


def _baseline_journal(report, journal):
    checks = {'baseline_six_phase_observations': len(journal) == 6}
    for visit in (0, 1):
        phase = f'visit{visit}'
        rows = [obj(row) for row in seq(report.get('rows')) if obj(row).get('visit') == visit]
        observations = obj(obj(report.get('phase_observations')).get(phase))
        expected = [dict(kind='phase_submitted', phase=phase, visit=visit,
            requests=[dict(id=row.get('id'), prompt_ids=row.get('submitted_prompt_ids')) for row in rows], skipped=[]),
            dict(kind='phase_response', phase=phase, rows=rows, batch_s=observations.get('batch_s')),
            dict(kind='phase_observations', phase=phase, **observations)]
        actual = journal[visit * 3:visit * 3 + 3]
        checks[phase + '.actual_immutable_protocol_snapshots'] = len(rows) == 80 and same(actual, expected)
    return checks


def evidence_facts(receipt, bytes_loader, *, arm, report):
    """Reopen every actual byte file and every immutable serialized record slice.

    ``bytes_loader`` is capture-root confined by the caller. Unknown payloads,
    dropped records, gaps/overlaps, mutable-value substitution and late snapshots
    cannot be laundered through a success flag or aggregate byte count.
    """
    raw, data = obj(receipt), obj(report)
    records, files = seq(raw.get('records')), seq(raw.get('files'))
    service, durable = obj(data.get('service_complete')), obj(data.get('evidence_durable'))
    begin, end = service.get('started_monotonic_ns'), service.get('ended_monotonic_ns')
    checks = {'selected_arm': arm in ARMS, 'sink_schema_success': raw.get('schema') == 'r9y-byte-spool/1'
        and raw.get('success') is True and raw.get('error') is None,
        'directory_entries_durably_flushed': raw.get('directory_entries_fsynced') is True,
        'strict512MiB_byte_cap': type(raw.get('limit_bytes')) is int and raw['limit_bytes'] == LIMIT
        and integer(raw.get('buffered_bytes'), 1) and raw['buffered_bytes'] <= LIMIT,
        'service_complete_is_real_positive_bracket': integer(begin, 1) and integer(end, 1) and begin < end
        and number(service.get('duration_s')) and math.isclose(service['duration_s'], (end - begin) / 1e9, rel_tol=0, abs_tol=1e-8),
        'same_service_stamp_and_ordered_flush': raw.get('service_complete_ns') == end
        and all(integer(raw.get(k), 1) for k in ('service_complete_ns', 'flush_started_ns', 'flush_ended_ns'))
        and integer(durable.get('monotonic_ns'), 1) and ordered(end, raw.get('flush_started_ns'), raw.get('flush_ended_ns'), durable.get('monotonic_ns')),
        'all_serialized_record_indices': 0 < len(records) <= 4096 and [obj(r).get('index') for r in records] == list(range(len(records)))
        and all(type(obj(r).get('index')) is int for r in records)
        and type(raw.get('record_count')) is int and raw['record_count'] == len(records)}
    expected, parsed, actual_count, actual_bytes = {}, {}, 0, 0
    try:
        expected = _inventory(arm, data)
        checks['known_complete_payload_inventory'] = ([obj(f).get('path') for f in files]
            and len(files) == len(expected) and {obj(f).get('path') for f in files} == set(expected)) is True
    except (TypeError, ValueError, KeyError):
        checks['known_complete_payload_inventory'] = False
    grouped = defaultdict(list)
    record_bytes = 0
    previous_capture = None
    for index, value in enumerate(records):
        row = obj(value)
        name = row.get('path')
        good_path = path_ok(name) and name in expected and row.get('kind') == expected.get(name)
        checks[f'record{index}.declared_payload_and_capture'] = (good_path and integer(row.get('observed_ns'), 1)
            and integer(row.get('captured_ns'), 1) and ordered(row.get('observed_ns'), row.get('captured_ns'), end)
            and (previous_capture is None or ordered(previous_capture, row.get('captured_ns')))
            and integer(row.get('offset')) and integer(row.get('bytes'), 1) and digest(row.get('sha256')))
        previous_capture = row.get('captured_ns')
        if good_path:
            grouped[name].append(row)
        if integer(row.get('bytes')):
            record_bytes += row['bytes']
    checks['all_record_bytes_charged'] = record_bytes == raw.get('buffered_bytes') and record_bytes <= LIMIT
    for index, value in enumerate(files):
        file = obj(value)
        name = file.get('path')
        key = f'file{index}'
        try:
            if not path_ok(name) or name not in expected:
                raise ValueError('unknown/unsafe payload')
            payload = bytes_loader(name)
            if type(payload) is not bytes:
                raise ValueError('actual immutable byte loader required')
            rows = grouped[name]
            checks[key + '.actual_bytes_hash_and_flush'] = (file.get('kind') == expected[name]
                and integer(file.get('bytes'), 1) and file['bytes'] == len(payload)
                and digest(file.get('sha256')) and file['sha256'] == sha(payload)
                and integer(file.get('write_started_ns'), 1) and integer(file.get('fsync_completed_ns'), 1)
                and ordered(raw.get('flush_started_ns'), file['write_started_ns'], file['fsync_completed_ns'], raw.get('flush_ended_ns')))
            checks[key + '.complete_record_inventory'] = (bool(rows) and same(file.get('record_indices'), [r.get('index') for r in rows])
                and (expected[name] == 'jsonl' or len(rows) == 1))
            offset = 0
            for record in rows:
                amount = record.get('bytes')
                valid = integer(amount, 1) and integer(record.get('offset')) and record['offset'] == offset
                piece = payload[offset:offset + amount] if valid else b''
                checks[f'record{record.get("index")}.actual_slice'] = valid and len(piece) == amount and sha(piece) == record.get('sha256')
                offset += amount if integer(amount) else 0
                actual_count += 1
            checks[key + '.no_unrecorded_tail'] = offset == len(payload)
            actual_bytes += len(payload)
            if expected[name] == 'json':
                parsed[name] = strict_json(payload)
            elif expected[name] == 'jsonl':
                parsed[name] = [strict_json(line) for line in payload.splitlines()]
                checks[key + '.one_immutable_json_event_per_record'] = len(parsed[name]) == len(rows)
                checks[key + '.recorded_json_observation_clocks'] = all(type(event) is dict
                    and ('monotonic_ns' not in event or event['monotonic_ns'] == record.get('observed_ns'))
                    for event, record in zip(parsed[name], rows))
        except (TypeError, ValueError, KeyError, OSError, UnicodeError) as exc:
            checks[key + '.actual_file_readable:' + type(exc).__name__] = False
    checks['every_raw_record_accounted_once'] = actual_count == len(records)
    checks['physical_payload_bytes_match_retained_snapshot_bytes'] = actual_bytes == record_bytes
    try:
        receipt_payload = bytes_loader('buffering_receipt.json')
        checks['actual_durable_sink_receipt_hash'] = (durable.get('receipt_file') == 'buffering_receipt.json'
            and type(receipt_payload) is bytes and digest(durable.get('receipt_sha256'))
            and durable['receipt_sha256'] == sha(receipt_payload) and same(strict_json(receipt_payload), raw))
    except (TypeError, ValueError, OSError, KeyError, UnicodeError):
        checks['actual_durable_sink_receipt_hash'] = False
    core_name = 'client_report_preflush.json' if arm == 'djinn_park' else 'complete_receipt.json'
    core = obj(parsed.get(core_name))
    required = ({'schema', 'rows', 'observations', 'phases', 'close', 'close_calls', 'warmup', 'run_id', 'acquisition_loop_timing'}
        if arm == 'djinn_park' else {'schema', 'rows', 'phase_observations', 'fixture_sha256', 'acquisition_valid', 'all_requests_finished'})
    checks['complete_report_immutable_before_endpoint'] = (required <= set(core)
        and not {'service_complete', 'evidence_durable', 'complete_cohort'} & set(core)
        and all(k in data and same(v, data[k]) for k, v in core.items()))
    try:
        journal = parsed['client_evidence.jsonl']
        checks.update(_public_journal(data, journal, parsed['client_request_events.jsonl']) if arm == 'djinn_park'
            else _baseline_journal(data, journal))
    except (TypeError, ValueError, KeyError, IndexError):
        checks['actual_immutable_observation_bindings'] = False
    return done(checks, schema='r9y-evidence-reduction/1', arm=arm,
        buffered_bytes=raw.get('buffered_bytes'), actual_payload_bytes=actual_bytes,
        actual_payload_files=len(files), actual_serialized_records=actual_count,
        service_completed_ns=end, evidence_durable_ns=durable.get('monotonic_ns'),
        physical_process_RSS_is_separately_monitored=True,
        immutable_capture_timing_requires_qualified_sink_source=True)


def complete_block(cells, attempts):
    """Exactly two fresh Y policies; no numerical use of old X observations."""
    rows, offered = seq(cells), seq(attempts)
    checks = {'prospective_two_arm_order': [obj(c).get('arm') for c in rows] == list(ARMS),
              'two_raw_attempts': [obj(a).get('arm') for a in offered] == list(ARMS)}
    identities, common, previous_end, durations = set(), None, None, {}
    for index, value in enumerate(rows):
        cell = obj(value)
        attempt = obj(offered[index]) if index < len(offered) else {}
        capture, timing = cell.get('capture_id'), obj(cell.get('timing'))
        checks[f'arm{index}.unique_fresh_attempt'] = (type(capture) is str and bool(capture) and capture not in identities
            and capture == attempt.get('capture_id') and cell.get('run_id') == attempt.get('run_id')
            and type(cell.get('run_id')) is str and bool(cell['run_id']) and integer(attempt.get('started_ns'), 1))
        if type(capture) is str:
            identities.add(capture)
        checks[f'arm{index}.same_selected_buffer_policy'] = (cell.get('measurement_policy') == POLICY
            and type(cell.get('buffer_limit_bytes')) is int and cell['buffer_limit_bytes'] == LIMIT)
        checks[f'arm{index}.all_work_and_source_qualified'] = (cell.get('qualified') is True
            and cell.get('source_manifests_verified') is True and cell.get('failures') == []
            and all(type(cell.get(k)) is int and cell[k] == n for k, n in
                    [('complete_sessions', 80), ('delivered_responses', 160), ('scored_tokens', 320)])
            and all(digest(cell.get(k)) for k in ('capture_manifest_sha256', 'audit_manifest_sha256',
                'source_lock_sha256', 'fixture_sha256', 'oracle_lineage_sha256')))
        selected = [cell.get(k) for k in ('device_identity', 'fixture_sha256', 'source_lock_sha256',
            'oracle_lineage_sha256', 'numerical_policy', 'measurement_policy')]
        selected += [timing.get('clock_host'), timing.get('clock_boot_id')]
        if common is None:
            common = selected
        device = obj(cell.get('device_identity'))
        checks[f'arm{index}.same_hardware_inputs_and_policies'] = (same(common, selected)
            and device.get('name') == 'NVIDIA A40' and type(device.get('uuid')) is str and bool(device['uuid'])
            and integer(device.get('total_bytes'), 1) and cell.get('numerical_policy') == 'r9s-full-projection-fp32-0.05nat')
        endpoint = endpoint_facts(timing)
        checks[f'arm{index}.actual_distinct_endpoints'] = endpoint['valid']
        checks[f'arm{index}.sequential_no_overlap'] = (ordered(attempt.get('started_ns'), timing.get('process_started_ns'))
            and (previous_end is None or ordered(previous_end, attempt.get('started_ns'))))
        previous_end = timing.get('exit_observed_ns')
        durations[cell.get('arm')] = endpoint.get('elapsed', {})
    result = done(checks, schema='r9y-buffered-comparison/1', scientific_verdict='NARROW',
        ratios=None, cells=rows, attempts=offered, scope=SCOPE)
    if result['valid']:
        result['ratios'] = {'incumbent_lmcache': {key: durations['djinn_park'][key] / durations['incumbent_lmcache'][key]
            for key in ('service_s', 'durable_s', 'episode_s')}}
    return result
