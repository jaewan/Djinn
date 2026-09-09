"""R9-R fixture and evidence helpers; no runtime/model import on import."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'OSDI_Evaluation/resubmission_continuation'))
from evidence import digest, seal, snapshot, verify, write_json

MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
CACHE = Path('/home/anna_yoon/.cache/huggingface/hub')
MODEL_PATH = CACHE / 'models--Qwen--Qwen2.5-7B-Instruct/snapshots' / REVISION
G = 2
KV_BYTES_PER_TOKEN = 57344


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fixture(n, context, tokenizer):
    if type(n) is not int or n < 1 or context not in (512, 8192):
        raise ValueError('unsupported frozen fleet geometry')
    body = tokenizer.encode('The shared library contains records of independent research sessions. '
                            'Each record has a title, a date, and notes about completed work.\n',
                            add_special_tokens=False)
    tail = tokenizer.encode('\nContinue the record: The next experiment will', add_special_tokens=False)
    rows = []
    for i in range(n):
        sid = f'r9r-s{i:03d}'
        header = tokenizer.encode(f'Session {i}: this is a private research record.\n',
                                  add_special_tokens=False)
        remaining = context - len(header) - len(tail)
        ids = header + (body * (remaining // len(body) + 1))[:remaining] + tail
        rows.append({'id': sid, 'prompt_ids': ids,
                     'tool_ids': [1000 + i, 220, 2000 + i, 11, 3000 + i, 220, 4000 + i, 13]})
    return {'schema': 'r9r-fixture/1', 'model': MODEL, 'revision': REVISION,
            'context': context, 'n': n, 'generated_tokens': G, 'visits': 2,
            'construction': 'synthetic distinct-prefix token transcript; not application quality',
            'rows': rows}


def boundary(prompt, generated, tool):
    if len(generated) != G or any(type(i) is not int for i in prompt + generated + tool):
        raise ValueError('malformed token boundary')
    return {'cached_length': len(prompt) + G - 1,
            'suffix': generated[-1:] + tool,
            'full_prompt': prompt + generated + tool}


def select_reference(reference, n):
    """A declared prefix population, never selection by successful outcome."""
    import copy
    if n not in (8, 80) or n > reference['fixture']['n']:
        raise ValueError('R3 population must be 8 or 80 and covered by the reference')
    selected = copy.deepcopy(reference)
    selected['fixture']['n'] = n
    selected['fixture']['rows'] = selected['fixture']['rows'][:n]
    ids = {r['id'] for r in selected['fixture']['rows']}
    selected['rows'] = [r for r in selected['rows'] if r['id'] in ids]
    selected['fixture_sha256'] = identity(selected['fixture'])
    return selected


def reduce_pilot(report, reference):
    """Validate delivered outputs separately from lifecycle and measurement."""
    import math
    from r9s_reference import reference_ready
    fx = reference['fixture']
    rows = report.get('rows', [])
    refs = {(r['id'], r['visit']): r for r in reference['rows']}
    keys = [(r.get('id'), r.get('visit')) for r in rows]
    expected = [(r['id'], v) for r in fx['rows'] for v in range(2)]
    checks = {'complete_accounting': sorted(keys) == sorted(expected) and len(keys) == len(set(keys)),
              'fixture_identity': report.get('fixture_sha256') == identity(fx),
              'reference_policy_qualified': reference_ready(reference),
              'client_gpu_free': report.get('client_visible_gpus') == 0 and report.get('client_cuda_initialized') is False,
              'known_arm': report.get('arm') in ('djinn_resident', 'djinn_park', 'incumbent'),
              'response_status_consistent': all(type(r.get('attempted')) is bool and type(r.get('response_received')) is bool and
                  (not r['response_received'] or r['attempted']) and ('generated_ids' not in r or r['response_received']) for r in rows),
              'no_acquisition_error': not report.get('failure') and not report.get('journal_errors') and
                  not any(r.get('evidence_error') for r in rows)}
    if reference.get('schema') == 'r9r-reference/1':
        checks['native_controls_agree'] = reference.get('native_controls_agree') is True
    correct = {}
    successful = {}
    errors = []
    mismatches = []
    indexed = {}
    for key in expected:
        matches = [r for r in rows if (r.get('id'), r.get('visit')) == key]
        r = matches[0] if len(matches) == 1 else {}
        indexed[key] = r
        received = r.get('response_received') is True or 'generated_ids' in r
        tokens = r.get('generated_ids')
        correct[key] = (len(matches) == 1 and received and isinstance(tokens, list) and len(tokens) == G and all(type(t) is int for t in tokens) and
            r.get('generated_ids') == refs.get(key, {}).get('generated_ids') and
            r.get('full_prompt_ids') == refs.get(key, {}).get('prompt_ids'))
        successful[key] = correct[key] and not any(r.get(field) for field in
            ('error', 'generation_error', 'lifecycle_errors', 'evidence_error'))
        error = r.get('generation_error') or r.get('error') or r.get('lifecycle_errors')
        # An error AFTER a response cannot exempt its tokens/input/KV from audit.
        if (received and not correct[key]) or (not received and not error):
            mismatches.append(key)
        if not correct[key]:
            errors.append({'id': key[0], 'visit': key[1], 'error': error,
                           'expected_ids': refs.get(key, {}).get('generated_ids'), 'actual_ids': r.get('generated_ids')})
    checks['no_silent_output_or_input_mismatch'] = not mismatches

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    def ordered(*values):
        return all(finite(v) for v in values) and all(a <= b for a, b in zip(values, values[1:]))

    start, end, elapsed = (report.get(k) for k in ('cohort_started', 'cohort_ended', 'cohort_s'))
    timing_ok = (ordered(start, end) and finite(elapsed) and elapsed > 0 and
                 math.isclose(end - start, elapsed, rel_tol=1e-9, abs_tol=1e-6))
    rounds = report.get('round_timings', [])
    timing_ok = timing_ok and len(rounds) == 2 and [r.get('visit') for r in rounds] == [0, 1]
    if timing_ok:
        previous = start
        for v, round_ in enumerate(rounds):
            ready, work_end, observed = (round_.get(k) for k in ('ready_at', 'work_ended_at', 'observation_ended_at'))
            timing_ok = timing_ok and ordered(previous, ready, work_end, observed, end)
            previous = observed
            previous_visit_end = ready
            for case in fx['rows']:
                r = indexed[(case['id'], v)]
                timing_ok = timing_ok and r.get('ready_at') == ready
                if report.get('arm') == 'incumbent':
                    timing_ok = timing_ok and ordered(ready, r.get('batch_submitted_at'), r.get('batch_response_at'), work_end)
                else:
                    begin, finish = r.get('visit_started_at'), r.get('visit_ended_at')
                    timing_ok = timing_ok and ordered(previous_visit_end, begin, finish, work_end)
                    previous_visit_end = finish
                    if r.get('attempted', 'generated_ids' in r):
                        submitted, responded = r.get('submitted_at'), r.get('response_at')
                        timing_ok = timing_ok and ordered(begin, submitted, responded, finish) and finite(r.get('request_ms'))
                        if timing_ok:
                            timing_ok = math.isclose((responded - submitted) * 1000, r['request_ms'], rel_tol=1e-9, abs_tol=1e-5)
                    duration = r.get('visit_with_phase_and_close_ms')
                    timing_ok = timing_ok and finite(duration)
                    if timing_ok:
                        timing_ok = math.isclose((finish - begin) * 1000, duration, rel_tol=1e-9, abs_tol=1e-5)
                    if 'close_started_at' in r or 'close_ended_at' in r:
                        timing_ok = timing_ok and ordered(begin, r.get('close_started_at'), r.get('close_ended_at'), finish)
                    for phase in ('park', 'restore'):
                        if phase + '_started_at' in r or phase + '_ended_at' in r:
                            timing_ok = timing_ok and ordered(begin, r.get(phase + '_started_at'), r.get(phase + '_ended_at'), finish)
                    if report.get('arm') == 'djinn_park' and successful[(case['id'], v)]:
                        if v:
                            timing_ok = timing_ok and ordered(begin, r.get('restore_started_at'), r.get('restore_ended_at'), r.get('submitted_at'))
                        else:
                            timing_ok = timing_ok and ordered(r.get('response_at'), r.get('park_started_at'), r.get('park_ended_at'), finish)
                    if v and r.get('attempted', 'generated_ids' in r):
                        timing_ok = timing_ok and ordered(r.get('response_at'), r.get('close_started_at'), r.get('close_ended_at'), finish)
    checks['valid_cohort_round_and_visit_timing'] = bool(timing_ok)

    if report.get('arm', '').startswith('djinn_'):
        checks['close_all_offered'] = set(report.get('close', {})) == {r['id'] for r in fx['rows']} and all(
            c.get('status') == 'success' for c in report.get('close', {}).values())
        checks['no_kv_in_successful_response'] = all(not (r.get('response_received') is True or 'generated_ids' in r) or
            (r.get('kv_scan_complete') is True and r.get('kv_hits') == []) for r in rows)
        observations = report.get('observations', {})
        checks['all_barriers_observed'] = all(tag in observations for tag in ('before_cohort', 'round0', 'round1', 'final'))
        final = observations.get('final', {})
        checks['final_absence'] = ('sessions' in final and 'host_mappings' in final and
            not any(sid.startswith('r9r-') for sid in list(final['sessions']) + list(final['host_mappings'])))
        barrier = observations.get('round0', {})
        active = {c['id'] for c in fx['rows'] if successful[(c['id'], 0)]}
        offered = {c['id'] for c in fx['rows']}
        sessions = barrier.get('sessions', {})
        mappings = barrier.get('host_mappings', {})
        checks['barrier_live_population'] = 'sessions' in barrier and set(sessions).intersection(offered) == active
        if report['arm'] == 'djinn_park':
            checks['all_successful_first_visits_physically_parked'] = set(mappings).intersection(offered) == active and all(
                mappings.get(c['id']) == (len(c['prompt_ids']) + G - 1) * KV_BYTES_PER_TOKEN and
                sessions.get(c['id'], {}).get('kv_resident') is False and
                sessions.get(c['id'], {}).get('is_swapped') is True and
                sessions.get(c['id'], {}).get('device_bytes') == 0
                for c in fx['rows'] if c['id'] in active)
        else:
            checks['all_successful_first_visits_physically_resident'] = not set(mappings).intersection(offered) and all(
                sessions.get(c['id'], {}).get('kv_resident') is True and
                sessions.get(c['id'], {}).get('is_swapped') is False and
                sessions.get(c['id'], {}).get('cache_len') == len(c['prompt_ids']) + G - 1 and
                sessions.get(c['id'], {}).get('device_bytes') == (len(c['prompt_ids']) + G - 1) * KV_BYTES_PER_TOKEN
                for c in fx['rows'] if c['id'] in active)
            swaps = [observations.get(tag, {}).get('pool_stats', {}).get('swaps_performed')
                     for tag in ('before_cohort', 'round0', 'round1', 'final')]
            checks['resident_control_never_swapped'] = all(type(n) is int for n in swaps) and len(set(swaps)) == 1
    else:
        checks['shutdown_requested'] = report.get('shutdown_ack') is True
    completed = sum(all(correct[(c['id'], v)] for v in range(2)) for c in fx['rows'])
    return {'schema': 'r9r-pilot-reduction/1', 'checks': checks, 'valid_capture': all(checks.values()),
            'reference_schema': reference.get('schema'),
            'offered_sessions': fx['n'], 'complete_correct_sessions': completed,
            'incorrect_or_unfinished_sessions': fx['n'] - completed, 'errors': errors,
            'all_outputs_correct': completed == fx['n'], 'service_objective': None,
            'lifecycle_failures': [{'id': r.get('id'), 'visit': r.get('visit'), 'errors': r['lifecycle_errors']}
                                   for r in rows if r.get('lifecycle_errors')],
            'cohort_s_with_declared_barrier_observations': report.get('cohort_s'),
            'scope': 'constructed finite cohort; no SLO, task quality, steady-state goodput or novel density claim'}


def capture(out, extra=()):
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.md'))
    paths += list((REPO / 'djinn').rglob('*.py'))
    paths += [p for p in MODEL_PATH.iterdir() if p.is_file() and p.suffix in ('.json', '.txt')]
    return snapshot(out, extra=paths + list(extra))


def append_event(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def reduce_run(report, reference, observations):
    """Recompute qualification; producer flags cannot grant correctness."""
    from r9s_reference import reference_ready
    fx = reference['fixture']
    expected = [(r['id'], visit) for visit in range(2) for r in fx['rows']]
    rows = report.get('rows', [])
    keys = [(r.get('id'), r.get('visit')) for r in rows]
    checks = {'complete_unique_visits': sorted(keys) == sorted(expected) and len(keys) == len(set(keys)),
              'fixture_identity': report.get('fixture_sha256') == identity(fx),
              'client_gpu_free': report.get('client_visible_gpus') == 0 and report.get('client_cuda_initialized') is False}
    refs = {(r['id'], r['visit']): r for r in reference['rows']}
    checks['reference_complete'] = (reference_ready(reference) and
                                    sorted(refs) == sorted(expected) and len(refs) == len(reference['rows']))
    checks['native_tokens'] = bool(rows) and all(
        (r.get('id'), r.get('visit')) in refs and not r.get('error') and
        r.get('generated_ids') == refs[(r['id'], r['visit'])]['generated_ids'] and
        len(r.get('generated_ids', [])) == G for r in rows)
    checks['input_identity'] = bool(rows) and all(
        r.get('full_prompt_ids') == refs.get((r.get('id'), r.get('visit')), {}).get('prompt_ids') for r in rows)
    checks['no_kv_in_decoded_response'] = bool(rows) and all(r.get('kv_scan_complete') is True and r.get('kv_hits') == [] for r in rows)
    closed = report.get('close', {})
    ids = [r['id'] for r in fx['rows']]
    checks['all_close_success'] = set(closed) == set(ids) and all(v.get('status') == 'success' for v in closed.values())
    if 'lifetime_policy' in report:
        checks['final_response_cleanup_observed'] = report['lifetime_policy'] == 'close_after_final_response' and all(
            isinstance(observations.get(sid + ':closed', {}).get('sessions'), dict) and
            isinstance(observations.get(sid + ':closed', {}).get('host_mappings'), dict) and
            sid not in observations[sid + ':closed']['sessions'] and
            sid not in observations[sid + ':closed']['host_mappings'] for sid in ids)
    final = observations.get('final', {})
    checks['final_absence'] = ('sessions' in final and 'host_mappings' in final and
                              not any(i in final['sessions'] or i in final['host_mappings'] for i in ids))
    checks['worker_cache_coverage'] = all(
        observations.get(f"{r['id']}:v{v}:resident", {}).get('sessions', {}).get(r['id'], {}).get('cache_len')
        == len(refs.get((r['id'], v), {}).get('prompt_ids', [])) + G - 1
        for v in range(2) for r in fx['rows'])
    if report.get('arm') == 'djinn_park':
        checks['parking_backing'] = all(
            observations.get(f"{r['id']}:park", {}).get('host_mappings', {}).get(r['id'])
            == (len(r['prompt_ids']) + G - 1) * KV_BYTES_PER_TOKEN and
            observations.get(f"{r['id']}:park", {}).get('sessions', {}).get(r['id'], {}).get('kv_resident') is False
            for r in fx['rows'])
        # Isolated bracketing only; do not apply this attribution to concurrent sampling.
        checks['isolated_live_reclamation'] = all(
            observations.get(f"{r['id']}:v0:resident", {}).get('cuda_allocated', -1)
            > observations.get(f"{r['id']}:park", {}).get('cuda_allocated', float('inf'))
            for r in fx['rows'])
        checks['phase_acks'] = all(r.get('phase_ack') is True for r in rows)
    return {'schema': 'r9r-reduction/1', 'checks': checks, 'qualified': all(checks.values()),
            'reference_schema': reference.get('schema'),
            'lifecycle_qualified': False, 'remaining_gates': ['wire negative controls', 'cached-native full-logit comparison'],
            'complete_correct_sessions': sum(all(
                keys.count((sid, v)) == 1 and any(
                    r.get('id') == sid and r.get('visit') == v and not r.get('error') and
                    len(r.get('generated_ids', [])) == G and
                    r.get('generated_ids') == refs.get((sid, v), {}).get('generated_ids') and
                    r.get('full_prompt_ids') == refs.get((sid, v), {}).get('prompt_ids')
                    for r in rows) for v in range(2)) for sid in ids), 'performance_comparison': False}


def reduce_qualification(report, reference, observations, comparisons):
    """Add independently acquired tensor comparisons and wire-negative controls."""
    result = reduce_run(report, reference, observations)
    checks = result['checks']
    expected = [(r['id'], v) for r in reference['fixture']['rows'] for v in range(2)]
    keys = [(r.get('id'), r.get('visit')) for r in comparisons]
    result['full_logits'] = comparisons
    checks['cached_native_full_logits_equal'] = (sorted(keys) == sorted(expected) and
        len(keys) == len(set(keys)) and all(r.get('exact') is True for r in comparisons))
    if report.get('arm') == 'djinn_park':
        raw = report.get('controls', [])
        controls = {c.get('kind'): c for c in raw}
        checks['controls_complete'] = (len(raw) == 3 and
            set(controls) == {'omit', 'duplicate', 'missing_backing'})
        for kind, delta in [('omit', -1), ('duplicate', G - 1)]:
            c = controls.get(kind, {})
            checks['boundary_' + kind] = (not c.get('resumed', {}).get('error') and
                len(c.get('resumed', {}).get('generated_ids', [])) == G and
                type(c.get('correct_cache_len')) is int and
                type(c.get('observed_cache_len')) is int and
                c['observed_cache_len'] == c['correct_cache_len'] + delta and
                c.get('close', {}).get('status') == 'success')
        c = controls.get('missing_backing', {})
        error = c.get('resumed', {}).get('error', '')
        checks['missing_backing_refused'] = (
            c.get('removed', {}).get('released_bytes', 0) > 0 and bool(error) and
            any(s in error for s in ('KV_RESTORE_FAILED', 'no authoritative KV cache', 'has no host mapping')) and
            not c.get('resumed', {}).get('generated_ids') and
            type(c.get('execution_count_before')) is int and
            type(c.get('execution_count_after')) is int and
            c['execution_count_after'] == c['execution_count_before'] and
            c.get('close', {}).get('status') == 'success')
        final = observations.get('final', {})
        checks['control_cleanup'] = ('sessions' in final and 'host_mappings' in final and not any(
            sid.startswith('r9r-control-') for sid in list(final['sessions']) + list(final['host_mappings'])))
    result['qualified'] = all(checks.values())
    result['lifecycle_qualified'] = result['qualified'] and report.get('arm') == 'djinn_park'
    result['remaining_gates'] = [] if result['lifecycle_qualified'] else ['see failed/unexecuted checks']
    return result
