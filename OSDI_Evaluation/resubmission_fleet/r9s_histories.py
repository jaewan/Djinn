"""Bind R9-S oracle inputs to fixture and acquisition lineage, without model imports.

The pure extractors validate supplied objects; callers must verify their sealed
sources. The CLI verifies both source manifests before and after reading, then
captures provenance. This is request/output lineage, not independent KV integrity
or proof that client-recorded input IDs were interpreted correctly by a worker.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from fleet_common import G, capture, digest, identity, seal, verify, write_json
from r9s_oracle import VOCAB_SIZE, canonical_histories


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tokens(value, label, length=None):
    _require(type(value) is list and bool(value), label + ': missing token list')
    _require(length is None or len(value) == length, label + ': wrong token count')
    _require(all(type(token) is int and 0 <= token < VOCAB_SIZE for token in value),
             label + ': invalid token ID')
    return list(value)


def _no_failure(value, label):
    _require(type(value) is dict, label + ': expected object')
    for key in ('error', 'failure', 'traceback', 'shutdown_error'):
        _require(key not in value or value[key] is None, label + ': recorded ' + key)
    for key in ('generation_error', 'lifecycle_errors', 'evidence_error', 'journal_errors'):
        _require(not value.get(key), label + ': recorded ' + key)
    for key in ('completed', 'acquisition_valid', 'phase_ack'):
        _require(key not in value or value[key] is True, label + ': unsuccessful ' + key)


def _fixture(fixture):
    _require(type(fixture) is dict and type(fixture.get('rows')) is list and 1 <= len(fixture['rows']) <= 80,
             'fixture: expected 1..80 cases')
    _require('n' not in fixture or type(fixture['n']) is int and fixture['n'] == len(fixture['rows']),
             'fixture: wrong declared population')
    for key, expected in (('generated_tokens', G), ('visits', 2)):
        _require(key not in fixture or type(fixture[key]) is int and fixture[key] == expected,
                 'fixture: wrong ' + key)
    ids = set()
    for case in fixture['rows']:
        _require(type(case) is dict and type(case.get('id')) is str and bool(case['id']), 'fixture: missing case ID')
        _require(case['id'] not in ids, 'fixture: duplicate case ID')
        ids.add(case['id'])
        _tokens(case.get('prompt_ids'), 'fixture prompt')
        _tokens(case.get('tool_ids'), 'fixture tool', 8)
        if 'context' in fixture:
            _require(type(fixture['context']) is int and len(case['prompt_ids']) == fixture['context'],
                     'fixture: context length mismatch')
    return fixture['rows']


def _bind_fixture(fixture, acquisition):
    _no_failure(acquisition, 'acquisition')
    expected = identity(fixture)
    _require(acquisition.get('fixture_sha256') == expected, 'acquisition: wrong fixture identity')
    if 'fixture' in acquisition:
        _require(identity(acquisition['fixture']) == expected, 'acquisition: embedded fixture differs')


def _index(rows, expected, phase=False):
    _require(type(rows) is list and len(rows) == len(expected), 'acquisition: missing/extra rows')
    indexed = {}
    for index, row in enumerate(rows):
        _no_failure(row, 'acquisition row')
        _require(type(row.get('id')) is str and type(row.get('visit')) is int, 'acquisition row: invalid ID/visit')
        _require(not phase or type(row.get('phase')) is str, 'acquisition row: invalid phase')
        key = (row.get('phase'), row['id'], row['visit']) if phase else (row['id'], row['visit'])
        _require(key in expected and key not in indexed, 'acquisition: unexpected/duplicate row ' + repr(key))
        _tokens(row.get('generated_ids'), 'generated output', G)
        indexed[key] = (index, row)
    _require(set(indexed) == set(expected), 'acquisition: incomplete offered cases')
    return indexed


def _origin(item):
    index, row = item
    return {'row_index': index, 'id': row['id'], 'visit': row['visit'], 'phase': row.get('phase'),
            'row_sha256': identity(row)}


def _history(case, first, second, history_id):
    return {'id': history_id, 'prompt_ids': list(case['prompt_ids']), 'tool_ids': list(case['tool_ids']),
            'first_ids': list(first['generated_ids']), 'second_ids': list(second['generated_ids'])}


def _lineage(case, case_index, history_id, first_item, second_item, evidence):
    first, second = first_item[1], second_item[1]
    return {'id': history_id, 'case_id': case['id'], 'fixture_row_index': case_index,
            'fixture_case_sha256': identity(case), 'first_source': _origin(first_item),
            'second_source': _origin(second_item),
            'initial_prompt_sha256': identity(case['prompt_ids']),
            'resumed_prompt_sha256': identity(case['prompt_ids'] + first['generated_ids'] + case['tool_ids']),
            'first_output_sha256': identity(first['generated_ids']), 'second_output_sha256': identity(second['generated_ids']),
            'evidence': evidence}


def _result(fixture, acquisition, kind, rows, lineage):
    canonical = canonical_histories(rows)
    _require([r['id'] for r in canonical] == [r['id'] for r in lineage], 'internal lineage ordering mismatch')
    return {'schema': 'r9s-bound-histories/1', 'source_kind': kind, 'fixture_sha256': identity(fixture),
            'acquisition_sha256': identity(acquisition), 'rows': canonical, 'lineage': lineage,
            'histories_sha256': identity(canonical), 'lineage_validated': True,
            'source_manifests_verified': False, 'offered_cases': len(fixture['rows']),
            'scope': 'fixture/request/output lineage; numerical and KV/lifecycle qualification remain separate'}


def extract_public(fixture, client_report):
    cases = _fixture(fixture)
    _bind_fixture(fixture, client_report)
    arm = client_report.get('arm')
    _require(arm in ('djinn_park', 'djinn_resident'), 'public: unknown arm')
    _require(client_report.get('client_visible_gpus') == 0 and client_report.get('client_cuda_initialized') is False,
             'public: missing GPU-free client observation')
    indexed = _index(client_report.get('rows'), {(case['id'], visit) for case in cases for visit in (0, 1)})
    closed = client_report.get('close')
    _require(type(closed) is dict and set(closed) == {case['id'] for case in cases}, 'public: incomplete session close records')
    rows, lineage = [], []
    for case_index, case in enumerate(cases):
        sid = case['id']
        _no_failure(closed[sid], 'public close')
        _require(closed[sid].get('status') == 'success' and closed[sid].get('session_id') == sid,
                 'public: failed/wrong-session close')
        first_item, second_item = indexed[(sid, 0)], indexed[(sid, 1)]
        first, second = first_item[1], second_item[1]
        resumed = case['prompt_ids'] + first['generated_ids'] + case['tool_ids']
        expected_sent = (case['prompt_ids'], first['generated_ids'][-1:] + case['tool_ids'])
        for visit, row in enumerate((first, second)):
            generation = row.get('generation')
            _no_failure(generation, 'public generation')
            _require(generation.get('contract') == 'generation/1' and
                     _tokens(generation.get('generated_ids'), 'public decoded output', G) == row['generated_ids'],
                     'public: decoded generation/output mismatch')
            for field, expected in (('requested_new_tokens', G), ('generated_token_count', G), ('cached_generated_tokens', G - 1)):
                _require(type(generation.get(field)) is int and generation[field] == expected, 'public: wrong generation ' + field)
            _require(_tokens(generation.get('pending_suffix'), 'public pending output', 1) == row['generated_ids'][-1:] and
                     generation.get('stop_reason') == 'max_new_tokens' and generation.get('stop_on_eos') is False,
                     'public: wrong pending boundary/finish condition')
            _require(_tokens(row.get('sent_ids'), 'public sent IDs') == expected_sent[visit],
                     'public: sent prefill/suffix violates actual first-output lineage')
            _require(_tokens(row.get('full_prompt_ids'), 'public declared full prompt') == (case['prompt_ids'] if visit == 0 else resumed),
                     'public: declared full prompt contradicts reconstructed history')
        hid = f'public.{arm}:{sid}'
        rows.append(_history(case, first, second, hid))
        lineage.append(_lineage(case, case_index, hid, first_item, second_item, {
            'kind': 'client_sent_ids_and_decoded_generation',
            'first_sent_sha256': identity(first['sent_ids']), 'second_sent_sha256': identity(second['sent_ids']),
            'first_generation_sha256': identity(first['generation']), 'second_generation_sha256': identity(second['generation']),
            'full_prompt_field_is_only_a_consistency_check': True}))
    return _result(fixture, client_report, 'public', rows, lineage)


def extract_incumbent(fixture, client_report):
    cases = _fixture(fixture)
    _bind_fixture(fixture, client_report)
    _require(client_report.get('schema') == 'r9s-incumbent/1', 'incumbent: unsupported schema')
    connector, mode = client_report.get('connector'), client_report.get('mode')
    _require(connector in ('lmcache', 'none') and mode in ('qualification', 'timed'), 'incumbent: unknown policy')
    _require(client_report.get('acquisition_valid') is True and client_report.get('shutdown_ack') is True,
             'incumbent: failed acquisition/shutdown')
    server = client_report.get('server_info')
    _require(type(server) is dict and server.get('fixture_sha256') == identity(fixture) and
             (server.get('connector'), server.get('mode')) == (connector, mode), 'incumbent: server binding differs')
    _require(client_report.get('client_visible_gpus') == 0 and client_report.get('client_cuda_initialized') is False,
             'incumbent: missing GPU-free client observation')
    first_phase = 'visit0' if mode == 'timed' else 'cold'
    later = ['visit1'] if mode == 'timed' else ['retained'] + (['external_restore'] if connector == 'lmcache' else [])
    schedule = [(first_phase, 0)] + [(phase, 1) for phase in later]
    indexed = _index(client_report.get('rows'), {(phase, case['id'], visit) for phase, visit in schedule for case in cases}, phase=True)
    engine_ids = set()
    for _, row in indexed.values():
        engine_id = row.get('engine_request_id')
        _require(type(engine_id) is str and bool(engine_id) and engine_id not in engine_ids,
                 'incumbent: missing/duplicate engine request ID')
        engine_ids.add(engine_id)
        _require(row.get('submitted') is True and row.get('finished') is True and
                 type(row.get('completion_index')) is int and row['completion_index'] == 0 and row.get('finish_reason') == 'length',
                 'incumbent: unfinished/unsubmitted completion')
        if mode == 'qualification':
            selected = row.get('selected_token_logprobs')
            _require(type(selected) is list and len(selected) == G, 'incumbent: missing selected-token diagnostics')
            for token, entry in zip(row['generated_ids'], selected, strict=True):
                _require(type(entry) is dict and type(entry.get('token_id')) is int and entry['token_id'] == token and
                         type(entry.get('logprob')) in (int, float) and math.isfinite(entry['logprob']) and entry['logprob'] <= 0,
                         'incumbent: selected-token diagnostic mismatch/nonfinite')
    rows, lineage = [], []
    for case_index, case in enumerate(cases):
        sid = case['id']
        first_item = indexed[(first_phase, sid, 0)]
        first = first_item[1]
        resumed = case['prompt_ids'] + first['generated_ids'] + case['tool_ids']
        for phase, visit in schedule:
            row = indexed[(phase, sid, visit)][1]
            expected = case['prompt_ids'] if visit == 0 else resumed
            for field in ('submitted_prompt_ids', 'prompt_ids', 'full_prompt_ids'):
                _require(_tokens(row.get(field), 'incumbent ' + field) == expected,
                         'incumbent: engine/submitted prompt violates cold-output lineage: ' + phase)
        for phase in later:
            second_item = indexed[(phase, sid, 1)]
            hid = f'incumbent.{connector}.{phase}:{sid}'
            rows.append(_history(case, first, second_item[1], hid))
            lineage.append(_lineage(case, case_index, hid, first_item, second_item, {
                'kind': 'submitted_and_engine_returned_prompt_ids', 'first_engine_request_id': first['engine_request_id'],
                'second_engine_request_id': second_item[1]['engine_request_id'],
                'first_engine_prompt_sha256': identity(first['prompt_ids']),
                'second_engine_prompt_sha256': identity(second_item[1]['prompt_ids']),
                'cold_output_is_shared_across_retained_and_external_replay': True,
                'external_replay_output_need_not_equal_retained_output': True}))
    return _result(fixture, client_report, 'incumbent', rows, lineage)


def extract_reference(fixture, reference):
    cases = _fixture(fixture)
    _bind_fixture(fixture, reference)
    _require(reference.get('schema') == 'r9s-cached-reference/1', 'reference: expected R9-S cached schema')
    _require('qualified' not in reference or reference['qualified'] is True, 'reference: reported qualification failed')
    indexed = _index(reference.get('rows'), {(case['id'], visit) for case in cases for visit in (0, 1)})
    rows, lineage = [], []
    for case_index, case in enumerate(cases):
        first_item, second_item = indexed[(case['id'], 0)], indexed[(case['id'], 1)]
        first, second = first_item[1], second_item[1]
        resumed = case['prompt_ids'] + first['generated_ids'] + case['tool_ids']
        for visit, row in enumerate((first, second)):
            expected = case['prompt_ids'] if visit == 0 else resumed
            _require(_tokens(row.get('prompt_ids'), 'reference prompt') == expected, 'reference: wrong actual first-output lineage')
            _require(_tokens(row.get('repeat_generated_ids'), 'reference repeated output', G) == row['generated_ids'],
                     'reference: repeat output differs')
            for flag in ('repeat_full_logits_exact', 'finite', 'repeat_prompt_identity', 'repeat_cache_boundary_identity'):
                _require(row.get(flag) is True, 'reference: failed ' + flag)
            prefixes = [expected + row['generated_ids'][:step] for step in range(G)]
            steps = row.get('steps')
            _require(type(steps) is list and len(steps) == G, 'reference: missing cache/input steps')
            for index, (step, prefix) in enumerate(zip(steps, prefixes, strict=True)):
                _no_failure(step, 'reference step')
                _require(type(step.get('step')) is int and step['step'] == index and
                         type(step.get('chosen')) is int and step['chosen'] == row['generated_ids'][index] and
                         type(step.get('cache_length')) is int and step['cache_length'] == len(prefix) and
                         step.get('logical_prefix_sha256') == identity(prefix), 'reference: invalid recorded step lineage')
            _require(type(row.get('observed_cache_length')) is int and row['observed_cache_length'] == len(prefixes[-1]) and
                     row.get('logical_prefix_sha256') == identity(prefixes[-1]), 'reference: invalid final cache/input boundary')
        hid = 'reference.cached:' + case['id']
        rows.append(_history(case, first, second, hid))
        lineage.append(_lineage(case, case_index, hid, first_item, second_item, {
            'kind': 'recorded_cached_forward_steps', 'first_steps_sha256': identity(first['steps']),
            'second_steps_sha256': identity(second['steps']), 'repeat_observations_present': True}))
    return _result(fixture, reference, 'reference', rows, lineage)


EXTRACTORS = {'public': extract_public, 'incumbent': extract_incumbent, 'reference': extract_reference}


def extract_sealed(kind, fixture_path, acquisition_dir):
    """Read exactly one sealed fixture/acquisition pair; no success filtering."""
    _require(kind in EXTRACTORS, 'unknown acquisition kind')
    fixture_path, acquisition_dir = Path(fixture_path).resolve(), Path(acquisition_dir).resolve()
    fixture_dir = fixture_path.parent
    verify(fixture_dir)
    verify(acquisition_dir)
    acquisition_path = acquisition_dir / ('reference.json' if kind == 'reference' else 'client_report.json')
    before = {str(path): digest(path) for path in (fixture_dir / 'manifest.json', acquisition_dir / 'manifest.json',
                                                  fixture_path, acquisition_path)}
    for root in {fixture_dir, acquisition_dir}:
        _require(not (root / 'failure.json').exists(), 'sealed acquisition/fixture records a failed run')
    exit_path = acquisition_dir / 'exit.json'
    if exit_path.exists():
        exits = json.loads(exit_path.read_text())
        _require(type(exits) is dict and exits and all(type(value) is int and value == 0 for value in exits.values()),
                 'sealed acquisition has nonzero/invalid process exit')
    fixture = json.loads(fixture_path.read_text())
    acquisition = json.loads(acquisition_path.read_text())
    result = EXTRACTORS[kind](fixture, acquisition)
    verify(fixture_dir)
    verify(acquisition_dir)
    _require(all(digest(Path(path)) == sha for path, sha in before.items()), 'source changed during extraction')
    result['source_manifests_verified'] = True
    result['provenance'] = {'fixture_file': str(fixture_path), 'acquisition_file': str(acquisition_path),
                            'sha256': before}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=tuple(EXTRACTORS), required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--acquisition', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = capture(args.out)
    try:
        result = extract_sealed(args.kind, args.fixture, args.acquisition)
        write_json(out / 'histories.json', result)
        return 0
    except Exception as exc:
        write_json(out / 'failure.json', {'error': repr(exc)})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
