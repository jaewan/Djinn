"""Read-only saved-capture mutations of the R9-AB independent reducer.

JSON records are deep-copied in memory; tensor files and sealed captures are
never edited. A wrong numeric artifact is an existing other-model tensor path,
not a newly written tensor. The unmodified, sealed capture must qualify first.
This shows discrimination for enumerated cases, not completeness of the audit.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def capture_paths(root=None):
    root = Path(root or os.environ.get('R9AB_CAPTURE_ROOT', REPO / 'artifacts/resubmission'))
    # Main's current immutable captures; an isolated directory containing the
    # same three names can be selected without changing a test or original data.
    return tuple(root / f'20260909_r9ab_{arm}_v1' for arm in ('native', 'baseline', 'public'))


def load_records(paths):
    native, baseline, public = paths
    return (json.loads((native / 'reference.json').read_text()),
            json.loads((baseline / 'result.json').read_text()),
            json.loads((public / 'result.json').read_text()))


def _set(mapping, key, value):
    if key not in mapping or mapping[key] == value:
        raise AssertionError('mutation is missing its target or is a no-op: ' + key)
    mapping[key] = value


def _row(records, arm):
    return records[1 if arm == 'baseline' else 2]['requests'][0]


def _change_ids(records, arm, empty=False):
    row = _row(records, arm)
    ids = [] if empty else [row['generated_ids'][0] + 1] + row['generated_ids'][1:]
    _set(row, 'generated_ids', ids)


def _remove_request(records, arm):
    rows = records[1 if arm == 'baseline' else 2]['requests']
    if len(rows) != 12:
        raise AssertionError('mutation fixture is not the declared 12-request history')
    rows.pop(5)


def _duplicate_request(records, arm):
    rows = records[1 if arm == 'baseline' else 2]['requests']
    rows.insert(3, copy.deepcopy(rows[2]))


def _wrong_victim(records, arm):
    row = next(r for r in records[1 if arm == 'baseline' else 2]['requests'] if r['evicted'])
    original = row['evicted'][0]
    alternate = next(k for k in ('A', 'B', 'C') if k != original)
    _set(row, 'evicted', [alternate] + row['evicted'][1:])


def _public_empty_buffers(records):
    row = _row(records, 'public')
    _set(row['after']['models'][row['fingerprint']], 'buffers', [])


def _public_outside_own_allocation(records):
    row = _row(records, 'public')
    after, fp = row['after'], row['fingerprint']
    parameter = after['models'][fp]['parameters'][0]
    if parameter['ring_bound'] is not True:
        raise AssertionError('mutation requires a claimed live ring binding')
    pointer = after['ring_base_pointer'] + after['registrations'][fp]['allocation_end'] + 16
    if pointer >= after['ring_base_pointer'] + after['ring_capacity_bytes']:
        raise AssertionError('control must remain inside the shared ring, outside this registration')
    _set(parameter, 'pointer', pointer)


def _public_unrelated_parameter_alias(records):
    row = _row(records, 'public')
    parameters = row['after']['models'][row['fingerprint']]['parameters']
    weight = next(value for value in parameters if value['name'] == 'transformer.h.0.ln_1.weight')
    bias = next(value for value in parameters if value['name'] == 'transformer.h.0.ln_1.bias')
    if weight['bytes'] != bias['bytes'] or weight['shape'] != bias['shape']:
        raise AssertionError('same-size unrelated alias control no longer applies')
    _set(bias, 'pointer', weight['pointer'])


def _public_registration_shift_contradicts_policy(records):
    row = _row(records, 'public')
    after, fp = row['after'], row['fingerprint']
    registration = after['registrations'][fp]
    if row['offset'] != 0 or registration['allocation_start'] != 0:
        raise AssertionError('control requires the first zero-offset registration')
    # Preserve all relative parameter bounds, allocation sizes, 16-byte
    # alignment and internal interval geometry. Only the observed placement's
    # disagreement with the policy's claimed offset distinguishes this mutant.
    _set(registration, 'allocation_start', registration['allocation_start'] + 16)
    _set(registration, 'allocation_end', registration['allocation_end'] + 16)
    _set(registration, 'allocation_intervals', [[a + 16, b + 16]
         for a, b in registration['allocation_intervals']])
    for parameter in after['models'][fp]['parameters']:
        _set(parameter, 'pointer', parameter['pointer'] + 16)


def _public_close_owner(records):
    _set(_row(records, 'public')['close'], 'session_id', 'wrong-session-owner')


def _public_close_error(records):
    _set(_row(records, 'public')['close'], 'status', 'error')


def _public_decoded_error(records):
    _set(_row(records, 'public')['complete_decoded_response'], 'status', 'error')


def _public_decoded_ids(records):
    generation = _row(records, 'public')['complete_decoded_response']['metrics']['generation']
    _set(generation, 'generated_ids', [12345] * 50)


def _public_decoded_kv(records):
    response = _row(records, 'public')['complete_decoded_response']
    if 'past_key_values' in response:
        raise AssertionError('positive fixture already contains KV in decoded response')
    response['past_key_values'] = {'unexpected': True}


def _public_missing_resource(records):
    _set(_row(records, 'public')['after']['memory'], 'peak_rss_bytes', None)


def _baseline_missing_resource(records):
    _set(_row(records, 'baseline')['resources'], 'cuda_allocated_bytes', None)


def _zero_h2d(records, arm):
    _set(_row(records, arm), 'weight_h2d_bytes', 0)


def _public_final_active_registration(records):
    public = records[2]
    first = public['requests'][0]
    fp = first['fingerprint']
    _set(public['final'], 'registrations', {fp: copy.deepcopy(first['after']['registrations'][fp])})


def _public_final_live_session(records):
    final = records[2]['final']
    session = final['sessions'][next(iter(final['sessions']))]
    _set(session, 'state', 'active')


def _public_final_cuda_parameter(records):
    first = records[2]['requests'][0]
    parameter = records[2]['final']['models'][first['fingerprint']]['parameters'][0]
    _set(parameter, 'device', 'cuda:0')


def _baseline_weakref_leak(records):
    _set(_row(records, 'baseline')['session_cleanup'], 'tensor_objects_still_alive_after_close', 1)


def _baseline_cuda_aliases_host(records):
    inventory = _row(records, 'baseline')['inventories']['A']
    binding = inventory['bindings'][0]
    group = binding['storage_group']
    host = next(row for row in inventory['authoritative_host'] if row['storage_group'] == group)
    if binding['device'] != 'cuda:0':
        raise AssertionError('positive baseline binding is not actually CUDA')
    _set(binding, 'storage_id', host['storage_id'])


def _baseline_lost_tied_storage(records):
    inventory = _row(records, 'baseline')['inventories']['A']
    embedding = next(row for row in inventory['bindings'] if row['name'] == 'transformer.wte.weight')
    head = next(row for row in inventory['bindings'] if row['name'] == 'lm_head.weight')
    if head['storage_id'] != embedding['storage_id']:
        raise AssertionError('positive fixture does not retain its tied storage')
    _set(head, 'storage_id', embedding['storage_id'] + 1)


def _baseline_coherent_unrelated_storage_alias(records):
    inventory = _row(records, 'baseline')['inventories']['A']
    weight = next(row for row in inventory['bindings']
                  if row['name'] == 'transformer.h.0.ln_1.weight')
    bias = next(row for row in inventory['bindings']
                if row['name'] == 'transformer.h.0.ln_1.bias')
    if weight['storage_group'] == bias['storage_group'] or weight['logical_bytes'] != bias['logical_bytes']:
        raise AssertionError('coherent storage alias control requires distinct equal-size groups')
    for field in ('authoritative_host', 'device_copy_storage'):
        weight_storage = next(row for row in inventory[field]
                              if row['storage_group'] == weight['storage_group'])
        bias_storage = next(row for row in inventory[field]
                            if row['storage_group'] == bias['storage_group'])
        _set(bias_storage, 'storage_id', weight_storage['storage_id'])
    # Keep the target group and its binding mutually consistent, so checking
    # only per-group membership cannot detect duplicated physical storage.
    _set(bias, 'storage_id', weight['storage_id'])


def _baseline_final_active_storage(records):
    source = _row(records, 'baseline')['inventories']['A']['device_copy_storage']
    _set(records[1]['final']['inventories']['A'], 'device_copy_storage', copy.deepcopy(source))


def _baseline_physical_host_bytes(records):
    # Increase, rather than truncate, so all view bounds still fit. Only a
    # derived physical-storage sum/geometry check detects the over-accounting.
    storage = _row(records, 'baseline')['inventories']['A']['authoritative_host'][0]
    _set(storage, 'bytes', storage['bytes'] + 16)


def _baseline_physical_device_bytes(records):
    storage = _row(records, 'baseline')['inventories']['A']['device_copy_storage'][0]
    _set(storage, 'bytes', storage['bytes'] + 16)


def _untied_baseline_binding(records):
    inventory = _row(records, 'baseline')['inventories']['A']
    # Do not use wte/head: their repeated aliases would detect shape/stride
    # changes even if physical view bounds were unchecked.
    binding = next(row for row in inventory['bindings']
                   if row['name'] == 'transformer.h.0.ln_1.weight')
    if sum(row['storage_group'] == binding['storage_group'] for row in inventory['bindings']) != 1:
        raise AssertionError('view mutant unexpectedly shares a redundant alias')
    storage = next(row for row in inventory['device_copy_storage']
                   if row['storage_group'] == binding['storage_group'])
    return binding, storage


def _baseline_view_offset_escape(records):
    binding, storage = _untied_baseline_binding(records)
    if binding['dtype'] != 'torch.float16':
        raise AssertionError('byte-offset mutant requires the fixed FP16 view')
    _set(binding, 'storage_offset', storage['bytes'] // 2 + 1)


def _baseline_shape_escape(records):
    binding, _ = _untied_baseline_binding(records)
    _set(binding, 'shape', [binding['shape'][0] + 1])


def _baseline_stride_escape(records):
    binding, storage = _untied_baseline_binding(records)
    _set(binding, 'stride', [storage['bytes'] // 2 + 1])


def _native_repeat_ids(records):
    _set(records[0]['models']['A'], 'repeat_ids', [12345] * 50)


def _native_repeat_logits(records):
    models = records[0]['models']
    _set(models['A'], 'repeat_logits_file', models['B']['repeat_logits_file'])


def _wrong_numeric_file(records, arm):
    rows = records[1 if arm == 'baseline' else 2]['requests']
    alternate = next(row['logits_file'] for row in rows if row['model'] != rows[0]['model'])
    _set(rows[0], 'logits_file', alternate)


def _broken_timing(records, arm):
    row = _row(records, arm)
    _set(row, 'request_start_ns', row['output_received_ns'] + 1)


def mutation_cases():
    cases = []
    for arm in ('baseline', 'public'):
        cases += [
            (arm + '_changed_ids', lambda r, arm=arm: _change_ids(r, arm)),
            (arm + '_empty_ids', lambda r, arm=arm: _change_ids(r, arm, empty=True)),
            (arm + '_missing_request', lambda r, arm=arm: _remove_request(r, arm)),
            (arm + '_duplicate_request', lambda r, arm=arm: _duplicate_request(r, arm)),
            (arm + '_wrong_lru_victim', lambda r, arm=arm: _wrong_victim(r, arm)),
            (arm + '_zero_h2d', lambda r, arm=arm: _zero_h2d(r, arm)),
            (arm + '_wrong_numeric_file', lambda r, arm=arm: _wrong_numeric_file(r, arm)),
            (arm + '_broken_timing', lambda r, arm=arm: _broken_timing(r, arm)),
        ]
    cases += [(function.__name__.lstrip('_'), function) for function in (
        _public_empty_buffers, _public_outside_own_allocation,
        _public_unrelated_parameter_alias, _public_registration_shift_contradicts_policy,
        _public_close_owner, _public_close_error, _public_decoded_error,
        _public_decoded_ids, _public_decoded_kv, _public_missing_resource,
        _public_final_active_registration, _public_final_live_session,
        _public_final_cuda_parameter, _baseline_missing_resource,
        _baseline_weakref_leak, _baseline_cuda_aliases_host, _baseline_lost_tied_storage,
        _baseline_coherent_unrelated_storage_alias,
        _baseline_final_active_storage, _baseline_physical_host_bytes,
        _baseline_physical_device_bytes, _baseline_view_offset_escape,
        _baseline_shape_escape, _baseline_stride_escape,
        _native_repeat_ids, _native_repeat_logits)]
    return cases


def run_mutations(paths, records=None):
    from OSDI_Evaluation.resubmission_replay.switching_compare.reduce import audit_records, evaluate
    positive = evaluate(*paths, check_seals=True)
    if positive.get('qualified') is not True:
        raise AssertionError('unmodified sealed capture does not qualify; mutations would be vacuous')
    originals = load_records(paths) if records is None else records
    outcomes = []
    for name, mutate in mutation_cases():
        candidate = copy.deepcopy(originals)
        mutate(candidate)
        result = audit_records(*candidate, *paths)
        failed = [row for row in result['checks'] if row['passed'] is False]
        outcomes.append({'name': name, 'detected': result['qualified'] is False and bool(failed),
            'failed_checks': failed})
    return {'positive_qualified': True, 'mutation_count': len(outcomes),
        'detected': sum(row['detected'] for row in outcomes), 'outcomes': outcomes,
        'scope': 'enumerated in-memory JSON mutations against fixed read-only tensor artifacts; not completeness'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture-root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
    paths = capture_paths(args.capture_root)
    original_manifests = {str(path): digest(path / 'manifest.json') for path in paths}
    args.out = snapshot(args.out, extra=[Path(__file__), HERE / 'test_reduce.py', HERE / 'reduce.py',
                                        HERE / 'contract.py'])
    result = None
    try:
        result = run_mutations(paths)
        for path in paths:
            verify(path)
            if digest(path / 'manifest.json') != original_manifests[str(path)]:
                raise AssertionError('mutation audit changed an input manifest')
        result['input_manifests_sha256'] = original_manifests
        result['input_captures_verified_unchanged_after_audit'] = True
        source = json.loads((args.out / 'source_manifest.json').read_text())['files']
        boundary = [{'file': row['file'], 'original': row['original'],
            'live_sha256': digest(row['original']) if Path(row['original']).is_file() else None}
            for row in source]
        source_unchanged = all(a['sha256'] == z['live_sha256'] for a, z in zip(source, boundary))
        write_json(args.out / 'source_boundary.json', {'files': boundary, 'unchanged': source_unchanged})
        if not source_unchanged:
            raise AssertionError('reducer/audit source changed during mutation acquisition')
        write_json(args.out / 'mutations.json', result)
    except BaseException as exc:
        write_json(args.out / 'failed_audit.json', {'error': repr(exc),
            'input_manifests_sha256': original_manifests,
            'partial_mutation_report': result})
        raise
    finally:
        seal(args.out)
    print(json.dumps({'detected': result['detected'], 'total': result['mutation_count']}))
    return 0 if result['detected'] == result['mutation_count'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
