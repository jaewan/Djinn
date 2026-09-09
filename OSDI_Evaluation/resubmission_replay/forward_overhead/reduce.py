"""Independent complete-output reduction; no acquisition/runtime imports."""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal, snapshot, verify, write_json
from OSDI_Evaluation.resubmission_replay.forward_overhead.protocol import protocol, phases, hints

HERE = Path(__file__).resolve().parent


def required_source_paths():
    """Frozen runtime roster, not a vacuous 'every listed file' condition."""
    inventory = read(HERE / 'source_inventory.json')
    names = inventory['runtime_sources']
    require(inventory['schema'] == 'r9ac-forward-required-runtime-sources/1'
            and len(names) == len(set(names)) == 287, 'invalid frozen runtime source inventory')
    own = [str((HERE/name).relative_to(REPO)) for name in
           ['acquire.py', 'protocol.py', 'reduce.py', 'test_r9ac_forward_overhead.py', 'source_inventory.json']]
    return sorted(names + own)


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def ordered(row, names):
    values = [row.get(name) for name in names]
    require(all(type(value) is int and value > 0 for value in values), 'missing/invalid clock')
    require(values == sorted(values), 'backward clock ordering')


def model_valid(row, frozen):
    require(row['model_id'] == frozen['model_id'] and row['revision'] == frozen['revision'], 'checkpoint identity')
    require(row['attention'] == frozen['attention'] and row['use_cache'] is True and row['training'] is False,
            'attention/cache/eval changed')
    require(row['parameter_dtypes'] == ['torch.float16'], 'parameter precision drift')
    require(row['parameter_devices'] == row['buffer_devices'] == ['cuda:0'], 'resident model not on device')
    require(row['requires_grad_values'] == [True], 'model grad flags differ from ordinary no_grad control')
    require(type(row['instance']) is int and row['instance'] > 0, 'unknown model instance')
    require(row['ring_attached'] is False, 'configured resident-forward profile unexpectedly streams')


def memory_valid(row, frozen, *, cuda):
    for key in ['rss_bytes', 'peak_rss_bytes', 'vm_lck_bytes']:
        require(type(row.get(key)) is int and row[key] >= 0, 'missing process memory')
    require(0 < row['rss_bytes'] <= row['peak_rss_bytes'] <= frozen['host_budget_bytes'], 'observed host cap/RSS')
    if cuda:
        for key in ['cuda_allocated_bytes', 'cuda_reserved_bytes', 'cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes']:
            require(type(row.get(key)) is int and row[key] > 0, 'missing CUDA memory')
        require(row['cuda_allocated_bytes'] <= row['cuda_reserved_bytes'] <= row['cuda_peak_reserved_bytes'], 'CUDA memory ordering')
        require(row['cuda_allocated_bytes'] <= row['cuda_peak_allocated_bytes'], 'CUDA allocated peak')


def materialization_valid(value, frozen):
    before, after = value['before'], value['after']
    expected_kv = {f'output.past_key_values.{layer}.{kind}' for layer in range(12) for kind in range(2)}
    require(set(before) == set(after) == expected_kv | {'output.logits'}, 'exact materialization inventory missing')
    totals = {'logits': 0, 'kv': 0, 'other': 0}
    kv = []
    for path, old in before.items():
        new = after[path]
        require(all(old[k] == new[k] for k in ('shape', 'dtype', 'bytes')), 'materialization shape/dtype changed')
        require(type(old['bytes']) is int and old['bytes'] > 0, 'unknown materialized bytes')
        role = 'kv' if any(k in path for k in ('past_key_values', 'past_key_value', '.pkv')) else 'logits' if path == 'output.logits' else 'other'
        if role == 'kv':
            kv.append(path)
            expected = {'shape': [1,12,128,64], 'dtype': 'torch.float16',
                        'device': 'cuda:0', 'bytes': 196608}
            require(old == new == expected, 'KV geometry/dtype/placement differs')
        if old['device'] == 'cuda:0' and new['device'] == 'cpu':
            totals[role] += old['bytes']
    require(len(kv) == 24, 'not all 12 layers of KV observed')
    require(before['output.logits'] == {'shape': frozen['logits_shape'], 'dtype': 'torch.float16',
            'device': 'cuda:0', 'bytes': frozen['logits_bytes']}, 'raw logits source geometry')
    require(after['output.logits'] == {**before['output.logits'], 'device': 'cpu'}, 'raw logits CPU endpoint')
    require(value['d2h_output_bytes'] == totals == {'logits': frozen['logits_bytes'], 'kv': 0, 'other': 0},
            'D2H materialization count mismatch')


def forbidden_keys(value):
    if isinstance(value, dict):
        return any(key in {'past_key_values', 'past_key_value', 'pkv', 'generation'}
                   or forbidden_keys(child) for key, child in value.items())
    if isinstance(value, list):
        return any(forbidden_keys(child) for child in value)
    return False


def audit_records(native, public, worker, native_dir, public_dir, *, tensor_loader=None):
    import torch
    frozen = protocol()
    checks, summaries = [], {}
    cache = {}

    def checked(name, action):
        try:
            action()
            checks.append({'name': name, 'passed': True, 'detail': 'qualified'})
        except (KeyError, TypeError, ValueError, IndexError, AssertionError, OSError, RuntimeError) as exc:
            checks.append({'name': name, 'passed': False, 'detail': str(exc)})

    def tensor(directory, name):
        require(isinstance(name, str) and bool(name), 'missing tensor filename')
        root = Path(directory).resolve()
        path = (root / name).resolve()
        require(path.is_relative_to(root), 'tensor path escapes capture')
        if path not in cache:
            value = tensor_loader(path) if tensor_loader else torch.load(path, map_location='cpu', weights_only=True)
            require(torch.is_tensor(value) and list(value.shape) == frozen['logits_shape'], 'full logits shape required')
            require(value.dtype == torch.float16 and value.device.type == 'cpu', 'raw FP16 CPU logits required')
            require(bool(torch.isfinite(value).all()), 'nonfinite raw logits')
            cache[path] = value
        return cache[path]

    def inventory():
        for arm, data in [('native', native), ('public', public)]:
            require(data['schema'] == frozen['schema'] and data['arm'] == arm and data['completed'] is True, 'arm incomplete/identity')
            rows = data['requests']
            require([r['ordinal'] for r in rows] == list(range(len(phases(arm)))), 'missing/duplicate/extra request')
            require([r['phase'] for r in rows] == phases(arm), 'warmup/observation/oracle role changed')
            ordered(data['setup'], ['start_ns', 'end_ns'])
            require(data['setup']['end_ns'] <= rows[0]['request_start_ns'], 'setup overlaps warm calls')
            memory_valid(data['setup']['memory'], frozen, cuda=arm == 'native')
        require(native['djinn_runtime_imported'] is False, 'native imported Djinn runtime')
        require(public['client_visible_gpus'] == 0 and public['client_cuda_initialized'] is False, 'GPU-bearing client')
        require(public['final']['client_visible_gpus'] == 0 and public['final']['client_cuda_initialized'] is False, 'client CUDA initialized')
        require(len(worker['loads']) == 1 and len(worker['forwards']) == 5, 'worker model load/forward count')
        require(all(lease['state'] == 'cleaned' and not lease['refs'] and not lease['reference_count']
                    and lease['cleanup_in_progress'] is False for lease in worker['final']['sessions'].values()),
                'worker live session ownership remains after close')
        require(not worker['final']['kv_sessions'] and not worker['final']['persistent_entries'], 'worker owned state remains after close')
        require(len(worker['final']['models']) == 1, 'retained worker model missing/duplicated')
        require(list(worker['final']['models']) == [public['setup']['fingerprint']],
                'public setup fingerprint differs from observed retained model')
        require(native['final']['request_output_absent'] is True and native['final']['request_input_absent'] is True,
                'native request resources remain')
        model_valid(native['setup']['model'], frozen)
        model_valid(native['final']['model'], frozen)
        model_valid(next(iter(worker['final']['models'].values())), frozen)
        memory_valid(native['final']['memory'], frozen, cuda=True)
        memory_valid(worker['final']['memory'], frozen, cuda=True)
        memory_valid(public['final']['client_memory'], frozen, cuda=False)

    checked('complete_arm_inventory_and_cleanup', inventory)
    reference = None

    def oracle():
        nonlocal reference
        rows = native['requests']
        require([r['phase'] for r in rows[-2:]] == ['oracle', 'oracle'], 'independent native repeats absent')
        reference = tensor(native_dir, rows[-2]['logits_file'])
        require(torch.equal(reference, tensor(native_dir, rows[-1]['logits_file'])), 'native repeated raw logits differ')

    checked('independent_native_repeats', oracle)

    for arm, data, directory in [('native', native, native_dir), ('public', public, public_dir)]:
        for index in range(len(phases(arm))):
            def request_check(arm=arm, data=data, directory=directory, index=index):
                row = data['requests'][index]
                require(row['input_ids'] == frozen['input_ids'] and row['generated_tokens'] == 0, 'input/generation mismatch')
                require(row['logits_shape'] == frozen['logits_shape'] and row['logits_dtype'] == 'torch.float16', 'reported logits shape/dtype')
                require(reference is not None, 'no qualified reference')
                value = tensor(directory, row['logits_file'])
                require(torch.equal(reference, value), 'full raw logits differ from native oracle')
                ordered(row, ['request_start_ns', 'output_received_ns', 'close_start_ns', 'close_end_ns'])
                require(row['close_success'] is True, 'close failed')
                if index:
                    require(data['requests'][index-1]['close_end_ns'] <= row['request_start_ns'], 'calls overlap')
                if arm == 'native':
                    observed = row
                    before, after = row['request_tensor_liveness_before_close'], row['request_tensor_liveness_after_close']
                    require(len(before) == 26 and set(before) == set(after) and all(before.values()) and not any(after.values()),
                            'native request tensor lifetime leak/incomplete observation')
                    ordered(row, ['request_start_ns', 'input_issued_ns', 'forward_start_ns', 'forward_end_ns',
                                  'materialize_start_ns', 'materialize_end_ns', 'output_received_ns'])
                    require(row['model']['instance'] == native['setup']['model']['instance'] == native['final']['model']['instance'], 'native model reload')
                else:
                    observed = worker['forwards'][index]
                    require(row['hints'] == hints(row['owner']) and row['returned_owner'] == row['owner'], 'forward/owner contract')
                    require(row['close']['status'] == 'success'
                            and row['close']['session_id'] == row['owner']
                            and observed['owner'] == row['owner'], 'close/worker owner differs')
                    require(observed['success'] is True and observed['generation_params_present'] is False, 'worker generated/failed')
                    ordered(observed, ['start_ns', 'forward_start_ns', 'forward_end_ns', 'materialize_start_ns', 'materialize_end_ns', 'end_ns'])
                    require(row['request_start_ns'] <= observed['start_ns'] <= observed['end_ns'] <= row['output_received_ns'], 'worker interval outside client call')
                    decoded = row['complete_decoded_response']
                    require(decoded['message_type'] == 6 and decoded['status'] == 'success'
                            and decoded['metrics'] == row['metrics'], 'decoded response contradiction')
                    require(not forbidden_keys(decoded), 'KV or generation escaped in response')
                    require(decoded['result']['shape'] == frozen['logits_shape'] and decoded['result']['dtype'] == 'torch.float16', 'wire tensor metadata')
                    require(torch.equal(value, tensor(public_dir, decoded['result']['tensor_file'])), 'complete wire output contradicts adapter')
                    require(row['metrics']['session_id'] == row['owner'], 'wire metrics owner differs')
                    timing = row['metrics']['timing_breakdown_ms']
                    require(all(finite_nonnegative(timing.get(k)) for k in ['planning', 'placement', 'execution', 'skeletonization', 'cleanup']), 'missing execution timing')
                    final_model = next(iter(worker['final']['models'].values()))
                    require(observed['model']['instance'] == worker['loads'][0]['model']['instance'] == final_model['instance'], 'worker model reload')
                require(observed['forward_count'] == 1 and observed['input_shape'] == [1,128] and observed['input_keys'] == ['input_ids'], 'not one independent 128-token forward')
                require(all(finite_nonnegative(observed.get(k)) for k in ['forward_event_ms', 'materialize_event_ms']), 'missing CUDA stream interval')
                model_valid(observed['model'], frozen)
                materialization_valid(observed['materialization'], frozen)
                memory_valid(observed['memory'], frozen, cuda=True)
            checked(f'{arm}_request_{index}', request_check)

    if all(c['passed'] for c in checks):
        for arm, data in [('native', native), ('public', public)]:
            selected = [r for r in data['requests'] if r['phase'] == 'observation']
            times = [(r['output_received_ns']-r['request_start_ns']) / 1e6 for r in selected]
            summaries[arm] = {'cpu_complete_response_ms': times, 'median_cpu_complete_response_ms': statistics.median(times),
                              'observations': 3, 'publication_statistics': False}
    return {'schema': 'r9ac-forward-reduction/1', 'qualified': all(c['passed'] for c in checks),
            'checks': checks, 'summaries': summaries,
            'scope': 'single configured GPT2/128 full-forward readiness, no causal G50 or publication performance claim'}


def provenance(directory):
    directory = Path(directory)
    verify(directory)
    require(read(directory / 'protocol.json') == protocol(), 'protocol drift')
    require(read(directory / 'exit.json')['code'] == 0, 'acquisition failed')
    sources = read(directory / 'source_manifest.json')['files']
    rows = read(directory / 'source_boundary.json')['rows']
    require(bool(sources) and len(sources) == len(rows)
            and len({r['file'] for r in sources}) == len(sources), 'source coverage')
    by_file = {r['file']: r for r in rows}
    require(set(by_file) == {r['file'] for r in sources}, 'source boundary coverage')
    expected_paths = {'executed_source/' + name for name in required_source_paths()}
    require(expected_paths <= set(by_file), 'required driver/protocol/runtime source missing')
    for row in sources:
        end = by_file[row['file']]
        path = (directory / row['file']).resolve()
        require(path.is_relative_to(directory.resolve()), 'source escapes capture')
        if row['file'] in expected_paths:
            relative = row['file'].removeprefix('executed_source/')
            require(Path(row['original']).resolve() == (REPO/relative).resolve()
                    and end['original'] == row['original'], 'required source original path differs')
        require(digest(path) == row['sha256'] == end['captured_sha256'] == end['end_sha256'], 'source identity drift')
    status = read(directory.parent / (directory.name + '.guard.status.json'))
    require(status['returncode'] == 0 and status['failure'] is None and status['final_gpu_census'] == [], 'GPU guard failed')
    invocation = read(directory / 'invocation.json')
    command = status['command']
    require(invocation['role'] in {'native', 'public'} and invocation['role'] in command,
            'guard arm differs from acquisition')
    driver_index = 2 if len(command) > 1 and command[1] == '-B' else 1
    require(len(command) > driver_index + 1 and Path(command[driver_index]).resolve() == HERE/'acquire.py'
            and command[driver_index+1] == invocation['role'], 'guard did not launch the actual acquisition driver')
    out_index = command.index('--out') if '--out' in command else -1
    require(out_index >= 0 and out_index + 1 < len(command)
            and Path(command[out_index+1]).resolve() == directory.resolve(), 'guard belongs to another output directory')
    if invocation['role'] == 'public':
        ready = read(directory / 'ready.json')
        require(ready['environment'] == protocol()['worker_environment']
                and ready['automatic_idle_detection'] is False, 'configured worker profile differs')
    census = [json.loads(line) for line in (directory.parent / (directory.name + '.guard.census.jsonl')).read_text().splitlines()]
    require(bool(census) and all(not row['foreign'] for row in census), 'missing/foreign GPU census')


def evaluate(native_dir, public_dir, *, check_provenance=True):
    result = audit_records(read(Path(native_dir)/'result.json'), read(Path(public_dir)/'result.json'),
        read(Path(public_dir)/'worker_trace.json'), native_dir, public_dir)
    if check_provenance:
        for arm, directory in [('native', native_dir), ('public', public_dir)]:
            try:
                provenance(directory)
                result['checks'].append({'name': f'{arm}_provenance', 'passed': True, 'detail': 'seal/source/guard verified'})
            except (ValueError, KeyError, OSError) as exc:
                result['checks'].append({'name': f'{arm}_provenance', 'passed': False, 'detail': str(exc)})
    result['qualified'] = all(c['passed'] for c in result['checks'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--public', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    snapshot(args.out, extra=list(HERE.glob('*.py')) + list(HERE.glob('*.md')) + list(HERE.glob('*.json')))
    result = {'schema': 'r9ac-forward-reduction/1', 'qualified': False, 'checks': [], 'summaries': {}}
    try:
        result = evaluate(args.native, args.public)
        write_json(args.out / 'inputs.json', [{'path': str(p.resolve()), 'manifest_sha256': digest(p/'manifest.json')}
                                            for p in [args.native, args.public]])
    except BaseException as exc:
        result['checks'].append({'name': 'reducer_completion', 'passed': False, 'detail': repr(exc)})
        result['qualified'] = False
    finally:
        sources = read(args.out / 'source_manifest.json')['files']
        rows = [{'file': row['file'], 'original': row['original'], 'captured_sha256': row['sha256'],
                 'end_sha256': digest(row['original']) if Path(row['original']).is_file() else None} for row in sources]
        unchanged = all(row['captured_sha256'] == row['end_sha256'] for row in rows)
        write_json(args.out / 'source_boundary.json', {'rows': rows, 'unchanged': unchanged})
        result['checks'].append({'name': 'reducer_source_boundary', 'passed': unchanged, 'detail': 'captured source identity'})
        result['qualified'] &= unchanged
        write_json(args.out / 'verdicts.json', result)
        seal(args.out)
    print(json.dumps({'qualified': result['qualified'], 'checks': len(result['checks']),
                      'failed': [c for c in result['checks'] if not c['passed']], 'summaries': result['summaries']}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
