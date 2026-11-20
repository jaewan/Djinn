"""CPU failure/contract controls for the B1 capable-baseline adapter."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from array import array
import asyncio
import hashlib
import json
import subprocess
import sys

import pytest

from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_contract as spec
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_incumbent as adapter
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_compare as reader


def fixture():
    return {'n': 1, 'context': 8192, 'generated_tokens': 2, 'visits': 2,
        'model': 'Qwen/Qwen2.5-7B-Instruct', 'revision': 'a09a35458c702b33eeacc393d103063234e8bc28',
        'rows': [{'id': 'r9r-s000', 'prompt_ids': [1] * 8192, 'tool_ids': [2] * 8}]}


def fake_request(events, *, bad=None):
    def request(op, **args):
        events.append((op, deepcopy(args)))
        if op != 'generate':
            return {'resource_observation': {'unfinished_requests': 0}}
        rows = [dict(id=r['id'], full_prompt_ids=list(r['prompt_ids']), generated_ids=[2, 3],
                     finished=True, finish_reason='length') for r in args['rows']]
        if bad == 'missing': rows.pop()
        if bad == 'reordered': rows.reverse()
        if bad == 'unfinished': rows[0]['finished'] = False
        if bad == 'wrong_prefix': rows[0]['full_prompt_ids'] = [7]
        if bad == 'wrong_tokens': rows[0]['generated_ids'] = [3]
        return {'rows': rows}
    return request


@pytest.mark.parametrize('condition', spec.CONDITIONS)
def test_ready_batching_actual_continuations_and_unchanged_pressure(condition):
    calls, events = [], []
    result = spec.run_incumbent_protocol(fixture()['rows'][0], condition, fake_request(calls),
                                         lambda kind, **values: events.append((kind, values)))
    assert result['batches'] == spec.expected_batches()
    assert len(result['rows']) == 12 and len(result['completed_histories']) == 6
    generations = [args['rows'] for op, args in calls if op == 'generate']
    assert [len(x) for x in generations] == [1, 1, 4, 1, 1, 4]
    for batch in [generations[1], generations[4], generations[5]]:
        assert all(r['prompt_ids'] == [1] * 8192 + [2, 3] + [2] * 8 for r in batch)
    assert [(op, args) for op, args in calls if op.startswith('b1_')] == [
        ('b1_ballast', {'bytes': spec.BALLAST_BYTES if condition == 'pressure' else 0}), ('b1_release', {})]
    assert not any('reset' in op or 'cache' in op for op, _ in calls)
    assert [v['owner'] for k, v in events if k == 'history_released'] == ['warm', 'b', 'a0', 'a1', 'a2', 'a3']


@pytest.mark.parametrize('bad', ['missing', 'unfinished', 'wrong_prefix', 'wrong_tokens'])
def test_protocol_does_not_hide_failed_offered_work(bad):
    calls = []
    with pytest.raises(ValueError):
        spec.run_incumbent_protocol(fixture()['rows'][0], 'pressure', fake_request(calls, bad=bad), lambda *a, **k: None)
    assert len(calls) == 1


def test_protocol_does_not_reorder_ready_a_batch():
    calls = []
    with pytest.raises(ValueError, match='reordered'):
        spec.run_incumbent_protocol(fixture()['rows'][0], 'pressure', fake_request(calls, bad='reordered'), lambda *a, **k: None)
    assert len(calls) == 3


def outputs():
    distributions = [{i: NS(logprob=x) for i, x in enumerate(values)} for values in ([0., 1., 3., 2.], [0., 1., 2., 3.])]
    return [NS(request_id='engine-1', prompt_token_ids=[1, 2], finished=True, num_cached_tokens=0,
        outputs=[NS(index=0, token_ids=[2, 3], finish_reason='length', stop_reason=None,
                    logprobs=distributions)])]


def test_complete_cpu_vector_comes_from_actual_engine_raw_logits():
    row = adapter.pack_full_outputs([{'id': 'a.v0', 'prompt_ids': [1, 2]}], outputs(), vocab=4)[0]
    assert list(reader.decode_vector(row['cpu_logits'], vocab=4)) == [0., 1., 2., 3.]
    assert row['step_argmax_ids'] == row['generated_ids'] == [2, 3]


@pytest.mark.parametrize('change', ['missing_vocab', 'nonfinite', 'wrong_greedy', 'wrong_prompt', 'unfinished'])
def test_full_endpoint_mutations_refuse(change):
    value = outputs()
    if change == 'missing_vocab': del value[0].outputs[0].logprobs[-1][0]
    if change == 'nonfinite': value[0].outputs[0].logprobs[0][0].logprob = float('nan')
    if change == 'wrong_greedy': value[0].outputs[0].token_ids = [2, 2]
    if change == 'wrong_prompt': value[0].prompt_token_ids = [2, 1]
    if change == 'unfinished': value[0].finished = False
    with pytest.raises(ValueError):
        adapter.pack_full_outputs([{'id': 'a.v0', 'prompt_ids': [1, 2]}], value, vocab=4)


def test_engine_keeps_legal_optimized_policy():
    config = adapter.engine_config()
    original = adapter.ORIGINAL_ENGINE_CONFIG()
    changed = {k for k in config if config.get(k) != original.get(k)}
    assert changed == {'kv_cache_memory_bytes', 'gpu_memory_utilization', 'max_logprobs', 'logprobs_mode'}
    assert config['enforce_eager'] is False and config['enable_prefix_caching'] is True
    assert config['max_num_seqs'] == 80 and config['max_num_batched_tokens'] == 8192
    assert config['kv_cache_memory_bytes'] == 2 * spec.GIB
    assert adapter.sampling_kwargs()['logprobs'] == -1
    assert adapter.sampling_kwargs()['temperature'] == 0
    # The shared managed-launch seam must not recurse under its scoped binding.
    with adapter.bindings(adapter.shared.base, engine_config=adapter.engine_config):
        assert adapter.engine_config() == config


def test_resource_contract_discloses_distinct_host_accounting():
    value = spec.contract(fixture())
    assert value['raw_host_rss_gib'] == 96 and value['baseline_host_kv_cache_bytes'] == 0
    assert value['public_participating_payload_limit_bytes'] == 32 * spec.GIB
    assert 'arm-local' in value['common_host_scope']
    assert value['ballast_bytes'] == 23687331840 and value['max_gpu_allocated_bytes'] == 41 * spec.GIB
    assert value['numerical_rule']['limit_nats'] == .05
    assert value['public_shutdown_copy_inventory'] == {
        'djinn_phase': 'observed_positive', 'djinn_resident': 'exactly_zero'}


@pytest.mark.parametrize('arm', ['djinn_phase', 'djinn_resident'])
def test_public_shutdown_inventory_is_selected_before_observer_construction(tmp_path, monkeypatch, arm):
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_public
    monkeypatch.setenv('DJINN_B1_COMPARISON_ARM', arm)
    monkeypatch.setenv('DJINN_B1_COMPARISON_CONDITION', 'no_pressure')
    gate = b1_public.Extension(tmp_path, 'pressure_resume').shutdown
    assert gate.stage == 'new' and gate.report['copies'] == []
    assert gate.copy_inventory == gate.report['copy_inventory'] == spec.public_shutdown_copy_inventory(arm)


def synthetic_public_shutdown(arm):
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate.test_audit import shutdown_fixture
    raw, report = shutdown_fixture('pressure_resume')
    # This is a synthetic receipt control, not observed hardware or model work.
    encoded = json.dumps([raw, report])
    for index in range(4):
        encoded = encoded.replace(f'blocker{index}', f'a{index}')
    raw, report = json.loads(encoded)
    raw['copy_inventory'] = spec.public_shutdown_copy_inventory(arm)
    for event in raw['events']:
        if event['event'] == 'copy_return': event['success'] = True
    if arm == 'djinn_resident':
        raw['copies'] = []
        raw['events'] = [event for event in raw['events'] if event['event'] not in ('copy_begin', 'copy_return')]
    return raw, report


@pytest.mark.parametrize('arm', ['djinn_phase', 'djinn_resident'])
@pytest.mark.parametrize('change', [None, 'policy', 'live_storage', 'live_wrapper', 'duplicate_storage',
                                   'empty_storage', 'missing_drain', 'missing_fence'])
def test_both_shutdown_policies_require_full_watched_custody_and_physical_drain(arm, change):
    raw, report = synthetic_public_shutdown(arm)
    if change == 'policy': raw['copy_inventory'] = 'unbound'
    if change == 'live_storage': raw['tracked_storages'][0]['storage_expired'] = False
    if change == 'live_wrapper': raw['tracked_storages'][0]['tensor_wrappers_alive'] = 1
    if change == 'duplicate_storage': raw['tracked_storages'].append(deepcopy(raw['tracked_storages'][0]))
    if change == 'empty_storage': raw['tracked_storages'] = []
    if change == 'missing_drain': raw['drain']['called'] = False
    if change == 'missing_fence': raw['events'] = [e for e in raw['events'] if e['event'] != 'fence_end']
    if change is None:
        checks = reader.public_shutdown_checks(raw, report, arm)
        assert checks['nonvacuous_cpp_storage_and_tensor_alias_expiry']
    else:
        with pytest.raises(ValueError):
            reader.public_shutdown_checks(raw, report, arm)


@pytest.mark.parametrize('change', ['row', 'copy_begin', 'copy_return'])
def test_resident_shutdown_rejects_any_unexpected_copy_receipt_or_journal(change):
    raw, report = synthetic_public_shutdown('djinn_resident')
    if change == 'row':
        phase, _ = synthetic_public_shutdown('djinn_phase')
        raw['copies'] = phase['copies'][:1]
    else:
        raw['events'].insert(0, {'event': change, 'index': 0, 'monotonic_ns': 0})
    with pytest.raises(ValueError):
        reader.public_shutdown_checks(raw, report, 'djinn_resident')


@pytest.mark.parametrize('change', ['missing_row', 'index', 'owner', 'missing_begin', 'missing_return',
                                   'return_success', 'return_time', 'bytes', 'event_ready'])
def test_phase_shutdown_binds_all_eight_copy_rows_to_the_actual_journal(change):
    raw, report = synthetic_public_shutdown('djinn_phase')
    if change == 'missing_row': raw['copies'].pop()
    if change == 'index': raw['copies'][0]['index'] = 1
    if change == 'owner': raw['copies'][0]['session_id'] = 'different-owner'
    if change.startswith('missing_') and change != 'missing_row':
        kind = 'copy_begin' if change == 'missing_begin' else 'copy_return'
        raw['events'] = [e for e in raw['events'] if not (e['event'] == kind and e['index'] == 0)]
    if change == 'return_success':
        next(e for e in raw['events'] if e['event'] == 'copy_return')['success'] = False
    if change == 'return_time': raw['copies'][0]['returned_ns'] = 1000
    if change == 'bytes': raw['copies'][0]['logical_bytes'] -= 1
    if change == 'event_ready': raw['copies'][0]['event_ready_after_fence'] = False
    with pytest.raises(ValueError):
        reader.public_shutdown_checks(raw, report, 'djinn_phase')


def test_public_policy_overrides_ambient_tiny_options(monkeypatch):
    import os
    for key in ('DJINN_OFFLOOP_MODEL_LAUNCH', 'DJINN_HASH_MAPPED_PAGEOUT',
                'DJINN_ENABLE_RING_TURNOVER', 'DJINN_RETAIN_IMMUTABLE_HOST_SOURCES'):
        monkeypatch.setenv(key, '1')
    selected = dict(os.environ, **spec.public_environment())
    for key in ('DJINN_OFFLOOP_MODEL_LAUNCH', 'DJINN_HASH_MAPPED_PAGEOUT',
                'DJINN_ENABLE_RING_TURNOVER', 'DJINN_RETAIN_IMMUTABLE_HOST_SOURCES'):
        assert selected[key] == '0'


def test_pretty_printed_fixture_preserves_canonical_prospective_contract(tmp_path):
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_run
    value = fixture()
    path = tmp_path / 'fixture.json'
    path.write_text(json.dumps(value, indent=2) + '\n')
    policy = b1_run.make_policy(value, path, arm='incumbent_apc', condition='no_pressure',
        frozen={}, cpu_sha='cpu', native_sha='native', oracle_sha='oracle', prior=None)
    assert all(policy[key] == expected for key, expected in spec.contract(value).items())
    assert policy['fixture_sha256'] != policy['fixture_file_sha256']
    assert policy['fixture_file_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_matrix_requires_complete_no_pressure_controls():
    rows = [dict(arm=arm, condition=condition, qualified=True, capture_valid=True,
        contract=spec.contract(fixture()), producer_source_sha256='same', counts={'complete_histories': 6})
        for arm in spec.ARMS for condition in spec.CONDITIONS]
    assert reader.compare_cells(rows)['qualified']
    rows[0]['counts']['complete_histories'] = 1
    assert not reader.compare_cells(rows)['qualified']


def test_producer_identity_excludes_only_separately_qualified_reader_files():
    paths = {str(Path(__file__).with_name(name).resolve()): name for name in
             ('b1_contract.py', 'b1_run.py', 'b1_compare.py', 'test_b1_comparison.py')}
    original = spec.producer_identity(paths)
    for name in ('b1_compare.py', 'test_b1_comparison.py'):
        paths[str(Path(__file__).with_name(name).resolve())] = 'new-reader-hash'
    assert spec.producer_identity(paths) == original
    paths[str(Path(__file__).with_name('b1_run.py').resolve())] = 'new-producer-hash'
    assert spec.producer_identity(paths) != original


@pytest.mark.parametrize('mutation', [None, 'qualified', 'counts', 'source', 'contract', 'resealed_during_read'])
def test_matrix_recomputes_raw_cells_instead_of_trusting_sealed_summary(tmp_path, monkeypatch, mutation):
    paths, actual = [], {}
    for arm in spec.ARMS:
        for condition in spec.CONDITIONS:
            path = tmp_path / (arm + '_' + condition)
            path.mkdir()
            value = dict(arm=arm, condition=condition, qualified=True, capture_valid=True,
                contract=spec.contract(fixture()), producer_source_sha256='same',
                counts={'complete_histories': 6}, source_capture=str(path / 'raw'),
                native_reference=str(tmp_path / 'native'), fp32_oracle=str(tmp_path / 'oracle'),
                reader_cpu_gate=str(tmp_path / 'reader_cpu'))
            actual[value['source_capture']] = deepcopy(value)
            if not paths:
                if mutation == 'qualified': actual[value['source_capture']]['qualified'] = False
                if mutation == 'counts': value['counts']['complete_histories'] = 600
                if mutation == 'source': value['producer_source_sha256'] = 'other'
                # Advertising a common contract cannot erase a different raw contract.
                if mutation == 'contract': actual[value['source_capture']]['contract']['ballast_bytes'] += 1
            (path / 'reduction.json').write_text(json.dumps(value))
            reader.seal(path)
            paths.append(path)
    calls = []
    def reduce(capture, native, oracle, auditor_cpu=None):
        calls.append((capture, native, oracle, auditor_cpu))
        if mutation == 'resealed_during_read' and len(calls) == 1:
            (paths[0] / 'new.json').write_text('{}')
            (paths[0] / 'manifest.json').unlink()
            reader.seal(paths[0])
        return actual[str(capture)]
    monkeypatch.setattr(reader, 'reduce_capture', reduce)
    def read_matrix():
        values, seals = reader.reaudit_cells(paths, tmp_path / 'new_reader_cpu')
        return reader.compare_cells(values), seals
    if mutation is None:
        result, seals = read_matrix()
        assert result['qualified'] and len(calls) == len(seals) == 6
        assert all(c[-1] == tmp_path / 'new_reader_cpu' for c in calls)
    else:
        with pytest.raises(ValueError):
            read_matrix()
        assert calls


def test_actual_prefix_score_reuse_never_fabricates_coverage():
    rows = [{'id': 'b.v0', 'full_prompt_ids': [1, 2], 'generated_ids': [2, 3]}]
    scores = {'rows': [{'prefix_sha256': spec.identity([1, 2] + [2, 3][:step]), 'target_id': token,
        'max_logit': 10., 'selected_logit': 10., 'all_logits_finite': True}
        for step, token in enumerate([2, 3])]}
    assert reader.numerical_witnesses(rows, scores)['qualified']
    changed = deepcopy(rows)
    changed[0]['generated_ids'][0] = 1
    result = reader.numerical_witnesses(changed, scores)
    assert not result['qualified'] and not result['all_actual_tokens_covered']
    assert all(r['regret_nats'] is None for r in result['witnesses'])


def test_no_complete_history_is_invented_after_refusal():
    rows = [{'owner': 'b', 'visit': 0, 'generated_ids': [2, 3]},
            {'owner': 'b', 'visit': 1, 'refused': True}]
    assert reader.histories(rows, fixture()['rows'][0]) == []


def synthetic_incumbent_capture(root):
    """Full endpoint/pressure journal fixture; never presented as model work."""
    fx = fixture()
    events = []
    clock = 0
    def emit(kind, **values):
        nonlocal clock
        clock += 1
        events.append(dict(kind='b1_' + kind, monotonic_ns=clock, **values))
    vector = array('f', [0.] * spec.VOCAB)
    vector[3] = 1.
    payload = vector.tobytes()
    sha = hashlib.sha256(payload).hexdigest()
    ballast = 0
    counter = 0
    def request(op, **values):
        nonlocal ballast, counter
        if op == 'generate':
            result = []
            for request_row in values['rows']:
                counter += 1
                row = dict(id=request_row['id'], full_prompt_ids=request_row['prompt_ids'],
                    prompt_ids=request_row['prompt_ids'], submitted_prompt_ids=request_row['prompt_ids'],
                    generated_ids=[2, 3], finished=True, finish_reason='length', completion_index=0,
                    engine_request_id='e' + str(counter), num_cached_tokens=8192,
                    cpu_logits_sha256=sha, cpu_logits_shape=[1, 1, spec.VOCAB],
                    cpu_logits_dtype='float32', cpu_logits_byteorder='little', step_argmax_ids=[2, 3])
                result.append(row)
            emit('engine_outputs', rows=deepcopy(result))
            for row in result:
                filename = row['id'] + '.f32'
                (root / filename).write_bytes(payload)
                row.update(cpu_logits_file=filename, cpu_received_sha256=sha)
            return {'rows': result}
        if op == 'b1_ballast':
            ballast = values['bytes']
            emit('ballast_command', operation=op, result=[])
        if op == 'b1_release':
            ballast = 0
            emit('ballast_command', operation=op, result=[])
        return {'resource_observation': {'unfinished_requests': 0,
            'workers': [{'ballast_bytes': ballast, 'peak_allocated_bytes': 30 * spec.GIB}]}}
    data = spec.run_incumbent_protocol(fx['rows'][0], 'pressure', request, emit)
    ready = dict(fixture_sha256=spec.identity(fx), config=adapter.engine_config(), connector='none', dtype='float16',
        resolved=dict(enforce_eager=False, kv_connector=None, max_num_seqs=80, max_num_batched_tokens=8192,
                      compilation_config='CompilationMode.VLLM_COMPILE: 3; CUDAGraphMode.FULL_AND_PIECEWISE'),
        adapter=dict(enable_prefix_caching=True, sampling=adapter.sampling_kwargs(),
                     kv_cache_memory_bytes=spec.KV_CACHE_BYTES, logprobs_mode='raw_logits'))
    report = dict(data, schema='b1-incumbent-comparison/1', arm='incumbent_apc', condition='pressure',
        fixture=fx, fixture_sha256=spec.identity(fx), contract_sha256=spec.identity(spec.contract(fx)),
        completed=True, shutdown_ack=True, client_visible_gpus=0, client_cuda_initialized=False, server_info=ready)
    cleanup = dict(valid=True, engine_shutdown=True, unfinished_before_shutdown=0,
                   engine_after=[dict(exitcode=0, alive=False)])
    for name, value in [('client_report.json', report), ('ready.json', ready),
                        ('worker_cleanup.json', cleanup), ('exit.json', dict(client=0, worker=0))]:
        (root / name).write_text(json.dumps(value))
    (root / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    return fx


def test_independent_reader_accepts_complete_synthetic_capture(tmp_path):
    fx = synthetic_incumbent_capture(tmp_path)
    rows, body = reader.incumbent_body(tmp_path, fx, 'pressure')
    assert body['valid'] and len(rows) == 12
    assert len(reader.histories(rows, fx['rows'][0])) == 6


@pytest.mark.parametrize('change', ['drop_a', 'wrong_pressure', 'early_release', 'disable_apc',
                                   'wrong_prefix', 'unfinished', 'dead_engine_alive', 'mutate_vector',
                                   'extra_token', 'bool_token'])
def test_independent_reader_rejects_synthetic_mutations(tmp_path, change):
    fx = synthetic_incumbent_capture(tmp_path)
    report_file = tmp_path / 'client_report.json'
    report = json.loads(report_file.read_text())
    if change == 'drop_a': report['rows'].pop()
    if change == 'wrong_pressure': report['observations']['after_a']['resource_observation']['workers'][0]['ballast_bytes'] -= 1
    if change == 'disable_apc': report['server_info']['adapter']['enable_prefix_caching'] = False
    if change == 'wrong_prefix': report['rows'][-1]['full_prompt_ids'] = [7]
    if change == 'unfinished': report['rows'][0]['finished'] = False
    if change in ('extra_token', 'bool_token'):
        ids = [2, 2, 3] if change == 'extra_token' else [True, 3]
        report['rows'][0]['generated_ids'] = ids
        report['rows'][0]['step_argmax_ids'] = ids
        path = tmp_path / 'events.jsonl'
        data = [json.loads(x) for x in path.read_text().splitlines()]
        engine_row = next(e for e in data if e['kind'] == 'b1_engine_outputs')['rows'][0]
        engine_row.update(generated_ids=ids, step_argmax_ids=ids)
        path.write_text(''.join(json.dumps(e) + '\n' for e in data))
    if change == 'mutate_vector': (tmp_path / report['rows'][0]['cpu_logits_file']).write_bytes(b'\0')
    if change == 'dead_engine_alive':
        path = tmp_path / 'worker_cleanup.json'
        data = json.loads(path.read_text()); data['engine_after'][0]['alive'] = True
        path.write_text(json.dumps(data))
    if change == 'early_release':
        path = tmp_path / 'events.jsonl'
        data = [json.loads(x) for x in path.read_text().splitlines()]
        next(e for e in data if e.get('operation') == 'b1_release')['monotonic_ns'] = 0
        path.write_text(''.join(json.dumps(e) + '\n' for e in data))
    report_file.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        reader.incumbent_body(tmp_path, fx, 'pressure')


@pytest.mark.parametrize('arm,refuse_b', [('djinn_phase', False), ('djinn_resident', True)])
def test_public_schedule_preserves_useful_a_after_b_outcome(monkeypatch, arm, refuse_b):
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_public as public
    monkeypatch.setenv('DJINN_B1_COMPARISON_ARM', arm)
    monkeypatch.setenv('DJINN_B1_COMPARISON_CONDITION', 'pressure')
    events = []
    class IO:
        run_id = 'abc'
        report = {'rows': []}
        async def close(self, sid): events.append(('close', sid))
        async def command(self, tag, op): events.append(('command', op))
        async def observe(self, tag): events.append(('observe', tag))
        async def phase(self, sid, phase): events.append(('phase', sid, phase))
    async def first(io, case, name, **kwargs):
        events.append(('first', name))
        if name == 'b' and refuse_b:
            io.report['rows'].append({'label': 'b_v0', 'error': 'ResourceExhaustedError(example)',
                'decoded_responses': [{'status': 'error', 'message': 'RESOURCE_EXHAUSTED: example'}]})
            raise RuntimeError('public refusal')
        return {'owner': name}
    async def resume(io, case, name, earlier, **kwargs):
        assert earlier == {'owner': name}
        events.append(('resume', name))
        return earlier
    monkeypatch.setattr(public.public, 'first', first)
    monkeypatch.setattr(public.public, 'resume', resume)
    io = IO()
    asyncio.run(public.acquire(io, fixture()['rows'][0]))
    assert ('resume', 'b') in events if not refuse_b else ('resume', 'b') not in events
    assert all(('resume', f'a{i}') in events for i in range(4))
    b_close = events.index(('close', 'r9w-abc-b'))
    assert all(events.index(('resume', f'a{i}')) > b_close for i in range(4))
    assert events[-1] == ('command', 'pressure_release')
    assert len(io.report['blocked']) == int(refuse_b)


@pytest.mark.parametrize('script', ['b1_incumbent.py', 'b1_run.py', 'b1_compare.py'])
def test_cli_imports_in_fresh_isolated_process(tmp_path, script):
    result = subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).with_name(script)), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'usage:' in result.stdout
