"""CPU-only adversarial controls for the independent R9-W public gate."""
import asyncio
from contextlib import nullcontext
from copy import deepcopy
import hashlib
from pathlib import Path

import pytest
import torch

from OSDI_Evaluation.resubmission_fleet.public_resource_gate import audit as reducer
from service_projection.test_reduce_smoke import case as old_fixture
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from r9s_histories import extract_reference
from r9s_oracle import canonical_histories, prepare_histories


def test_auditor_cli_imports_in_fresh_isolated_process(tmp_path):
    """The CLI imports its contract dependencies without pytest path pollution.

    Contract dependencies load at module import, so --help exercises the same
    monitor/pressure resolution used by a real complete pressure acquisition.
    """
    import os
    import subprocess
    import sys
    bootstrap = ('import runpy,sys; sys.path.insert(0,sys.argv[1]); '
                 'path=sys.argv[2]; sys.argv=[path,"--help"]; runpy.run_path(path,run_name="__main__")')
    result = subprocess.run([sys.executable, '-I', '-B', '-c', bootstrap,
        str(reducer.REPO), str(reducer.HERE / 'audit.py')], cwd=tmp_path,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--auditor-cpu-gate' in result.stdout and '--reference' in result.stdout


def _receipt(label, decoded):
    wire = ModelExecutionSerializer.serialize_execute_response(*decoded)
    return dict(label=label, file=label + '-decoded-00.pt', status=decoded[2], message=decoded[3],
        wire_bytes=len(wire), wire_sha256=hashlib.sha256(wire).hexdigest(), kv_scan_complete=True, kv_hits=[])


def fixture(stage='small'):
    """Reuse the older synthetic full-vocabulary reference, not its verdicts."""
    old = old_fixture()
    run_id = old['report']['run_id']
    reference, scores = old['reference'], old['scores']
    if stage == 'pressure_resume':
        reference['fixture'].update(fixture_role='pressure_resume', n=1)
        reference['fixture_sha256'] = reducer.identity(reference['fixture'])
    if stage == 'fleet':
        _expand_reference(reference, scores, old['native'])
    report = dict(schema='r9w-public-resource/1', stage=stage, run_id=run_id, rows=[], observations={}, phases=[], close={},
                  client_visible_gpus=0, client_cuda_initialized=False)
    tensors = {}
    for index, spec in enumerate(reducer.call_inventory(stage)):
        label, owner, visit = spec['label'], spec['owner'], spec['visit']
        arm = 'optin' if stage in ('pressure', 'pressure_resume') else 'ordinary'
        row = deepcopy(next(r for r in old['report']['rows'] if r['label'] == f'{arm}_v{visit}'))
        sid = f'r9w-{run_id}-{owner}'
        row.update(label=label, id=sid, case_id=spec['case_id'], submitted_at=10 * index + 1,
                   response_at=10 * index + 2, ended_at=10 * index + 3, returned_tensor=label + '-returned.pt')
        row['hints']['session_id'] = sid
        selected = reference['fixture']['rows'][int(spec['case_id'][-3:])]
        full = list(selected['prompt_ids']) + ([5, 7] + selected['tool_ids'] if visit else [])
        row.update(full_prompt_ids=full, sent_ids=[7] + selected['tool_ids'] if visit else full)
        value = old['native'][f'r9r-s000-v{visit}-cached-logits.pt'].reshape(1, 1, -1)
        if spec['refused']:
            metrics = dict(required_bytes=1_635_910_144, free_bytes=4_186_047_488,
                           safety_margin_bytes=int(2.5 * reducer.GIB), phase='llm_prefill',
                           error_code='RESOURCE_EXHAUSTED', error_reason='physical_hbm_reservation',
                           queue_latency_ms=0.22649765014648438)
            message = (f"RESOURCE_EXHAUSTED: llm_prefill requires {metrics['required_bytes']} bytes plus "
                       f"{metrics['safety_margin_bytes']} safety bytes, but only {metrics['free_bytes']} GPU bytes are free")
            decoded = (None, metrics, 'error', message)
            for key in ('response_at', 'returned_tensor', 'metrics', 'generation', 'generated_ids', 'result_shape', 'result_dtype'):
                row.pop(key)
            row.update(expected_refusal=True, response_received=False, error='RuntimeError(RESOURCE_EXHAUSTED)')
        else:
            decoded = (value, row['metrics'], 'success', None)
            tensors[row['returned_tensor']] = value
        receipt = _receipt(label, decoded)
        if stage == 'pressure_resume':
            wire = ModelExecutionSerializer.serialize_execute_response(*decoded)
            receipt.update(observer_schema='merged-fleet-owned-decoded/1', receive_hashing=True,
                received_frame_sha256=hashlib.sha256(len(wire).to_bytes(8, 'big') + wire).hexdigest())
        row['decoded_responses'] = [receipt]
        tensors[receipt['file']] = decoded
        report['rows'].append(row)
    return dict(report=report, tensors=tensors, native_reference=reference, native=old['native'], fp32_scores=scores,
        input_record=dict(stage=stage, run_id=run_id, cases=reference['fixture']['rows'],
            reference_fixture_sha256=reducer.identity(reference['fixture']), model=reducer.MODEL, revision=reducer.REVISION))


def _expand_reference(reference, scores, native):
    original_case, original_rows = deepcopy(reference['fixture']['rows'][0]), deepcopy(reference['rows'])
    reference['fixture']['rows'], reference['rows'] = [], []
    reference['fixture']['n'] = 80
    for index in range(80):
        case = deepcopy(original_case)
        case['id'] = f'r9r-s{index:03}'
        case['prompt_ids'][-1] += index
        reference['fixture']['rows'].append(case)
        for visit, old in enumerate(original_rows):
            row = deepcopy(old)
            row.update(id=case['id'], prompt_ids=case['prompt_ids'] + ([5, 7] + case['tool_ids'] if visit else []))
            for step in range(2):
                row['steps'][step]['logical_prefix_sha256'] = reducer.identity(row['prompt_ids'] + row['generated_ids'][:step])
            row['logical_prefix_sha256'] = reducer.identity(row['prompt_ids'] + row['generated_ids'][:1])
            reference['rows'].append(row)
            native[f"{case['id']}-v{visit}-cached-logits.pt"] = native[f'r9r-s000-v{visit}-cached-logits.pt']
    reference['fixture_sha256'] = reducer.identity(reference['fixture'])
    histories = extract_reference(reference['fixture'], reference)
    example = deepcopy(scores['rows'][0])
    scores.update(histories_sha256=reducer.identity(canonical_histories(histories)), rows=[])
    for history in prepare_histories(histories):
        for index in range(4):
            score = deepcopy(example)
            score.update(id=history['id'], visit=index // 2, step=index % 2, history_sha256=history['history_sha256'],
                transcript_sha256=history['transcript_sha256'], transcript_length=len(history['transcript_ids']),
                position=history['target_positions'][index], prefix_sha256=history['prefix_sha256s'][index], target_id=history['target_ids'][index])
            scores['rows'].append(score)


def numerical(data):
    return reducer.numerical_facts(data['report'], data['tensors'].__getitem__, data['native_reference'],
        data['native'].__getitem__, data['fp32_scores'], data['input_record'])


def row(data, label):
    return next(r for r in data['report']['rows'] if r['label'] == label)


def rewire(data, label, decoded=None):
    target = row(data, label)
    filename = target['decoded_responses'][0]['file']
    if decoded is not None:
        data['tensors'][filename] = decoded
    target['decoded_responses'] = [_receipt(label, data['tensors'][filename])]


@pytest.mark.parametrize('stage,count,tokens', [('small', 2, 4), ('fleet', 81, 162), ('pressure', 9, 16), ('pressure_resume', 13, 24)])
def test_actual_full_payload_prefix_and_wire_bindings(stage, count, tokens):
    data = fixture(stage)
    original = deepcopy(data['report'])
    result = numerical(data)
    assert result['valid'], [k for k, v in result['checks'].items() if not v]
    assert result['offered_calls'] == count and len(result['numerical']) == tokens
    assert data['report'] == original


def test_fleet_inventory_is_not_eighty_completed_histories():
    specs = reducer.call_inventory('fleet')
    assert len(specs) == 81 and sum(s['visit'] == 1 for s in specs) == 1
    assert len({s['owner'] for s in specs}) == 80
    assert specs[-1]['owner'] == 's000'


@pytest.mark.parametrize('mutate', [
    lambda d: d['report']['rows'].pop(),
    lambda d: d['report']['rows'].__setitem__(1, deepcopy(d['report']['rows'][0])),
    lambda d: row(d, 's000_v0')['generation']['generated_ids'].__setitem__(0, 99),
    lambda d: row(d, 's000_v0')['generation'].update(pending_suffix=[]),
    lambda d: row(d, 's000_v0')['generation'].update(pending_suffix=[7, 7]),
    lambda d: row(d, 's000_v1')['sent_ids'].pop(0),
    lambda d: row(d, 's000_v1')['sent_ids'].insert(0, 7),
    lambda d: row(d, 's000_v1')['full_prompt_ids'].__setitem__(-9, 99),
    lambda d: row(d, 's000_v0').update(result_shape=[1, reducer.VOCAB]),
    lambda d: row(d, 's000_v0')['decoded_responses'][0].update(wire_sha256='f' * 64),
    lambda d: d['fp32_scores']['rows'].pop(),
    lambda d: d['input_record'].update(model='different'),
])
def test_numerical_mutations_fail_closed(mutate):
    data = fixture()
    mutate(data)
    assert not numerical(data)['valid']


@pytest.mark.parametrize('change', ['nan', 'wrong_shape', 'different_finite_vector', 'kv_leak'])
def test_actual_decoded_payload_is_read_not_producer_boolean(change):
    data = fixture()
    label = 's000_v0'
    target = row(data, label)
    original = data['tensors'][target['decoded_responses'][0]['file']]
    value = original[0].clone()
    if change == 'nan':
        value[0, 0, 10] = float('nan')
    elif change == 'wrong_shape':
        value = value.reshape(1, -1)
    elif change == 'different_finite_vector':
        value[0, 0, 10] = -.5
    metrics = deepcopy(original[1])
    if change == 'kv_leak':
        metrics['nested'] = {'past_key_values': [[1]]}
    data['tensors'][target['returned_tensor']] = value
    rewire(data, label, (value, metrics, original[2], original[3]))
    assert not numerical(data)['valid']


@pytest.mark.parametrize('mutate', [
    lambda d: row(d, 'target_v0')['hints'].pop('generation_projection'),
    lambda d: row(d, 'target_v0')['generation'].pop('projection'),
    lambda d: row(d, 'target_v0')['generation']['projection'].update(final_projection_calls=0),
    lambda d: row(d, 'target_v0').update(id='new-target-after-failure'),
    lambda d: row(d, 'target_v0')['hints'].update(max_new_tokens=1),
    lambda d: row(d, 'target_refused').update(expected_refusal=False),
])
def test_projection_and_identical_retry_cannot_be_inferred(mutate):
    data = fixture('pressure')
    mutate(data)
    assert not numerical(data)['valid']


@pytest.mark.parametrize('change', ['fits', 'queue_error', 'fake_success', 'missing_tuple'])
def test_expected_refusal_requires_real_numeric_wire_boundary(change):
    data = fixture('pressure')
    label = 'target_refused'
    target = row(data, label)
    decoded = list(data['tensors'][target['decoded_responses'][0]['file']])
    if change == 'fits':
        decoded[1]['free_bytes'] = 10 * reducer.GIB
    elif change == 'queue_error':
        decoded[3] = 'RESOURCE_EXHAUSTED: prefill waited too long'
    elif change == 'fake_success':
        decoded[2] = 'success'
    else:
        target['decoded_responses'] = []
        assert not numerical(data)['valid']
        return
    rewire(data, label, tuple(decoded))
    assert not numerical(data)['valid']


def lifecycle_fixture():
    data = fixture()
    report, run = data['report'], data['report']['run_id']
    sid = f'r9w-{run}-s000'
    def observation(length=None, parked=False, t=0):
        return dict(t=t, sessions={} if length is None else {sid: dict(cache_len=None if parked else length,
            device_bytes=0 if parked else length * reducer.KV_BYTES_PER_TOKEN, kv_resident=not parked, is_swapped=parked)},
            host_mappings={sid: length * reducer.KV_BYTES_PER_TOKEN} if parked else {},
            cuda_allocated=16 * reducer.GIB + (length * reducer.KV_BYTES_PER_TOKEN if length and not parked else 0))
    report['observations'] = dict(before=observation(t=0), first_s000=observation(8193, t=4),
        parked_s000=observation(8193, True, 7), barrier_parked=observation(8193, True, 7.5),
        restored_s000=observation(8193, t=10), continued_s000=observation(8203, t=14), final=observation(t=16))
    report['observations'][sid + ':closed'] = observation(t=15)
    report['phases'] = [dict(id=sid, phase=p, ack=True, started_at=a, ended_at=b) for p, a, b in [('IO_WAIT', 5, 6), ('COMPUTE', 8, 9)]]
    report['close'] = {sid: dict(session_id=sid, status='success')}
    worker = observation(t=17)
    worker['executions'] = [dict(id=sid, dtype='torch.float16', revision=reducer.REVISION, attention='sdpa',
        success=True, started=r['submitted_at'], ended=r['response_at']) for r in report['rows']]
    data['worker_final'] = worker
    return data


def test_real_placement_order_and_live_release_positive():
    data = lifecycle_fixture()
    result = reducer.public_lifecycle_facts(data['report'], data['worker_final'])
    assert result['valid'], result['checks']


@pytest.mark.parametrize('change', ['noop_park', 'no_live_drop', 'missing_close', 'wrong_cache_length', 'fake_executor'])
def test_acks_cannot_replace_actual_lifecycle(change):
    data = lifecycle_fixture()
    obs = data['report']['observations']
    if change == 'noop_park':
        obs['parked_s000']['sessions'] = deepcopy(obs['first_s000']['sessions'])
    elif change == 'no_live_drop':
        obs['parked_s000']['cuda_allocated'] = obs['first_s000']['cuda_allocated']
    elif change == 'missing_close':
        data['report']['close'] = {}
    elif change == 'wrong_cache_length':
        next(iter(obs['continued_s000']['sessions'].values()))['cache_len'] = 8202
    else:
        data['worker_final']['executions'].pop()
    assert not reducer.public_lifecycle_facts(data['report'], data['worker_final'])['valid']


def shutdown_fixture(stage='small'):
    is_pressure = stage in ('pressure', 'pressure_resume')
    run, n = '123456abcdef', 80 if stage == 'fleet' else 4 if is_pressure else 1
    owners = [f'r9w-{run}-' + (f'blocker{i}' if is_pressure else f's{i:03}') for i in range(n)]
    leaves, tracked = {}, []
    for image, owner in enumerate(owners):
        leaves[owner] = []
        for leaf in range(56):
            index = image * 56 + leaf
            pointer = 2 ** 40 + index * 16 * reducer.MIB
            entry = dict(storage_cdata=index + 1, data_ptr=pointer, storage_data_ptr=pointer,
                storage_bytes=reducer.KV_BYTES // 56, logical_bytes=reducer.KV_BYTES // 56,
                shape=[1, 4, 8193, 128], dtype='torch.float16', device='cpu', pinned=True)
            leaves[owner].append(entry)
            tracked.append(dict(entry, storage_expired=True, tensor_wrappers_alive=0,
                                sources=[dict(session_id=owner, role='parked_host')]))
    reserved, segments = n * 56 * 16 * reducer.MIB, n * 56
    host = {'allocation.current': 0, 'allocated_bytes.current': reserved + 56,
            'segment.current': segments, 'reserved_bytes.current': reserved, 'num_host_alloc': segments, 'num_host_free': 0}
    barrier = dict(host_mappings={sid: reducer.KV_BYTES for sid in owners}, host_tensors=leaves,
        host_tensor_inventory_complete=True, host_tensor_inventory_scope='complete_current', host_allocator=dict(host))
    public = dict(stage=stage, run_id=run, observations={('blockers_parked' if is_pressure else 'barrier_parked'): {'resource_gate': {'shutdown': barrier}}})
    empty = dict(sessions={}, host_mappings={}, host_tensors={}, control_image_ids=[], pending_execution_ids=[],
                 retained_execution_result_ids=[], leases={}, server_running=False)
    raw = dict(schema='r9w-shutdown/1', enabled=True, worker_error=None, errors=[], interpreter_exit_observed_here=False,
        environment=dict(torch='2.8.0+cu128', torch_git='a1cb3cc05d46d198467bebbb6e8fba50a325d4e7', cuda_build='12.8', private_release_api='torch._C._host_emptyCache'),
        owners_before_stop=dict(empty), owners_after_stop=dict(empty), owners_after_loop=dict(empty),
        tasks=[dict(done=True, error=None, created_ns=0, completed_ns=190)],
        futures=[dict(done=True, error=None, created_ns=0, completed_ns=190)],
        executors=[dict(kind=k, shutdown=True, threads=[]) for k in ('registration_executor', 'default_executor')],
        threads=[dict(alive=False, ident=123)], listeners=dict(tcp_server=False, transport=None, result_transport=None),
        observation_listener_closed=True, loop_closed=True, lease_close_returned=True,
        python_threads=[dict(name='MainThread', alive=True)], unaccounted_python_threads=[], tracked_storages=tracked,
        progress_monitors=[], copies=[], events=[], host_snapshots={}, drain=dict(requested=True, called=True, returned=True,
            api='torch._C._host_emptyCache', start_ns=1000, end_ns=1100), qualified=False, checks={'producer_lies': False})
    calls = [('allocate_and_swap', sid) for sid in owners] + ([] if stage == 'pressure' else [('restore_and_copy', owners[0])])
    if stage == 'pressure_resume':
        calls += [('restore_and_copy', sid) for sid in owners[1:]]
    for index, (direction, sid) in enumerate(calls):
        raw['copies'].append(dict(index=index, direction=direction, session_id=sid, started_ns=index * 2, returned_ns=index * 2 + 1,
            success=True, logical_bytes=reducer.KV_BYTES, event_recorded=True, event_ready_after_fence=True))
        raw['events'] += [dict(event='copy_begin', index=index, direction=direction, session_id=sid, monotonic_ns=index * 2),
                          dict(event='copy_return', index=index, monotonic_ns=index * 2 + 1)]
    names = ['before_server_stop', 'after_server_stop', 'after_loop', 'fence_begin', 'fence_end', 'gc_begin', 'gc_end', 'quiescent', 'drain_begin', 'drain_end', 'finished']
    raw['events'] += [dict(event=name, monotonic_ns=200 + index * 100) for index, name in enumerate(names)]
    for name, stamp in [('before_fence', 450), ('after_fence', 650), ('after_gc', 850), ('after_drain', 1150)]:
        current = dict(host)
        if name == 'after_drain':
            current.update({'allocation.current': 0, 'segment.current': 0, 'reserved_bytes.current': 0, 'num_host_free': segments})
        raw['host_snapshots'][name] = dict(monotonic_ns=stamp, host=current)
    add_staging(raw, public)
    return raw, public


def add_staging(raw, public):
    tensor = dict(storage_cdata=999999, data_ptr=2 ** 48, storage_data_ptr=2 ** 48,
        storage_bytes=32 * reducer.MIB, logical_bytes=32 * reducer.MIB, shape=[32 * reducer.MIB],
        dtype='torch.uint8', device='cpu', pinned=True, contiguous=True)
    state = dict(captured=True, observed_ns=195, vmu_alive=True, current_vmu_identity=1001,
        global_vmu_identity=1001, global_owner_same=True, current_declared_bytes=32 * reducer.MIB,
        field_is_none=False, current_tensor_identity=2002, current_tensor=tensor, same_tensor=True,
        metadata_matches_capture=True, tensor_weak_alive=True, storage_expired=False)
    after = deepcopy(state)
    after.update(observed_ns=810, field_is_none=True, current_tensor_identity=None, current_tensor=None,
                 same_tensor=False, metadata_matches_capture=False, tensor_weak_alive=False, storage_expired=True)
    raw['staging_owner'] = dict(schema='r9w-vmu-staging/1', captured_at='observer_started', captured_ns=10,
        vmu_identity=1001, device_id=0, attribute='staging', declared_bytes=32 * reducer.MIB, tensor_identity=2002,
        tensor=tensor, host_allocator_at_capture={'allocation.current': 1, 'segment.current': 1, 'reserved_bytes.current': 32 * reducer.MIB},
        before_release=deepcopy(state), release_begin_ns=670, released_ns=680, released=True, after_gc=after)
    for phase in ('owners_before_stop', 'owners_after_stop', 'owners_after_loop'):
        raw[phase]['process_staging'] = deepcopy(state)
    public['observations'].setdefault('before', {'resource_gate': {'shutdown': {}}})
    public['observations'].setdefault('final', {'resource_gate': {'shutdown': {}}})
    for value in public['observations'].values():
        value['resource_gate']['shutdown']['process_staging'] = deepcopy(state)
    raw['tracked_storages'].append(dict(tensor, storage_expired=True, tensor_wrappers_alive=0,
                                       sources=[dict(session_id='<process>', role='vmu_staging')]))
    raw['events'] += [dict(event=name, monotonic_ns=stamp) for name, stamp in
        [('vmu_staging_captured', 10), ('observer_started', 11), ('vmu_staging_release_begin', 670), ('vmu_staging_released', 680)]]
    raw['events'].sort(key=lambda e: e['monotonic_ns'])


@pytest.mark.parametrize('stage,n', [('small', 1), ('fleet', 80), ('pressure', 4)])
def test_raw_dma_shutdown_and_actual_rounded_footprint_positive(stage, n):
    raw, public = shutdown_fixture(stage)
    result = reducer.shutdown_facts(raw, public)
    assert result['valid'], [k for k, v in result['checks'].items() if not v]
    assert result['selected_host_logical_bytes'] == n * 469_819_392
    assert result['selected_rounded_leaf_bytes'] == n * 939_524_096
    assert result['active_bytes_counter_informational_only'] > 0  # Known event-stat defect does not imply a live alias.


@pytest.mark.parametrize('change', ['live_storage', 'live_wrapper', 'pending_task', 'empty_tasks', 'unfinished_thread',
    'unknown_thread', 'live_owner', 'missing_copy', 'incomplete_dma', 'no_drain', 'reserved_remains', 'wrong_free_count',
    'missing_counter', 'zero_footprint', 'duplicate_image', 'omitted_barrier', 'wrong_build', 'false_event_order'])
def test_shutdown_flags_do_not_launder_raw_failures(change):
    raw, public = shutdown_fixture()
    raw['qualified'], raw['checks'] = True, {'producer_pass': True}
    barrier = public['observations']['barrier_parked']['resource_gate']['shutdown']
    if change == 'live_storage': raw['tracked_storages'][0]['storage_expired'] = False
    elif change == 'live_wrapper': raw['tracked_storages'][0]['tensor_wrappers_alive'] = 1
    elif change == 'pending_task': raw['tasks'][0]['done'] = False
    elif change == 'empty_tasks': raw['tasks'] = []
    elif change == 'unfinished_thread': raw['threads'][0]['alive'] = True
    elif change == 'unknown_thread': raw['unaccounted_python_threads'] = [{'name': 'untracked'}]
    elif change == 'live_owner': raw['owners_after_loop']['control_image_ids'] = ['alias']
    elif change == 'missing_copy': raw['copies'].pop()
    elif change == 'incomplete_dma': raw['copies'][0]['event_ready_after_fence'] = False
    elif change == 'no_drain': raw['drain']['called'] = False
    elif change == 'reserved_remains': raw['host_snapshots']['after_drain']['host']['reserved_bytes.current'] = 1
    elif change == 'wrong_free_count': raw['host_snapshots']['after_drain']['host']['num_host_free'] -= 1
    elif change == 'missing_counter': raw['host_snapshots']['after_gc']['host'].pop('segment.current')
    elif change == 'zero_footprint': barrier['host_allocator']['reserved_bytes.current'] = 0
    elif change == 'duplicate_image': next(iter(barrier['host_tensors'].values()))[1] = next(iter(barrier['host_tensors'].values()))[0]
    elif change == 'omitted_barrier': barrier['host_tensor_inventory_complete'] = False
    elif change == 'wrong_build': raw['environment']['torch_git'] = 'unknown'
    else: raw['events'][-3]['monotonic_ns'] = 1
    assert not reducer.shutdown_facts(raw, public)['valid']


def pressure_fixture(stage='pressure'):
    import json
    from OSDI_Evaluation.resubmission_fleet.public_resource_gate.pressure import PressureConfig, plan_pressure
    from dataclasses import asdict
    data = fixture(stage)
    report, run = data['report'], data['report']['run_id']
    margin, high = int(2.5 * reducer.GIB), 1_635_910_144
    def state(image, length=8193, swapped=False, step=2):
        rows = [] if swapped or length is None else [dict(address=2 ** 40 + (image * 56 + i) * 16 * reducer.MIB,
            bytes=length * reducer.KV_BYTES_PER_TOKEN // 56, storage_bytes=length * reducer.KV_BYTES_PER_TOKEN // 56,
            shape=[1, 4, length, 128], dtype='torch.float16', contiguous=True, device='cuda:0') for i in range(56)]
        return dict(cache_len=length if rows else None, kv_resident=bool(rows), is_swapped=swapped,
            device_bytes=sum(r['bytes'] for r in rows), ranges=rows, step_count=step, had_authoritative_kv=length is not None)
    blockers = [f'r9w-{run}-blocker{i}' for i in range(4)]
    target = f'r9w-{run}-target'
    basepolicy = dict(safety_margin_bytes=margin, workspace_highwater_bytes={'prefill': high}, retry_count=0,
        telemetry_errors=0, cache_reclaim_errors=0, active=0, admitted=30, rejected=0, cache_reclaim_attempts=0,
        last_sample=dict(phase='unknown', required_bytes=reducer.GIB, free_bytes=10 * reducer.GIB, safety_margin_bytes=margin))
    prepared = dict(allocated=18_472_220_672, reserved=18_500_000_000, free=28_900_000_000,
        total=47_729_344_512, peak_allocated=18_472_220_672, peak_reserved=18_500_000_000,
        ballast_bytes=0, executor_begins=6, num_device_alloc=100, num_device_free=10, monotonic_ns=100,
        host_available_bytes=64 * reducer.GIB, controller=deepcopy(basepolicy),
        sessions={sid: state(i) for i, sid in enumerate(blockers)}, host_mappings={})
    calibration = dict(phase_highwater_bytes=high, known_logits_floor_bytes=reducer.VOCAB * 6,
        warm_first_peak_bytes=high, warm_resume_peak_bytes=118_906_368,
        warm_first_resident_bytes=reducer.KV_BYTES, safety_margin_bytes=margin)
    plan = plan_pressure(PressureConfig(), prepared, calibration, 4 * reducer.KV_BYTES)
    raw = dict(schema='r9w-public-pressure-worker/1', configuration=asdict(PressureConfig()), failure=None,
        plan=plan, executions=[], snapshots={'prepared': prepared}, commands=[])
    success = [r for r in report['rows'] if r['label'] != 'target_refused']
    for index, r in enumerate(success):
        params = {k: r['hints'][k] for k in ('generation_projection', 'max_new_tokens', 'do_sample', 'stop_on_eos')}
        request = dict(input_ids=[r['sent_ids']], generation_params=params, execution_phase='llm_prefill',
            model_class='transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM', model_revision=reducer.REVISION)
        raw['executions'].append(dict(index=index, session_id=r['id'], completed=True, began_ns=10 + index * 10,
            ended_ns=19 + index * 10, model_identity=123, memory_peak_bytes=118_906_368 if r['visit'] else high,
            known_logits_floor_bytes=reducer.VOCAB * 6, cache_supplied=bool(r['visit']), request=request,
            request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            projection=deepcopy(r['generation']['projection'])))
    tags = ['ballast_allocated', 'refusal_before', 'refusal_after', 'blockers_parked', 'admitted_after', 'continued', 'ballast_released']
    for index, tag in enumerate(tags):
        s = deepcopy(prepared)
        s.update(monotonic_ns=110 + index * 10, ballast_bytes=plan['ballast_bytes'],
                 allocated=prepared['allocated'] + plan['ballast_bytes'], free=plan['expected_free_bytes'])
        if index >= 2:
            s['sessions'][target] = state(5, length=None, step=1)
            s['controller'].update(rejected=1, cache_reclaim_attempts=1,
                last_sample=dict(phase='llm_prefill', required_bytes=high, free_bytes=s['free'], safety_margin_bytes=margin))
        if index >= 3:
            s['sessions'].update({sid: state(i, swapped=True) for i, sid in enumerate(blockers)})
            s['host_mappings'] = {sid: reducer.KV_BYTES for sid in blockers}
            s['allocated'] -= 4 * reducer.KV_BYTES
        if index >= 4:
            length = 8193 if tag == 'admitted_after' else 8203
            s['sessions'][target] = state(0, length=length, step=3 if length == 8193 else 5)
            s['allocated'] += length * reducer.KV_BYTES_PER_TOKEN
            s['free'] = plan['expected_free_bytes'] + 3 * reducer.KV_BYTES
            s['executor_begins'] = 7 if tag == 'admitted_after' else 8
            s['controller'].update(admitted=31, cache_reclaim_attempts=2,
                last_sample=dict(phase='llm_prefill', required_bytes=high, free_bytes=plan['expected_free_bytes'] + 4 * reducer.KV_BYTES,
                                 safety_margin_bytes=margin))
        if tag == 'ballast_released':
            s.update(sessions={}, host_mappings={}, ballast_bytes=0, allocated=16 * reducer.GIB)
        s['reserved'] = s['allocated'] + reducer.MIB
        s.update(peak_allocated=s['allocated'], peak_reserved=s['reserved'])
        raw['snapshots'][tag] = s
        if tag in ('refusal_before', 'refusal_after', 'blockers_parked', 'admitted_after', 'continued'):
            report['observations'][tag] = {'pressure_observation': deepcopy(s)}
    for index, op in enumerate(('pressure_prepare', 'pressure_allocate', 'pressure_release', 'pressure_release')):
        raw['commands'].append(dict(command={'op': op}, began_ns=index * 10, ended_ns=index * 10 + 1, completed=True))
    metrics = deepcopy(raw['snapshots']['refusal_after']['controller']['last_sample'])
    metrics.update(error_code='RESOURCE_EXHAUSTED', error_reason='physical_hbm_reservation', queue_latency_ms=.2)
    message = (f"RESOURCE_EXHAUSTED: llm_prefill requires {metrics['required_bytes']} bytes plus "
               f"{metrics['safety_margin_bytes']} safety bytes, but only {metrics['free_bytes']} GPU bytes are free")
    decoded = {'target_refused': dict(metrics=metrics, status='error', message=message)}
    if stage == 'pressure_resume':
        tail_tags = [target + ':closed']
        for index in range(4):
            tail_tags += [f'restored_blocker{index}', f'continued_blocker{index}', blockers[index] + ':closed']
        for index, tag in enumerate(tail_tags):
            s = deepcopy(raw['snapshots']['continued'])
            s['monotonic_ns'] = 170 + index * 10
            s['executor_begins'] = 8 if index == 0 else 8 + (index + 1) // 3
            raw['snapshots'][tag] = s
            report['observations'][tag] = {'pressure_observation': deepcopy(s)}
        raw['snapshots']['ballast_released']['monotonic_ns'] = 310
        raw['snapshots']['ballast_released']['executor_begins'] = 12
    return raw, report, decoded


def test_actual_model_workspace_not_copy_demand_positive():
    raw, report, decoded = pressure_fixture()
    result = reducer.pressure_facts(raw, report, decoded)
    assert result['valid'], [k for k, v in result['checks'].items() if not v]
    assert result['pressure_plan']['required_bytes'] == 1_635_910_144
    assert result['pressure_plan']['required_bytes'] != 8 * reducer.KV_BYTES
    assert result['aggregate_live_release_bytes'] == 4 * reducer.KV_BYTES
    assert result['overlap_is_not_a_driver_or_allocator_reuse_gate']


def production_refusal(monkeypatch, offered, required, free):
    """CPU memory model, real controller -> server reply handler -> binary wire.

    Only model execution and CUDA queries are substitutes. Do not construct a
    GPU server, invoke a model, or reproduce the server's error-enrichment code
    in this fixture: the actual protocol handler must add those wire fields.
    """
    from djinn.server.server import DjinnServer
    from djinn.server import gpu_reservation
    from djinn.server.transport.protocol import MessageType
    from djinn.wire import traffic_accounting

    assert not torch.cuda.is_initialized()
    memory, launches, reclaims, observed = {'free': free}, [], [], {}
    monkeypatch.setenv('DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES', str(768 * reducer.MIB))
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'mem_get_info', lambda device=0: (memory['free'], 47_729_344_512))
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'empty_cache', lambda: reclaims.append(True))
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'max_memory_allocated', lambda device=0: 0)
    monkeypatch.setattr(gpu_reservation.torch.cuda, 'max_memory_reserved', lambda device=0: 0)
    monkeypatch.setattr(traffic_accounting, 'traffic_receipts_enabled', lambda: False)
    controller = gpu_reservation.GpuReservationController(safety_margin_bytes=int(2.5 * reducer.GIB))
    controller.observe_workspace('llm_prefill', required)
    server = DjinnServer.__new__(DjinnServer)

    async def execute_without_model(request):
        observed['request'] = request
        try:
            with controller.reservation(phase=request['_execution_phase']):
                launches.append(True)
        except gpu_reservation.GpuReservationRejected as error:
            response = error.response()
            response['metrics']['queue_latency_ms'] = .22649765014648438
            return response
        raise AssertionError('the selected before-release request must be refused')

    server._handle_execute_model = execute_without_model
    request_wire = ModelExecutionSerializer.serialize_execute_request('cpu-only-model-placeholder',
        {'input_ids': torch.tensor([offered['sent_ids']], dtype=torch.int64)}, extra_metadata=offered['hints'])

    class Writer:
        def __init__(self):
            self.parts, self.drains = [], 0
            self.transport = self
            self.limits = (16384, 65536)

        def get_write_buffer_limits(self):
            return self.limits

        def set_write_buffer_limits(self, *, high, low):
            self.limits = (low, high)

        def get_write_buffer_size(self):
            return 0

        def write(self, value):
            self.parts.append(value)

        async def drain(self):
            self.drains += 1

    writer = Writer()

    async def exchange():
        reader = asyncio.StreamReader()
        reader.feed_data(len(request_wire).to_bytes(8, 'big') + request_wire)
        reader.feed_eof()
        return await server._handle_message_type_protocol(reader, writer, MessageType.EXECUTE_MODEL, ('cpu-only', 1))

    assert asyncio.run(exchange()) is False
    framed = b''.join(writer.parts)
    assert framed[0] == MessageType.EXECUTE_MODEL
    # Segmented framing drains before writing, after each part, and after
    # restoring watermarks. Verify the complete wire, not the old write count.
    assert writer.drains == len(writer.parts) + 2
    assert writer.limits == (16384, 65536)
    assert int.from_bytes(framed[1:9], 'big') == len(framed) - 9
    decoded = ModelExecutionSerializer.deserialize_execute_response(framed[9:])
    assert launches == [] and len(reclaims) == 1 and not torch.cuda.is_initialized()
    return dict(decoded=decoded, wire=framed[9:], controller=controller, memory=memory,
                sample=controller.stats()['last_sample'], request=observed['request'])


def test_production_controller_and_server_wire_preserve_request_phase(monkeypatch):
    data = fixture('pressure')
    raw, report, _ = pressure_fixture()
    source = production_refusal(monkeypatch, row(data, 'target_refused'), raw['plan']['required_bytes'],
                                raw['snapshots']['refusal_after']['controller']['last_sample']['free_bytes'])
    sample, metrics, controller = source['sample'], source['decoded'][1], source['controller']
    assert set(sample) == set(reducer.RESERVATION_FIELDS)
    assert set(sample) < set(metrics) and 'queue_latency_ms' in metrics
    assert metrics['error_code'] == 'RESOURCE_EXHAUSTED' and metrics['error_reason'] == 'physical_hbm_reservation'
    assert source['request']['_execution_phase'] == sample['phase'] == metrics['phase'] == 'llm_prefill'
    assert source['request']['_generation_params']['generation_projection'] == reducer.MODE
    assert 'use_generate' not in source['request']['_generation_params']
    assert controller.workspace_bytes('llm_prefill') == controller.workspace_bytes('prefill') == raw['plan']['required_bytes']
    assert 'llm_prefill' not in controller.stats()['workspace_highwater_bytes']
    assert controller.stats()['workspace_highwater_bytes']['prefill'] == raw['plan']['required_bytes']
    rewire(data, 'target_refused', source['decoded'])
    receipt = row(data, 'target_refused')['decoded_responses'][0]
    assert receipt['wire_sha256'] == hashlib.sha256(source['wire']).hexdigest()
    outputs = numerical(data)
    assert outputs['valid'], [k for k, v in outputs['checks'].items() if not v]
    pressure = reducer.pressure_facts(raw, report, outputs['decoded'])
    assert pressure['valid'], [k for k, v in pressure['checks'].items() if not v]
    source['memory']['free'] += 4 * reducer.KV_BYTES
    with controller.reservation(phase='llm_prefill') as accepted:
        assert accepted.phase == 'llm_prefill'
    assert controller.stats()['admitted'] == controller.stats()['rejected'] == 1
    assert controller.stats()['telemetry_errors'] == 0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('change', ['phase', 'error_code', 'error_reason', 'message', 'missing_code', 'missing_reason',
    'required_bytes', 'free_bytes', 'safety_margin_bytes', 'float_required', 'bool_free', 'missing_field'])
def test_production_wire_refusal_mutations_fail_with_rebound_wire(monkeypatch, change):
    data = fixture('pressure')
    raw, report, _ = pressure_fixture()
    source = production_refusal(monkeypatch, row(data, 'target_refused'), raw['plan']['required_bytes'],
                                raw['snapshots']['refusal_after']['controller']['last_sample']['free_bytes'])
    decoded = list(deepcopy(source['decoded']))
    metrics = decoded[1]
    if change == 'phase': metrics['phase'] = 'prefill'
    elif change == 'error_code': metrics['error_code'] = 'SESSION_STATE_LOST'
    elif change == 'error_reason': metrics['error_reason'] = 'gpu_queue_deadline'
    elif change == 'message': decoded[3] += ' changed'
    elif change == 'missing_code': metrics.pop('error_code')
    elif change == 'missing_reason': metrics.pop('error_reason')
    elif change == 'float_required': metrics['required_bytes'] = float(metrics['required_bytes'])
    elif change == 'bool_free': metrics['free_bytes'] = False
    elif change == 'missing_field': metrics.pop('required_bytes')
    else: metrics[change] += 1
    rewire(data, 'target_refused', tuple(decoded))
    outputs = numerical(data)
    assert outputs['checks']['target_refused.actual_wire_binding']
    assert not outputs['checks']['target_refused.actual_typed_preallocation_refusal']
    pressure = reducer.pressure_facts(raw, report, outputs['decoded'])
    assert not pressure['checks']['real_public_admission.refusal_after']


@pytest.mark.parametrize('field', ['required_bytes', 'free_bytes', 'safety_margin_bytes'])
def test_rewritten_consistent_error_cannot_replace_actual_controller_sample(monkeypatch, field):
    from djinn.server.gpu_reservation import GpuReservationRejected
    data = fixture('pressure')
    raw, report, _ = pressure_fixture()
    source = production_refusal(monkeypatch, row(data, 'target_refused'), raw['plan']['required_bytes'],
                                raw['snapshots']['refusal_after']['controller']['last_sample']['free_bytes'])
    decoded = list(deepcopy(source['decoded']))
    decoded[1][field] += 1
    decoded[3] = str(GpuReservationRejected(**{k: decoded[1][k] for k in reducer.RESERVATION_FIELDS}))
    rewire(data, 'target_refused', tuple(decoded))
    outputs = numerical(data)
    assert outputs['checks']['target_refused.actual_wire_binding']
    assert outputs['checks']['target_refused.actual_typed_preallocation_refusal'] is (field != 'safety_margin_bytes')
    # A coherent alternative message is not the captured admission boundary.
    pressure = reducer.pressure_facts(raw, report, outputs['decoded'])
    assert not pressure['checks']['real_public_admission.refusal_after']


@pytest.mark.parametrize('after_tag', ['refusal_after', 'admitted_after'])
@pytest.mark.parametrize('change', ['phase', 'required_bytes', 'free_bytes', 'safety_margin_bytes', 'float_required',
                                   'missing_field', 'extra_field'])
def test_actual_reservation_sample_fields_are_exact(after_tag, change):
    raw, report, decoded = pressure_fixture()
    sample = raw['snapshots'][after_tag]['controller']['last_sample']
    if change == 'phase': sample['phase'] = 'prefill'
    elif change == 'float_required': sample['required_bytes'] = float(sample['required_bytes'])
    elif change == 'missing_field': sample.pop('required_bytes')
    elif change == 'extra_field': sample['queue_latency_ms'] = .2
    elif change == 'free_bytes': sample['free_bytes'] = raw['plan']['threshold_bytes'] if after_tag == 'refusal_after' else 1
    else: sample[change] += 1
    report['observations'][after_tag]['pressure_observation'] = deepcopy(raw['snapshots'][after_tag])
    result = reducer.pressure_facts(raw, report, decoded)
    assert not result['checks']['real_public_admission.' + after_tag]


@pytest.mark.parametrize('change', [None, 'wrong_stage', 'failed_returncode', 'bool_returncode', 'failed_verdict',
    'failure_file', 'changed_sources', 'stale_freeze', 'stale_cpu_copy', 'stale_output_copy', 'missing_cpu_source',
    'duplicate_cpu_source', 'escaping_cpu_source'])
def test_separate_auditor_cpu_lineage_rejects_failed_or_stale_gate(tmp_path, change):
    cpu, out = tmp_path / 'cpu_v4', tmp_path / 'new_audit'
    frozen = {str(reducer.HERE / name): reducer.digest(reducer.HERE / name) for name in ('audit.py', 'test_audit.py')}
    manifests = {}
    for root in (cpu, out):
        root.mkdir()
        rows = []
        for original, sha in frozen.items():
            relative = Path('executed_source') / Path(original).relative_to(reducer.REPO)
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(Path(original).read_bytes())
            rows.append(dict(original=original, file=str(relative), sha256=sha, bytes=destination.stat().st_size))
        manifests[root] = dict(files=rows)
    raw = dict(stage='cpu', passed=True, returncode=0, frozen_sources=deepcopy(frozen))
    source_check = dict(unchanged=True, changed=[])
    if change == 'wrong_stage': raw['stage'] = 'pressure'
    elif change == 'failed_returncode': raw['returncode'] = 1
    elif change == 'bool_returncode': raw['returncode'] = False
    elif change == 'failed_verdict': raw['passed'] = False
    elif change == 'failure_file': reducer.write_json(cpu / 'failure.json', {'error': 'CPU failed'})
    elif change == 'changed_sources': source_check.update(unchanged=False, changed=[str(reducer.HERE / 'audit.py')])
    elif change == 'stale_freeze': raw['frozen_sources'][str(reducer.HERE / 'audit.py')] = '0' * 64
    elif change in ('stale_cpu_copy', 'stale_output_copy'):
        root = cpu if change == 'stale_cpu_copy' else out
        copied = root / manifests[root]['files'][0]['file']
        copied.write_bytes(copied.read_bytes() + b'\n# stale source, resealed below\n')
    elif change == 'missing_cpu_source': manifests[cpu]['files'].pop()
    elif change == 'duplicate_cpu_source': manifests[cpu]['files'].append(deepcopy(manifests[cpu]['files'][0]))
    elif change == 'escaping_cpu_source': manifests[cpu]['files'][0]['file'] = '../outside.py'
    for root in (cpu, out):
        reducer.write_json(root / 'source_manifest.json', manifests[root])
    reducer.write_json(cpu / 'result.json', raw)
    reducer.write_json(cpu / 'source_check.json', source_check)
    reducer.seal(cpu)
    # Even stale source copies have an internally valid capture seal. The
    # lineage checker must compare their actual bytes with the running auditor.
    reducer.verify(cpu)
    result = reducer.auditor_cpu_gate(cpu, out)
    assert result['valid'] is (change is None)
    assert result['path'] == str(cpu.resolve())
    assert result['manifest_sha256'] == reducer.digest(cpu / 'manifest.json')
    assert result['frozen_auditor_sources'] == frozen
    assert 'frozen_sources' not in result  # no replacement acquisition freeze
    if change is None:
        assert all(result['checks'].values())


@pytest.mark.parametrize('change', ['copy_demand', 'lower_highwater', 'lower_margin', 'retune_ballast', 'noop_park',
    'fake_before_forward', 'fake_success', 'wrong_ledger', 'missing_sample', 'recreated_target', 'lost_history_flag',
    'duplicate_blocker_storage', 'repeated_prepare', 'wrong_floor', 'changed_live_cap', 'missing_current_host'])
def test_pressure_requires_real_release_same_policy_and_admission(change):
    raw, report, decoded = pressure_fixture()
    snaps = raw['snapshots']
    if change == 'copy_demand': raw['plan']['required_bytes'] = 8 * reducer.KV_BYTES
    elif change == 'lower_highwater': snaps['blockers_parked']['controller']['workspace_highwater_bytes']['prefill'] = 805_306_368
    elif change == 'lower_margin': snaps['admitted_after']['controller']['safety_margin_bytes'] = 0
    elif change == 'retune_ballast': snaps['blockers_parked']['ballast_bytes'] -= reducer.MIB
    elif change == 'noop_park': snaps['blockers_parked']['allocated'] = snaps['refusal_after']['allocated']
    elif change == 'fake_before_forward': snaps['refusal_after']['executor_begins'] += 1
    elif change == 'fake_success': snaps['admitted_after']['controller']['last_sample']['free_bytes'] = 1
    elif change == 'wrong_ledger': snaps['admitted_after']['controller']['admitted'] -= 1
    elif change == 'missing_sample': snaps['refusal_after']['controller'].pop('last_sample')
    elif change == 'recreated_target': next(v for k, v in snaps['admitted_after']['sessions'].items() if k.endswith('target'))['step_count'] = 2
    elif change == 'lost_history_flag': next(v for k, v in snaps['admitted_after']['sessions'].items() if k.endswith('target'))['had_authoritative_kv'] = False
    elif change == 'duplicate_blocker_storage':
        states = list(snaps['prepared']['sessions'].values())
        states[1]['ranges'] = deepcopy(states[0]['ranges'])
    elif change == 'repeated_prepare': raw['commands'].append(deepcopy(raw['commands'][0]))
    elif change == 'wrong_floor': raw['executions'][0]['known_logits_floor_bytes'] = 1
    elif change == 'changed_live_cap': raw['configuration']['max_live_device_bytes'] = 42 * reducer.GIB
    else: snaps['prepared'].pop('host_available_bytes')
    assert not reducer.pressure_facts(raw, report, decoded)['valid']


def test_cpu_reduction_never_initializes_cuda():
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change', [None, 'active_bar', 'no_stop', 'still_alive'])
def test_known_progress_thread_requires_observed_empty_owner_and_bounded_stop(change):
    raw, public = shutdown_fixture()
    monitor = dict(tqdm_version='4.70.0', actual_type='tqdm._monitor.TMonitor', serving_quiescent=True,
        known_lifecycle=True, bars_before=0, error=None, started_ns=400, completed_ns=420,
        thread_before=dict(ident=123, alive=True), thread_after=dict(ident=123, alive=False),
        stop_requested=True, stop_event_after=True, stop_signal_ns=410)
    if change == 'active_bar': monitor['bars_before'] = 1
    elif change == 'no_stop': monitor['stop_requested'] = False
    elif change == 'still_alive': monitor['thread_after']['alive'] = True
    raw['progress_monitors'] = [monitor]
    assert reducer.shutdown_facts(raw, public)['valid'] is (change is None)


def test_full_stage_keeps_monitor_failure_independent_and_cannot_advance():
    data = lifecycle_fixture()
    shutdown, partial = shutdown_fixture()
    data['report']['observations']['barrier_parked'].update(partial['observations']['barrier_parked'])
    for value in data['report']['observations'].values():
        value.setdefault('resource_gate', {}).setdefault('shutdown', {})['process_staging'] = deepcopy(shutdown['staging_owner']['before_release'])
    receipts = dict(executor_calls=[], forward_calls=[], worker_error=None)
    for index, r in enumerate(data['report']['rows']):
        start = int(r['submitted_at'] * 1e9)
        receipts['executor_calls'].append(dict(session_id=r['id'], started_ns=start,
            ended_ns=start + 1000, success=True, error=None))
        receipts['forward_calls'] += [dict(session_id=r['id'], shape=[1, length], device='cuda:0', monotonic_ns=start + offset)
            for length, offset in [(len(r['sent_ids']), 100), (1, 200)]]
    data['worker_final']['resource_gate'] = deepcopy(receipts)
    status = dict(schema='r9t-bounded-monitor/1', valid_capture=True, failure=None, failures=[], returncode=0,
        final_gpu_census=[], owned_process_cleanup={'after': []}, census_processes_remaining=[],
        bounds=dict(query_timeout=5, host_rss_gib=96, min_available_gib=8), queries=[
            dict(phase=phase, status='ok', error=None, processes=[], started_monotonic_ns=i * 10**9,
                 ended_monotonic_ns=i * 10**9 + 100_000_000, duration_s=.1) for i, phase in enumerate(('preflight', 'final'))])
    events = [dict(event='host_sample', monotonic_ns=0, rss_sum_bytes=0, host_mem_available_bytes=100 * reducer.GIB, processes=[]),
        dict(event='census_ownership', monotonic_ns=1, foreign=[], unresolved=[]), dict(event='driver_exit', monotonic_ns=2, returncode=0),
        dict(event='host_sample', monotonic_ns=3, rss_sum_bytes=0, host_mem_available_bytes=100 * reducer.GIB, processes=[])]
    kwargs = dict(input_record=data['input_record'], worker_final=data['worker_final'], shutdown=shutdown,
        execution_receipts=receipts, monitor_status=status, monitor_events=events,
        child_events=[dict(event='public_client_exit', returncode=0, client_pid=123), dict(event='public_worker_exit', returncode=0, worker_pid=456)],
        exit_record=dict(client=0, worker=0, failure=None, cleanup_errors=[]),
        protocol=dict(schema='r9w-public-resource-protocol/1', stage='small', offered_calls=['s000_v0', 's000_v1']))
    def reduce():
        return reducer.reduce_stage(data['report'], data['tensors'].__getitem__, data['native_reference'], data['native'].__getitem__, data['fp32_scores'], **kwargs)
    good = reduce()
    assert good['qualified'], good
    assert good['selected_next_stage_flags']['allow_fleet']
    status['queries'][1]['status'], status['queries'][1]['error'], status['queries'][1]['processes'] = 'unknown', 'declared census query timeout', None
    status.update(valid_capture=False, failure='census failed', failures=['census failed'])
    failed = reduce()
    assert failed['body_valid'] and not failed['monitor_valid'] and not failed['qualified']
    assert not any(failed['selected_next_stage_flags'].values())


@pytest.mark.parametrize('change', ['missing_capture', 'replacement_owner', 'replacement_tensor', 'different_metadata',
    'changed_declared_size', 'early_release', 'field_not_detached', 'storage_alias', 'weak_wrapper', 'not_in_final_inventory'])
def test_named_staging_release_cannot_be_granted_by_producer_flags(change):
    raw, public = shutdown_fixture()
    owner = raw['staging_owner']
    before, after = owner['before_release'], owner['after_gc']
    if change == 'missing_capture': raw['staging_owner'] = None
    elif change == 'replacement_owner': before['global_vmu_identity'] = 999
    elif change == 'replacement_tensor': before['current_tensor_identity'] = 999
    elif change == 'different_metadata': before['current_tensor']['data_ptr'] += 1
    elif change == 'changed_declared_size': before['current_declared_bytes'] = 1
    elif change == 'early_release':
        owner['released_ns'] = 550
        next(e for e in raw['events'] if e['event'] == 'vmu_staging_released')['monotonic_ns'] = 550
        raw['events'].sort(key=lambda e: e['monotonic_ns'])
    elif change == 'field_not_detached': after.update(field_is_none=False, current_tensor_identity=2002, current_tensor=owner['tensor'])
    elif change == 'storage_alias': after['storage_expired'] = False
    elif change == 'weak_wrapper': after['tensor_weak_alive'] = True
    else: raw['tracked_storages'] = [r for r in raw['tracked_storages'] if r['storage_cdata'] != 999999]
    assert not reducer.staging_facts(raw, public)['valid']


def test_staging_preserved_during_serving_is_independent_from_final_detach():
    raw, public = shutdown_fixture()
    assert reducer.staging_facts(raw, public)['valid']
    # Keep the helper's same_tensor and metadata_matches_capture booleans true.
    public['observations']['barrier_parked']['resource_gate']['shutdown']['process_staging']['current_tensor_identity'] = 999
    assert not reducer.staging_facts(raw, public)['valid']
