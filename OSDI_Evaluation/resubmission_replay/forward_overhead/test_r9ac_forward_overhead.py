"""CPU-only protocol/driver/reducer controls; no saved acquisition is mutated."""
import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.forward_overhead import acquire, protocol as spec, reduce
from OSDI_Evaluation.resubmission_continuation.evidence import digest, seal


def model(instance):
    p = spec.protocol()
    return {'model_id': p['model_id'], 'revision': p['revision'], 'instance': instance,
            'attention': 'eager', 'use_cache': True, 'training': False,
            'parameter_dtypes': ['torch.float16'], 'parameter_devices': ['cuda:0'],
            'buffer_devices': ['cuda:0'], 'requires_grad_values': [True], 'ring_attached': False}


def memory():
    return {'rss_bytes': 100, 'peak_rss_bytes': 200, 'vm_lck_bytes': 0,
            'cuda_allocated_bytes': 1000, 'cuda_reserved_bytes': 2000,
            'cuda_peak_allocated_bytes': 1500, 'cuda_peak_reserved_bytes': 2000}


def movement():
    p = spec.protocol()
    before = {'output.logits': {'shape': p['logits_shape'], 'dtype': 'torch.float16',
                               'device': 'cuda:0', 'bytes': p['logits_bytes']}}
    for i in range(12):
        for k in range(2):
            before[f'output.past_key_values.{i}.{k}'] = {
                'shape': [1,12,128,64], 'dtype': 'torch.float16', 'device': 'cuda:0',
                'bytes': 1*12*128*64*2}
    after = copy.deepcopy(before)
    after['output.logits']['device'] = 'cpu'
    return {'before': before, 'after': after,
            'd2h_output_bytes': {'logits': p['logits_bytes'], 'kv': 0, 'other': 0}}


def fixture_records():
    p = spec.protocol()
    native = {'schema': spec.SCHEMA, 'arm': 'native', 'completed': True,
        'setup': {'start_ns': 1, 'end_ns': 2, 'model': model(101), 'memory': memory()},
        'requests': [], 'djinn_runtime_imported': False,
        'final': {'model': model(101), 'memory': memory(),
                  'request_output_absent': True, 'request_input_absent': True}}
    public = {'schema': spec.SCHEMA, 'arm': 'public', 'completed': True,
        'setup': {'start_ns': 1, 'end_ns': 2, 'fingerprint': 'frozen', 'memory': memory()},
        'requests': [], 'client_visible_gpus': 0, 'client_cuda_initialized': False,
        'final': {'client_memory': memory(), 'client_visible_gpus': 0, 'client_cuda_initialized': False}}
    worker = {'loads': [{'model': model(202)}], 'forwards': [],
        'final': {'sessions': {}, 'kv_sessions': [], 'persistent_entries': {},
                  'models': {'frozen': model(202)}, 'memory': memory()}}
    for arm, data in [('native', native), ('public', public)]:
        for i, phase in enumerate(spec.phases(arm)):
            t = (i+1)*1000
            row = {'ordinal': i, 'phase': phase, 'input_ids': p['input_ids'], 'generated_tokens': 0,
                'logits_shape': p['logits_shape'], 'logits_dtype': 'torch.float16',
                'logits_file': f'{arm}_{i}.pt', 'request_start_ns': t,
                'output_received_ns': t+100, 'close_start_ns': t+110, 'close_end_ns': t+120,
                'close_success': True, 'memory': memory()}
            observed = {'forward_count': 1, 'input_shape': [1,128], 'input_keys': ['input_ids'],
                'model': model(101 if arm == 'native' else 202),
                'forward_event_ms': 1., 'materialize_event_ms': .5,
                'forward_start_ns': t+20, 'forward_end_ns': t+40,
                'materialize_start_ns': t+50, 'materialize_end_ns': t+60,
                'materialization': movement(), 'memory': memory()}
            if arm == 'native':
                row.update(observed, input_issued_ns=t+10,
                    request_tensor_liveness_before_close={f'tensor{i}': True for i in range(26)},
                    request_tensor_liveness_after_close={f'tensor{i}': False for i in range(26)})
            else:
                owner = f'r9ac-forward-{i:02d}'
                metrics = {'session_id': owner, 'timing_breakdown_ms':
                           {k: 1. for k in ['planning', 'placement', 'execution', 'skeletonization', 'cleanup']}}
                row.update(owner=owner, returned_owner=owner, hints=spec.hints(owner),
                    close={'status': 'success', 'session_id': owner}, metrics=metrics,
                    complete_decoded_response={'message_type': 6, 'status': 'success', 'message': None,
                        'metrics': copy.deepcopy(metrics), 'result': {'tensor_file': f'wire_{i}.pt',
                            'shape': p['logits_shape'], 'dtype': 'torch.float16'}})
                observed.update(owner=owner, start_ns=t+5, end_ns=t+95,
                    success=True, generation_params_present=False)
                worker['forwards'].append(observed)
            data['requests'].append(row)
    return native, public, worker


@pytest.fixture(scope='module')
def tensors():
    good = torch.zeros(spec.protocol()['logits_shape'], dtype=torch.float16)
    bad = good.clone()
    bad[0, 0, 100] = 1  # Non-final position: old last-token-only recorder misses it.
    nonfinite = good.clone()
    nonfinite[0, 5, 5] = float('nan')
    return {'good': good, 'bad': bad, 'nan': nonfinite}


def audit(records, tensors):
    def load(path):
        if path.name == 'absent.pt':
            raise FileNotFoundError(path)
        if path.name == 'bad.pt':
            return tensors['bad']
        if path.name == 'nan.pt':
            return tensors['nan']
        if path.name == 'half_sequence.pt':
            return tensors['good'][:, -1:]
        return tensors['good']
    return reduce.audit_records(*records, Path('/native-fixture'), Path('/public-fixture'), tensor_loader=load)


def test_full_fixture_qualifies_with_separate_three_observations(tensors):
    result = audit(fixture_records(), tensors)
    assert result['qualified'], result
    assert len(result['checks']) == 14
    assert result['summaries']['native']['observations'] == result['summaries']['public']['observations'] == 3


MUTATIONS = [
    ('non_final_numeric_mismatch', lambda n,p,w: p['requests'][0].update(logits_file='bad.pt')),
    ('native_repeat_numeric_mismatch', lambda n,p,w: n['requests'][-1].update(logits_file='bad.pt')),
    ('missing_tensor', lambda n,p,w: p['requests'][1].update(logits_file='absent.pt')),
    ('nonfinite_tensor', lambda n,p,w: n['requests'][0].update(logits_file='nan.pt')),
    ('last_token_only', lambda n,p,w: p['requests'][0].update(logits_file='half_sequence.pt')),
    ('wire_output_contradiction', lambda n,p,w: p['requests'][0]['complete_decoded_response']['result'].update(tensor_file='bad.pt')),
    ('wrong_input_ids', lambda n,p,w: p['requests'][0].update(input_ids=[1]*128)),
    ('short_prompt', lambda n,p,w: n['requests'][0].update(input_ids=[1])),
    ('missing_request', lambda n,p,w: p['requests'].pop()),
    ('duplicate_request', lambda n,p,w: p['requests'].append(copy.deepcopy(p['requests'][0]))),
    ('phase_changed', lambda n,p,w: n['requests'][0].update(phase='observation')),
    ('native_extra_forward', lambda n,p,w: n['requests'][0].update(forward_count=2)),
    ('public_extra_forward', lambda n,p,w: w['forwards'][0].update(forward_count=2)),
    ('public_generation', lambda n,p,w: w['forwards'][0].update(generation_params_present=True)),
    ('generated_tokens', lambda n,p,w: p['requests'][0].update(generated_tokens=50)),
    ('generation_hints', lambda n,p,w: p['requests'][0]['hints'].update(use_generate=True)),
    ('wrong_owner', lambda n,p,w: p['requests'][0].update(returned_owner='other')),
    ('close_error', lambda n,p,w: p['requests'][0]['close'].update(status='error')),
    ('close_wrong_ack_owner', lambda n,p,w: p['requests'][0]['close'].update(session_id='other')),
    ('close_missing_ack_owner', lambda n,p,w: p['requests'][0]['close'].pop('session_id')),
    ('worker_wrong_owner', lambda n,p,w: w['forwards'][0].update(owner='other')),
    ('wire_status', lambda n,p,w: p['requests'][0]['complete_decoded_response'].update(status='error')),
    ('wire_type', lambda n,p,w: p['requests'][0]['complete_decoded_response'].update(message_type=255)),
    ('kv_in_response', lambda n,p,w: p['requests'][0]['complete_decoded_response'].update(past_key_values=[])),
    ('dtype_drift', lambda n,p,w: w['forwards'][0]['model'].update(parameter_dtypes=['torch.float32'])),
    ('checkpoint_drift', lambda n,p,w: n['requests'][0]['model'].update(revision='main')),
    ('model_reloaded', lambda n,p,w: w['forwards'][1]['model'].update(instance=303)),
    ('public_setup_fingerprint', lambda n,p,w: p['setup'].update(fingerprint='different')),
    ('public_load_instance', lambda n,p,w: w['loads'][0]['model'].update(instance=303)),
    ('missing_cuda_measurement', lambda n,p,w: w['forwards'][0]['memory'].pop('cuda_allocated_bytes')),
    ('missing_host_measurement', lambda n,p,w: n['requests'][0]['memory'].pop('peak_rss_bytes')),
    ('invalid_event', lambda n,p,w: w['forwards'][0].update(forward_event_ms=float('nan'))),
    ('backward_clock', lambda n,p,w: p['requests'][0].update(output_received_ns=999)),
    ('worker_outside_call', lambda n,p,w: w['forwards'][0].update(end_ns=9999)),
    ('native_tensor_retained', lambda n,p,w: n['requests'][0]['request_tensor_liveness_after_close'].update(tensor0=True)),
    ('worker_kv_retained', lambda n,p,w: w['final']['kv_sessions'].append('r9ac-forward-00')),
    ('worker_session_retained', lambda n,p,w: w['final']['sessions'].update(owner={'state':'active','refs':[],'reference_count':{},'cleanup_in_progress':False})),
    ('worker_persistent_retained', lambda n,p,w: w['final']['persistent_entries'].update(state={'device_tensor_present':True})),
    ('zero_d2h', lambda n,p,w: w['forwards'][0]['materialization']['d2h_output_bytes'].update(logits=0)),
    ('kv_d2h', lambda n,p,w: w['forwards'][0]['materialization']['after']['output.past_key_values.0.0'].update(device='cpu')),
    ('missing_kv_inventory', lambda n,p,w: w['forwards'][0]['materialization']['before'].pop('output.past_key_values.0.0')),
    ('gpu_client', lambda n,p,w: p.update(client_visible_gpus=1)),
    ('native_djinn_import', lambda n,p,w: n.update(djinn_runtime_imported=True)),
]


@pytest.mark.parametrize('name,mutate', MUTATIONS, ids=[x[0] for x in MUTATIONS])
def test_mutations_discriminate(name, mutate, tensors):
    records = fixture_records()
    mutate(*records)
    result = audit(records, tensors)
    assert not result['qualified'], name
    assert any(not check['passed'] for check in result['checks'])


def test_cleaned_tombstone_is_not_a_live_session(tensors):
    records = fixture_records()
    records[2]['final']['sessions']['old'] = {'state':'cleaned','refs':[],'reference_count':{},'cleanup_in_progress':False}
    assert audit(records, tensors)['qualified']


@pytest.mark.parametrize('mutation', ['rename','shape','dtype','bytes'])
def test_exact_kv_inventory_not_just_twenty_four_rows(tensors, mutation):
    records = fixture_records()
    for inventory in ['before','after']:
        values = records[2]['forwards'][0]['materialization'][inventory]
        row = values['output.past_key_values.0.0']
        if mutation == 'rename':
            values['output.past_key_values.12.0'] = values.pop('output.past_key_values.0.0')
        elif mutation == 'shape':
            row['shape'] = [1,12,64,128]
        elif mutation == 'dtype':
            row['dtype'] = 'torch.bfloat16'
        else:
            row['bytes'] += 2
    assert not audit(records, tensors)['qualified']


def test_weakref_observer_detects_real_extra_reference():
    value = torch.tensor([1])
    extra = value
    refs = acquire.weak_tensor_refs({'x': value}, torch)
    value = None
    assert acquire.weak_liveness(refs) == {'output.x': True}
    extra = None
    assert acquire.weak_liveness(refs) == {'output.x': False}


def test_materialization_keeps_kv_and_only_counts_real_cpu_placement():
    value = movement()
    assert acquire.materialization(value['before'], value['after'])['d2h_output_bytes'] == value['d2h_output_bytes']
    wrong = copy.deepcopy(value['after'])
    wrong.pop('output.logits')
    with pytest.raises(ValueError):
        acquire.materialization(value['before'], wrong)


def test_protocol_exact_and_copy_independent(tmp_path):
    p = spec.protocol()
    assert len(p['input_ids']) == 128 and p['logits_bytes'] == 12865792
    assert spec.phases('native') == ['warmup']*2 + ['observation']*3 + ['oracle']*2
    assert spec.phases('public') == ['warmup']*2 + ['observation']*3
    path = tmp_path/'protocol.json'
    path.write_text(json.dumps(p))
    assert spec.load_protocol(path) == p
    p['input_ids'][0] = 123
    assert spec.protocol()['input_ids'][0] == 464
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        spec.load_protocol(path)


def test_dry_run_and_unapproved_launch_create_nothing(tmp_path):
    out = tmp_path/'not-created'
    assert acquire.main(['dry-run','--out',str(out)]) == 0
    assert not out.exists()
    with pytest.raises(RuntimeError):
        acquire.main(['public','--out',str(out)])
    assert not out.exists()


@pytest.mark.parametrize('mutation', ['none','source_drift','source_missing','empty_sources',
    'missing_driver_source','missing_runtime_source','wrong_source_original',
    'guard_foreign','guard_other_output','guard_wrong_driver','worker_profile'])
def test_source_and_guard_provenance(tmp_path, mutation):
    out = tmp_path/'capture'
    out.mkdir()
    source_rows, boundary_rows = [], []
    for relative in reduce.required_source_paths():
        name = 'executed_source/' + relative
        source = out/name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('CPU fixture source: ' + relative + '\n')
        source_hash = digest(source)
        original = str(reduce.REPO/relative)
        source_rows.append({'file':name,'sha256':source_hash,'original':original})
        boundary_rows.append({'file':name,'original':original,
                              'captured_sha256':source_hash,'end_sha256':source_hash})
    values = {
        'protocol.json': spec.protocol(), 'exit.json': {'code':0},
        'source_manifest.json': {'files':source_rows},
        'source_boundary.json': {'rows':boundary_rows},
        'invocation.json': {'role':'public'},
        'ready.json': {'environment':spec.protocol()['worker_environment'],'automatic_idle_detection':False},
    }
    if mutation == 'source_drift':
        values['source_boundary.json']['rows'][0]['end_sha256'] = 'changed'
    elif mutation == 'source_missing':
        values['source_boundary.json']['rows'] = []
    elif mutation == 'empty_sources':
        source_rows.clear()
        boundary_rows.clear()
    elif mutation in {'missing_driver_source','missing_runtime_source'}:
        suffix = '/acquire.py' if mutation == 'missing_driver_source' else '/djinn/server/hybrid_executor.py'
        source_rows[:] = [r for r in source_rows if not r['file'].endswith(suffix)]
        boundary_rows[:] = [r for r in boundary_rows if not r['file'].endswith(suffix)]
    elif mutation == 'wrong_source_original':
        source_rows[0]['original'] = '/tmp/unrelated_source.py'
        boundary_rows[0]['original'] = '/tmp/unrelated_source.py'
    elif mutation == 'worker_profile':
        values['ready.json']['environment']['DJINN_ENABLE_RING_TURNOVER'] = '1'
    for name,value in values.items():
        (out/name).write_text(json.dumps(value))
    seal(out)
    guard = {'returncode':0,'failure':None,'final_gpu_census':[],
             'command':['python','-B',str(acquire.HERE/'acquire.py'),'public','--out',str(out)]}
    if mutation == 'guard_other_output':
        guard['command'][-1] = str(tmp_path/'other')
    elif mutation == 'guard_wrong_driver':
        guard['command'][2] = str(tmp_path/'other_driver.py')
    (tmp_path/'capture.guard.status.json').write_text(json.dumps(guard))
    (tmp_path/'capture.guard.census.jsonl').write_text(json.dumps({'foreign':[123] if mutation == 'guard_foreign' else []})+'\n')
    if mutation == 'none':
        reduce.provenance(out)
    else:
        with pytest.raises(ValueError):
            reduce.provenance(out)


class FakeManager:
    def __init__(self, value, replies, mode='correct'):
        self.value, self.replies, self.mode = value, replies, mode
        self.calls, self.registrations = [], 0

    async def register_model(self, model):
        self.registrations += 1
        return 'fingerprint'

    async def execute_model(self, model, inputs, *, hints, return_metrics):
        self.calls.append((inputs, hints, return_metrics))
        owner = 'wrong' if self.mode == 'wrong_owner' else hints['session_id']
        metrics = {'session_id': owner}
        response = (self.value, metrics, 'success', None)
        self.replies.append((6, response))
        if self.mode == 'duplicate':
            self.replies.append((6, response))
        return self.value, metrics


@pytest.mark.parametrize('mode', ['correct','wrong_owner','duplicate','close_error','wrong_close_owner'])
def test_real_driver_control_flow(tmp_path, monkeypatch, tensors, mode):
    replies, closed, saved = [], [], []
    manager = FakeManager(tensors['good'], replies, mode)
    async def close(owner, *, epoch):
        assert epoch == 1
        closed.append(owner)
        return {'status': 'error' if mode == 'close_error' else 'success',
                'session_id': 'other' if mode == 'wrong_close_owner' else owner}
    monkeypatch.setattr(torch, 'save', lambda value, path: saved.append((list(value.shape),str(path))))
    code = asyncio.run(acquire.drive_client(tmp_path, spec.protocol(), manager=manager,
        model=object(), close_session=close, torch=torch, capture_replies=replies,
        decode_response=lambda value: value))
    result = json.loads((tmp_path/'result.json').read_text())
    assert manager.registrations == 1
    if mode == 'correct':
        assert code == 0 and result['completed']
        assert len(manager.calls) == len(closed) == 5 and len(saved) == 10
        assert len({h['session_id'] for _,h,_ in manager.calls}) == 5
        assert all(set(x)=={'input_ids'} and list(x['input_ids'].shape)==[1,128]
                   and h['use_generate'] is False and h['epoch'] == 1 and ret for x,h,ret in manager.calls)
        assert all(shape == [1,128,50257] for shape,_ in saved)
    else:
        assert code == 2 and not result['completed'] and len(manager.calls) == 1
        if mode == 'wrong_owner':
            assert closed == ['wrong','r9ac-forward-00']


def test_owned_response_uses_completed_receiver_storage():
    from djinn.wire.owned_response import OwnedModelResponse
    value = torch.arange(4)
    metrics = {'session_id': 'owner'}
    response = OwnedModelResponse(value, metrics, 'success', None, 128, None, {})
    decoded, observed, status, message = acquire.decode_received_response(response)
    assert decoded is value and observed is metrics
    assert status == 'success' and message is None
