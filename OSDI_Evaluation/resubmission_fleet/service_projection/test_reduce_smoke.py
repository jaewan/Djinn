"""CPU-only positive and adversarial tests of the independent public reducer."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reduce_smoke as reducer
from r9s_histories import extract_reference
from r9s_oracle import canonical_histories, prepare_histories, reference_contract


@lru_cache(maxsize=1)
def payloads():
    # Real full-vocabulary tensors: mutation tests must inspect their contents,
    # not mock torch.equal/isfinite or substitute producer verdict booleans.
    short = torch.zeros((1, 32, reducer.VOCAB), dtype=torch.float32)
    short[0, :, 11] = 1
    native = {}
    for visit, token in enumerate((7, 9)):
        value = torch.zeros(reducer.VOCAB, dtype=torch.float32)
        value[token] = 1
        native[f'r9r-s000-v{visit}-cached-logits.pt'] = value
    return short, native


def case():
    run_id = '123456abcdef'
    item = {'id': 'r9r-s000', 'prompt_ids': [1, 2] * 4096, 'tool_ids': list(range(20, 28))}
    fixture = {'n': 1, 'context': 8192, 'generated_tokens': 2, 'visits': 2,
               'fixture_role': 'workload', 'rows': [item]}
    reference = {'schema': 'r9s-cached-reference/1', 'fixture': fixture,
                 'fixture_sha256': reducer.identity(fixture), 'rows': [], 'qualified': True}
    for visit, generated in enumerate(([5, 7], [6, 9])):
        prompt = list(item['prompt_ids']) + ([5, 7] + item['tool_ids'] if visit else [])
        reference['rows'].append({'id': item['id'], 'visit': visit, 'prompt_ids': prompt,
            'generated_ids': list(generated), 'repeat_generated_ids': list(generated), 'finite': True,
            'repeat_full_logits_exact': True, 'repeat_prompt_identity': True,
            'repeat_cache_boundary_identity': True,
            'steps': [{'step': step, 'chosen': token, 'cache_length': len(prompt) + step,
                       'logical_prefix_sha256': reducer.identity(prompt + generated[:step])}
                      for step, token in enumerate(generated)],
            'observed_cache_length': len(prompt) + 1,
            'logical_prefix_sha256': reducer.identity(prompt + generated[:1])})
    histories = extract_reference(fixture, reference)
    scores = {'schema': 'r9s-oracle-scores/1', 'limit_nats': .05,
              'histories_sha256': reducer.identity(canonical_histories(histories)),
              'reference': reference_contract(), 'rows': []}
    for history in prepare_histories(histories):
        for index in range(4):
            scores['rows'].append({'id': history['id'], 'visit': index // 2, 'step': index % 2,
                'history_sha256': history['history_sha256'], 'transcript_sha256': history['transcript_sha256'],
                'transcript_length': len(history['transcript_ids']), 'position': history['target_positions'][index],
                'prefix_sha256': history['prefix_sha256s'][index], 'target_id': history['target_ids'][index],
                'logits_shape': [4, reducer.VOCAB], 'logits_dtype': 'float32',
                'all_logits_finite': True, 'vector_sha256': 'a' * 64,
                'max_logit': 0., 'max_token_id': 99, 'selected_logit': -.025, 'regret_nats': .025})
    report = {'schema': 'r9u-public-smoke/1', 'run_id': run_id, 'case': item,
              'case_sha256': reducer.identity(item), 'rows': [], 'observations': {}, 'phases': [],
              'close': {}, 'client_visible_gpus': 0, 'client_cuda_initialized': False,
              'expected_forward_shape': [1, 32, reducer.VOCAB], 'acquisition_complete': True}
    tensors = {}
    short, native = payloads()
    for index, label in enumerate(reducer.CALL_LABELS):
        if label.startswith(('ordinary_v', 'optin_v')):
            kind, arm, visit = 'long', label.split('_v')[0], int(label[-1])
            owner = arm
        elif label.startswith('forward_'):
            kind, arm, visit, owner = 'forward', 'ordinary', 0, label
        else:
            kind, arm = label.split('_')
            visit, owner = 0, label
        sid = f'r9u-{run_id}-{owner}'
        full = list(item['prompt_ids']) if kind == 'long' else list(item['prompt_ids'][:32])
        sent = list(full)
        if kind == 'long' and visit:
            full += [5, 7] + item['tool_ids']
            sent = [7] + item['tool_ids']
        hints = {'session_id': sid, 'execution_phase': 'llm_prefill'}
        generation = None
        if kind != 'forward':
            generated = ([5, 7] if not visit else [6, 9]) if kind == 'long' else [11]
            requested = 1 if kind == 'g1' else 2
            hints.update(use_generate=True, max_new_tokens=requested, do_sample=False,
                         stop_on_eos=kind == 'eos', generation_response=True)
            generation = {'contract': 'generation/1', 'generated_ids': generated,
                'generated_token_count': len(generated), 'requested_new_tokens': requested,
                'pending_suffix': generated[-1:], 'cached_generated_tokens': len(generated) - 1,
                'stop_on_eos': kind == 'eos', 'stop_reason': 'eos' if kind == 'eos' else 'max_new_tokens',
                'eos_position': 0 if kind == 'eos' else None,
                'eos_index_convention': 'zero_based_generated_token', 'eos_token_ids': [11] if kind == 'eos' else []}
            if kind == 'eos':
                hints['eos_token_id'] = 11
            if arm == 'optin':
                hints['generation_projection'] = reducer.MODE
                generation['projection'] = {'schema': 'generation-projection/1', 'mode': reducer.MODE,
                    'enabled': True, 'head_calls': 2 if kind == 'long' else 1, 'full_projection_calls': 1,
                    'final_projection_calls': 1 if kind == 'long' else 0,
                    'input_positions': len(sent) + 1 if kind == 'long' else len(sent),
                    'projected_positions': 2 if kind == 'long' else len(sent),
                    'first_full_reason': None if kind == 'long' else
                        'G1 returns full input-position logits' if kind == 'g1' else
                        'EOS stopping can return full input-position logits at G1'}
        metrics = {'generation': generation} if generation is not None else {}
        value = native[f'r9r-s000-v{visit}-cached-logits.pt'].reshape(1, 1, -1) if kind == 'long' else short
        start = (10 if arm == 'ordinary' else 30) + 9 * visit if kind == 'long' else 100 + index * 10
        returned_name, decoded_name = label + '-returned.pt', f'{label}-decoded-{index:02d}.pt'
        row = {'label': label, 'id': sid, 'kind': kind, 'arm': arm, 'visit': visit,
               'sent_ids': sent, 'full_prompt_ids': full, 'hints': hints, 'attempted': True,
               'response_received': True, 'submitted_at': start, 'response_at': start + 1,
               'ended_at': start + 1.1, 'metrics': metrics, 'generation': generation,
               'generated_ids': generation['generated_ids'] if generation else None,
               'returned_tensor': returned_name, 'result_shape': list(value.shape), 'result_dtype': str(value.dtype),
               'kv_scan_complete': True, 'kv_hits': [], 'decoded_responses': [
                   {'label': label, 'file': decoded_name, 'wire_bytes': 100, 'wire_sha256': 'b' * 64,
                    'status': 'success', 'message': None, 'kv_scan_complete': True, 'kv_hits': []}]}
        report['rows'].append(row)
        tensors[returned_name] = value
        tensors[decoded_name] = (value, metrics, 'success', None)
    observations = report['observations']

    def observed(sid, length, time, parked=False):
        return {'sessions': {sid: {'cache_len': None if parked else length,
                    'device_bytes': 0 if parked else length * reducer.KV_BYTES_PER_TOKEN,
                    'kv_resident': not parked, 'is_swapped': parked}},
                'host_mappings': {sid: length * reducer.KV_BYTES_PER_TOKEN} if parked else {},
                'cuda_allocated': 16_000_000_000 + (0 if parked else length * reducer.KV_BYTES_PER_TOKEN), 't': time}

    observations['before'] = {'sessions': {}, 'host_mappings': {}, 't': 1}
    observations['final'] = {'sessions': {}, 'host_mappings': {}, 't': 220}
    for row in report['rows']:
        sid, kind = row['id'], row['kind']
        if sid in report['close']:
            continue
        report['close'][sid] = {'status': 'success', 'session_id': sid}
        start = row['submitted_at']
        if kind == 'long':
            observations[sid + ':first'] = observed(sid, 8193, start + 2)
            observations[sid + ':parked'] = observed(sid, 8193, start + 5, True)
            observations[sid + ':restored'] = observed(sid, 8193, start + 8)
            observations[sid + ':continued'] = observed(sid, 8203, start + 11)
            for phase, offset in (('IO_WAIT', 3), ('COMPUTE', 6)):
                report['phases'].append({'id': sid, 'phase': phase, 'ack': True,
                                        'started_at': start + offset, 'ended_at': start + offset + 1})
            end = start + 12
        else:
            observations[sid + (':forward' if kind == 'forward' else ':generated')] = observed(sid, 32, start + 2)
            end = start + 3
        observations[sid + ':closed'] = {'sessions': {}, 'host_mappings': {}, 't': end}
    worker = {'sessions': {}, 'host_mappings': {}, 't': 230, 'executions': [
        {'id': r['id'], 'dtype': 'torch.float16', 'revision': reducer.REVISION, 'attention': 'sdpa',
         'success': True, 'started': r['submitted_at'], 'ended': r['response_at']} for r in report['rows']]}
    monitor = {'valid_capture': True, 'failure': None, 'failures': [], 'returncode': 0,
               'queries': [{'phase': phase, 'status': 'ok', 'error': None, 'processes': [], 'duration_s': .01}
                           for phase in ('preflight', 'final')], 'final_gpu_census': [],
               'owned_process_cleanup': {'after': []}, 'census_processes_remaining': [],
               'bounds': {'query_timeout': 5}}
    return {'report': report, 'tensors': tensors, 'reference': reference, 'native': dict(native), 'scores': scores,
            'monitor_status': monitor, 'worker_final': worker,
            'exit_record': {'client': 0, 'worker': 0, 'failure': None, 'cleanup_errors': []},
            'input_record': {'run_id': run_id, 'case': item, 'reference_fixture_sha256': reducer.identity(fixture),
                             'model': reducer.MODEL, 'revision': reducer.REVISION},
            'protocol': {'schema': 'r9u-public-smoke-protocol/1', 'offered_calls': list(reducer.CALL_LABELS),
                         'projection_mode': reducer.MODE}}


def reduce(data):
    return reducer.reduce_smoke(data['report'], data['tensors'].__getitem__, data['reference'],
        data['native'].__getitem__, data['scores'], **{key: data[key] for key in
        ('monitor_status', 'exit_record', 'input_record', 'protocol', 'worker_final')})


def row(data, label):
    return next(r for r in data['report']['rows'] if r['label'] == label)


def replace_payload(data, label, value):
    target = row(data, label)
    data['tensors'][target['returned_tensor']] = value
    filename = target['decoded_responses'][0]['file']
    old = data['tensors'][filename]
    data['tensors'][filename] = (value, *old[1:])


def test_all_ten_real_payloads_pass_without_source_or_scope_overclaim():
    data = case()
    before = deepcopy(data['report'])
    result = reduce(data)
    assert result['qualified'], result['errors']
    assert result['output_contract_valid'] and result['lifecycle_valid'] and result['monitor_valid']
    assert result['observed_calls'] == 10 and len(result['numerical']) == 8
    assert result['source_gate']['qualified']
    assert result['source_manifests_verified'] is False  # Only the CLI can bind sealed filesystem sources.
    assert len(result['parking']) == 2
    assert all(p['aggregate_live_drop_bytes'] == 469_819_392 and not p['driver_reuse_proven'] for p in result['parking'])
    assert data['report'] == before


@pytest.mark.parametrize('mutate', [
    lambda d: d['report']['rows'].pop(),
    lambda d: d['report']['rows'].__setitem__(1, deepcopy(d['report']['rows'][0])),
    lambda d: row(d, 'optin_v0')['generation']['generated_ids'].__setitem__(0, 99),
    lambda d: row(d, 'optin_v0')['generation'].update(pending_suffix=[]),
    lambda d: row(d, 'optin_v0')['generation'].update(pending_suffix=[7, 7]),
    lambda d: row(d, 'optin_v1')['sent_ids'].pop(0),
    lambda d: row(d, 'optin_v1')['sent_ids'].insert(0, 7),
    lambda d: row(d, 'optin_v1')['full_prompt_ids'].__setitem__(-9, 99),
    lambda d: row(d, 'optin_v0')['hints'].pop('generation_projection'),
    lambda d: row(d, 'optin_v0')['generation'].pop('projection'),
    lambda d: row(d, 'ordinary_v0')['generation'].update(projection={'enabled': True}),
    lambda d: row(d, 'optin_v0')['generation']['projection'].update(final_projection_calls=0),
    lambda d: row(d, 'g1_optin')['generation']['projection'].update(projected_positions=1),
    lambda d: row(d, 'eos_optin')['generation'].update(stop_reason='max_new_tokens'),
    lambda d: row(d, 'eos_optin')['generation'].update(eos_position=1),
    lambda d: row(d, 'eos_optin')['hints'].update(eos_token_id=12),
    lambda d: row(d, 'forward_0')['hints'].update(use_generate=True),
    lambda d: row(d, 'forward_1')['metrics'].update(generation_projection={'enabled': True}),
    lambda d: row(d, 'forward_0').update(submitted_at=0),
    lambda d: row(d, 'ordinary_v0')['decoded_responses'].clear(),
    lambda d: row(d, 'optin_v0')['metrics'].update(nested={'past_key_values': torch.tensor([1])}),
    lambda d: row(d, 'optin_v0').update(result_shape=[1, 1, reducer.VOCAB - 1]),
    lambda d: d['report'].update(failure='failure after all ten responses'),
], ids=['missing-call', 'duplicate-visit', 'wrong-token', 'missing-pending', 'duplicated-pending',
        'omitted-input-pending', 'duplicated-input-pending', 'wrong-own-prefix', 'optin-never-sent',
        'optin-never-arrived', 'default-projection-added', 'projection-no-op', 'g1-shape-bypass-missed',
        'eos-cap-not-stop', 'eos-not-first', 'eos-wrong-forced-token', 'forward-not-ordinary',
        'forward-option-leaked', 'forward-before-optin', 'missing-decoder', 'actual-decoded-kv',
        'wrong-shape-metadata', 'post-response-failure'])
def test_output_mutations_are_not_laundered_by_success_flags(mutate):
    data = case()
    mutate(data)
    result = reduce(data)
    assert result['qualified'] is False
    assert result['output_contract_valid'] is False


@pytest.mark.parametrize('mutation', ['nan', 'wrong-shape', 'empty', 'different-nonargmax', 'decoder-differs'])
def test_actual_tensor_contents_not_argmax_or_metadata_alone(mutation):
    data = case()
    label = 'g1_optin'
    value = data['tensors'][row(data, label)['returned_tensor']].clone()
    if mutation == 'nan':
        value[0, 0, 0] = float('nan')
    elif mutation == 'wrong-shape':
        value = value[:, -1:, :]
    elif mutation == 'empty':
        value = value[:, :0, :]
    else:
        value[0, 0, 0] = .125  # Last-position argmax and generated IDs remain unchanged.
    if mutation == 'decoder-differs':
        data['tensors'][row(data, label)['returned_tensor']] = value
    else:
        replace_payload(data, label, value)
    result = reduce(data)
    assert not result['qualified'] and not result['output_contract_valid']


@pytest.mark.parametrize('mutation', ['no-op-park', 'no-drop', 'short-drop', 'missing-allocator',
                                     'missing-close', 'retained-after-close', 'no-restore', 'wrong-cache-length'])
def test_phase_and_close_acknowledgements_cannot_substitute_for_observations(mutation):
    data = case()
    sid = row(data, 'optin_v0')['id']
    observations = data['report']['observations']
    first, parked = observations[sid + ':first'], observations[sid + ':parked']
    if mutation == 'no-op-park':
        parked.update(sessions=deepcopy(first['sessions']), host_mappings={})
    elif mutation == 'no-drop':
        parked['cuda_allocated'] = first['cuda_allocated']
    elif mutation == 'short-drop':
        parked['cuda_allocated'] += 1
    elif mutation == 'missing-allocator':
        parked.pop('cuda_allocated')
    elif mutation == 'missing-close':
        data['report']['close'].pop(sid)
    elif mutation == 'retained-after-close':
        observations[sid + ':closed']['host_mappings'] = {sid: 469_819_392}
    elif mutation == 'no-restore':
        observations[sid + ':restored']['host_mappings'] = {sid: 469_819_392}
    else:
        observations[sid + ':continued']['sessions'][sid]['cache_len'] = 8202
    result = reduce(data)
    assert not result['qualified'] and not result['lifecycle_valid']
    assert result['output_contract_valid']


def test_failed_monitor_remains_failed_despite_driver_zero_and_valid_outputs():
    data = case()
    data['monitor_status'].update(valid_capture=False, failure='final census timed out',
                                  failures=['final census timed out'], final_gpu_census=None)
    data['monitor_status']['queries'][-1].update(status='timeout', duration_s=5.01, processes=None)
    result = reduce(data)
    assert result['output_contract_valid'] and result['lifecycle_valid'] and result['process_exit_valid']
    assert not result['qualified'] and not result['monitor_valid']
    assert result['monitor_status']['failure'] == 'final census timed out'


@pytest.mark.parametrize('mutation', ['wrong-prefix', 'wrong-token', 'over-threshold', 'missing-score'])
def test_native_fp32_witnesses_bound_to_actual_prefix_and_each_token(mutation):
    data = case()
    score = data['scores']['rows'][0]
    if mutation == 'wrong-prefix':
        score['prefix_sha256'] = 'c' * 64
    elif mutation == 'wrong-token':
        score['target_id'] = 99
    elif mutation == 'over-threshold':
        score.update(selected_logit=-.050001, regret_nats=.050001)
    else:
        data['scores']['rows'].pop(0)
    result = reduce(data)
    assert not result['qualified'] and not result['output_contract_valid']
    assert not result['checks']['ordinary_v0.fp32_actual_prefix_token_0']


def test_independent_native_full_vector_changes_fail_with_same_ids():
    data = case()
    value = data['native']['r9r-s000-v0-cached-logits.pt'].clone()
    value[0] += .125
    data['native']['r9r-s000-v0-cached-logits.pt'] = value
    result = reduce(data)
    assert not result['qualified']
    assert not result['checks']['optin_v0.entire_independent_native_vector']
    assert result['checks']['optin_v0.independent_native_tokens_and_prefix']
