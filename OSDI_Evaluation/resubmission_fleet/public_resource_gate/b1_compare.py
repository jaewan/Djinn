"""Independent reader for B1 capability/phase contrasts; never infers timing."""
from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_contract as spec
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_incumbent as incumbent
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import audit as public_audit
from OSDI_Evaluation.resubmission_fleet.resource_lifecycle.audit import monitor_facts, _freeze_bound
from fleet_common import capture, digest, seal, verify, write_json
from r9s_histories import extract_reference
from r9s_oracle import reduce_scores


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def child_file(root, name):
    spec.require(type(name) is str and Path(name).name == name, 'unsafe/missing artifact name')
    return root / name


def decode_vector(payload, vocab=spec.VOCAB):
    spec.require(type(payload) is bytes and len(payload) == 4 * vocab, 'wrong complete vocabulary byte count')
    value = array('f')
    value.frombytes(payload)
    if sys.byteorder != 'little':
        value.byteswap()
    spec.require(len(value) == vocab and all(math.isfinite(x) for x in value), 'nonfinite/malformed full vector')
    return value


def numerical_witnesses(rows, scores):
    """Reuse a score only at the exact actual causal prefix and selected token."""
    book = defaultdict(list)
    for row in scores['rows']:
        book[(row['prefix_sha256'], row['target_id'])].append(row)
    values = []
    for row in rows:
        if row.get('refused'):
            continue
        for step, token in enumerate(row['generated_ids']):
            key = spec.identity(row['full_prompt_ids'] + row['generated_ids'][:step]), token
            witnesses = book.get(key, [])
            regrets = [w['max_logit'] - w['selected_logit'] for w in witnesses]
            finite = bool(regrets) and all(type(x) in (int, float) and math.isfinite(x) and
                -.000001 <= x <= .05 and w.get('all_logits_finite') is True
                for x, w in zip(regrets, witnesses))
            values.append({'id': row['id'], 'step': step, 'prefix_sha256': key[0],
                'target_id': token, 'covered': bool(witnesses), 'qualified': finite,
                'regret_nats': max(regrets) if regrets else None})
    return {'qualified': bool(values) and all(v['qualified'] for v in values),
            'all_actual_tokens_covered': bool(values) and all(v['covered'] for v in values),
            'witnesses': values, 'limit_nats': .05}


def histories(rows, case):
    indexed = {(r['owner'], r['visit']): r for r in rows if not r.get('refused')}
    result = []
    for name in spec.HISTORY_NAMES:
        if all((name, visit) in indexed for visit in (0, 1)):
            result.append({'id': 'b1:' + name, 'prompt_ids': list(case['prompt_ids']),
                'tool_ids': list(case['tool_ids']), 'first_ids': indexed[name, 0]['generated_ids'],
                'second_ids': indexed[name, 1]['generated_ids']})
    return result


def incumbent_body(root, fixture, condition):
    report = read(root / 'client_report.json')
    ready = read(root / 'ready.json')
    events = lines(root / 'events.jsonl')
    case = fixture['rows'][0]
    spec.require(report.get('schema') == 'b1-incumbent-comparison/1' and
        report.get('arm') == 'incumbent_apc' and report.get('condition') == condition and
        report.get('fixture') == fixture and report.get('fixture_sha256') == spec.identity(fixture) and
        report.get('contract_sha256') == spec.identity(spec.contract(fixture)), 'wrong baseline contract')
    spec.require(report.get('completed') is True and report.get('shutdown_ack') is True and
        not report.get('failure') and not report.get('shutdown_error'), 'baseline did not finish')
    spec.require(report.get('client_visible_gpus') == 0 and report.get('client_cuda_initialized') is False,
                 'baseline client not independently CPU-only')
    spec.require(report['server_info'] == ready and ready['config'] == incumbent.engine_config() and
        ready['connector'] == 'none' and ready['dtype'] == 'float16' and
        ready['resolved']['enforce_eager'] is False and ready['resolved']['kv_connector'] is None and
        ready['resolved']['max_num_seqs'] == 80 and ready['resolved']['max_num_batched_tokens'] == 8192 and
        ready['adapter']['enable_prefix_caching'] is True and
        ready['adapter']['sampling'] == incumbent.sampling_kwargs() and
        ready['adapter']['kv_cache_memory_bytes'] == spec.KV_CACHE_BYTES and
        ready['adapter']['logprobs_mode'] == 'raw_logits', 'capable engine configuration differs')
    spec.require(report['batches'] == spec.expected_batches(), 'ready request batches were changed')
    compilation = ready['resolved'].get('compilation_config', '')
    spec.require('CompilationMode.VLLM_COMPILE: 3' in compilation and
        'CUDAGraphMode.FULL_AND_PIECEWISE' in compilation, 'normal baseline compilation/graphs not observed')
    rows = report['rows']
    spec.require([r['id'] for r in rows] == sum(spec.expected_batches(), []), 'offered baseline inventory differs')
    offered = [e for e in events if e['kind'] == 'b1_batch_offered']
    completed = [e for e in events if e['kind'] == 'b1_batch_complete']
    spec.require([[r['id'] for r in e['rows']] for e in offered] == spec.expected_batches() and
        [e['ids'] for e in completed] == spec.expected_batches(), 'durable ready/completion journal differs')
    engine_rows = [r for e in events if e['kind'] == 'b1_engine_outputs' for r in e['rows']]
    spec.require(len(engine_rows) == len(rows), 'engine endpoint journal incomplete')
    engine_ids, first = set(), {}
    for row, worker in zip(rows, engine_rows, strict=True):
        spec.require(all(row.get(k) == v for k, v in worker.items()), 'client differs from engine output journal')
        owner, visit = row['owner'], row['visit']
        spec.require(type(row.get('generated_ids')) is list and len(row['generated_ids']) == 2 and
            all(type(token) is int and 0 <= token < spec.VOCAB for token in row['generated_ids']),
            'actual baseline output violates the fixed G2 token contract')
        expected = case['prompt_ids'] + (first[owner] + case['tool_ids'] if visit else [])
        spec.require(all(row.get(k) == expected for k in ('full_prompt_ids', 'submitted_prompt_ids', 'prompt_ids')),
                     'actual baseline continuation differs from its earlier output')
        spec.require(row['finished'] is True and row['finish_reason'] == 'length' and
            row['completion_index'] == 0 and row['engine_request_id'] not in engine_ids,
            'duplicate/unfinished actual engine request')
        engine_ids.add(row['engine_request_id'])
        payload = child_file(root, row['cpu_logits_file']).read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        value = decode_vector(payload)
        spec.require(sha == row['cpu_logits_sha256'] == row['cpu_received_sha256'] and
            row['cpu_logits_shape'] == [1, 1, spec.VOCAB] and row['cpu_logits_dtype'] == 'float32' and
            row['cpu_logits_byteorder'] == 'little' and
            max(range(spec.VOCAB), key=value.__getitem__) == row['generated_ids'][-1] and
            row['step_argmax_ids'] == row['generated_ids'], 'full CPU vocabulary endpoint differs')
        if not visit:
            first[owner] = list(row['generated_ids'])
    spec.require(all(type(r['num_cached_tokens']) is int and 0 <= r['num_cached_tokens'] <= len(r['full_prompt_ids'])
                     for r in rows) and any(r['num_cached_tokens'] > 0 for r in rows),
                 'configured prefix caching did not demonstrate actual reuse')
    expected_bytes = spec.BALLAST_BYTES if condition == 'pressure' else 0
    commands = [e for e in events if e['kind'] == 'b1_ballast_command']
    spec.require([r['operation'] for r in commands] == ['b1_ballast', 'b1_release'], 'ballast command inventory differs')
    observations = report['observations']
    resource = []
    for name in ('before_b', 'after_a', 'after_release'):
        observation = observations[name]['resource_observation']
        spec.require(observation['unfinished_requests'] == 0, 'boundary retained unfinished requests')
        worker = observation['workers'][0]
        spec.require(worker['ballast_bytes'] == (0 if name == 'after_release' else expected_bytes) and
            worker['peak_allocated_bytes'] <= spec.MAX_GPU_BYTES, 'baseline changed pressure/cap')
        resource.append(worker)
    # The pressure is installed after A.first, before B, and released after
    # every offered A.second completed. No engine cache reset is permitted.
    spec.require(completed[2]['monotonic_ns'] < commands[0]['monotonic_ns'] < offered[3]['monotonic_ns'] and
        completed[-1]['monotonic_ns'] < commands[1]['monotonic_ns'], 'pressure interval does not enclose useful work')
    released = [e['owner'] for e in events if e['kind'] == 'b1_history_released']
    spec.require(released == ['warm', 'b', 'a0', 'a1', 'a2', 'a3'], 'request-boundary release order differs')
    cleanup = read(root / 'worker_cleanup.json')
    spec.require(cleanup['valid'] is True and cleanup['engine_shutdown'] is True and
        cleanup['unfinished_before_shutdown'] == 0 and all(
            r['exitcode'] == 0 and r['alive'] is False for r in cleanup['engine_after']), 'engine cleanup failed')
    spec.require(read(root / 'exit.json') == {'client': 0, 'worker': 0}, 'baseline direct process exit failed')
    return rows, {'valid': True, 'resource_observations': resource, 'cleanup': cleanup,
        'prefix_cache_hits': [r['num_cached_tokens'] for r in rows],
        'baseline_release': 'Natural completed request boundaries; live APC entries remain legal'}


def public_shutdown_checks(shutdown, report, arm):
    """Recompute general custody and the selected arm's exact copy journal."""
    spec.require(shutdown.get('copy_inventory') == spec.public_shutdown_copy_inventory(arm),
                 'shutdown copy inventory differs from prospective arm')
    checks = public_audit.shutdown_facts(shutdown, report)['checks']
    scoped = {'exact_actual_dma_call_inventory', 'all_real_dma_completion_events_observed',
        'copy_events_bound_to_actual_receipts', 'simultaneous_real_host_image_ownership',
        'actual_pinned_reserved_footprint', 'barrier_storage_ids_were_watched_until_expiry'}
    spec.require(all(value for key, value in checks.items() if key not in scoped),
                 'general physical shutdown evidence failed')
    copies = shutdown['copies']
    wanted = ([(direction, f'r9w-{report["run_id"]}-a{i}')
        for direction in ('allocate_and_swap', 'restore_and_copy') for i in range(4)]
        if arm == 'djinn_phase' else [])
    spec.require([(r['direction'], r['session_id']) for r in copies] == wanted and
        [r['index'] for r in copies] == list(range(len(wanted))) and
        all(r['success'] is True and r['event_recorded'] is True and r['event_ready_after_fence'] is True and
            not r.get('error') and public_audit._ordered(r.get('started_ns'), r.get('returned_ns')) and
            (r['direction'] != 'allocate_and_swap' or
             type(r.get('logical_bytes')) is int and r['logical_bytes'] == public_audit.KV_BYTES) for r in copies),
        'actual park/restore DMA inventory failed')
    events = shutdown['events']
    journal = [event for event in events if event['event'] in ('copy_begin', 'copy_return')]
    spec.require(len(journal) == 2 * len(wanted), 'copy journal differs from selected inventory')
    fence = next(event['monotonic_ns'] for event in events if event['event'] == 'fence_begin')
    for row in copies:
        begin = [event for event in journal if event['event'] == 'copy_begin' and event.get('index') == row['index']]
        end = [event for event in journal if event['event'] == 'copy_return' and event.get('index') == row['index']]
        spec.require(len(begin) == len(end) == 1 and
            (begin[0].get('direction'), begin[0].get('session_id')) == (row['direction'], row['session_id']) and
            end[0].get('success') is True and public_audit._ordered(row['started_ns'], begin[0].get('monotonic_ns'),
                row['returned_ns'], end[0].get('monotonic_ns'), fence),
            'copy completion journal is not bound to actual receipt')
    return checks


def public_body(root, fixture, arm, condition):
    import torch
    report = read(root / 'client_report.json')
    inputs = read(root / 'input.json')
    spec.require(report.get('comparison_schema') == 'b1-public-comparison/1' and
        report.get('comparison_arm') == arm and report.get('comparison_condition') == condition and
        inputs['cases'] == fixture['rows'] and inputs['reference_fixture_sha256'] == spec.identity(fixture),
        'wrong public comparison contract/input')
    spec.require(report.get('acquisition_complete') is True and not report.get('failure') and
        not report.get('cleanup_errors'), 'public acquisition did not finish')
    spec.require(report.get('client_visible_gpus') == 0 and report.get('client_cuda_initialized') is False,
                 'public client not CPU-only')
    rows, first, refused = [], {}, []
    case = fixture['rows'][0]
    for original in report['rows']:
        owner, raw_visit = original['label'].rsplit('_v', 1)
        visit = int(raw_visit)
        spec.require(owner in spec.HISTORY_NAMES and visit in (0, 1), 'unknown offered public call')
        row = dict(original, owner=owner, visit=visit, id=owner + f'.v{visit}')
        expected = case['prompt_ids'] + (first[owner] + case['tool_ids'] if visit else [])
        sent = first[owner][-1:] + case['tool_ids'] if visit else case['prompt_ids']
        spec.require(row['full_prompt_ids'] == expected and row['sent_ids'] == sent, 'public actual continuation mismatch')
        wanted_sid = f'r9w-{report["run_id"]}-{owner}'
        hints = row['hints']
        spec.require(original['id'] == wanted_sid and hints.get('session_id') == wanted_sid and
            hints.get('use_generate') is True and hints.get('generation_projection') == 'qwen2_last_position_v1' and
            hints.get('max_new_tokens') == 2 and hints.get('do_sample') is False and
            hints.get('stop_on_eos') is False, 'actual public hints/session changed')
        receipts = row['decoded_responses']
        spec.require(len(receipts) == 1, 'missing/extra owning decoded response')
        receipt = receipts[0]
        decoded = torch.load(child_file(root, receipt['file']), weights_only=True, map_location='cpu')
        spec.require(public_audit._wire_matches(decoded, receipt, owning=True), 'actual received public frame does not bind decoded output')
        spec.require(not public_audit._kv_paths(decoded), 'public endpoint returned forbidden private KV')
        if decoded[2] == 'error':
            spec.require((owner == 'b' or visit == 1 and owner.startswith('a')) and decoded[0] is None and
                public_audit._physical_refusal(decoded[1], decoded[3]) and not row.get('response_received'),
                'failure is not the allowed typed physical-resource refusal')
            row['refused'] = True
            refused.append({'owner': owner, 'visit': visit, 'label': original['label']})
        else:
            value = torch.load(child_file(root, row['returned_tensor']), weights_only=True, map_location='cpu')
            generation = decoded[1]['generation']
            spec.require(decoded[2] == 'success' and row.get('response_received') is True and
                not row.get('error') and value.dtype == torch.float32 and list(value.shape) == [1, 1, spec.VOCAB] and
                bool(torch.isfinite(value).all()) and torch.equal(value, decoded[0]) and
                generation == row['generation'] == row['metrics']['generation'], 'invalid actual full public endpoint')
            spec.require(decoded[1].get('session_id') == wanted_sid, 'decoded result belongs to a different public session')
            ids = generation['generated_ids']
            spec.require(public_audit._tokens(ids, 2) and ids == row['generated_ids'] and generation['contract'] == 'generation/1' and
                generation['cached_generated_tokens'] == 1 and generation['pending_suffix'] == ids[-1:] and
                generation['requested_new_tokens'] == generation['generated_token_count'] == 2 and
                all(type(generation.get(k)) is int for k in ('cached_generated_tokens', 'requested_new_tokens', 'generated_token_count')) and
                generation['stop_reason'] == 'max_new_tokens' and generation['stop_on_eos'] is False and
                int(value.argmax()) == ids[-1] and public_audit._projection(generation, 'long', True, len(sent)),
                'public generation boundary/projection differs')
            if not visit:
                first[owner] = ids
        rows.append(row)
    expected_ids = sum(spec.expected_batches(), [])
    if {'owner': 'b', 'visit': 0, 'label': 'b_v0'} in refused:
        expected_ids.remove('b.v1')
    spec.require([r['id'] for r in rows] == expected_ids and report['offered_work'] == expected_ids and
        report['blocked'] == refused, 'missing/extra/reordered public offered outcomes')
    closed = report['close']
    sid = lambda name: f'r9w-{report["run_id"]}-{name}'
    spec.require(set(closed) == {sid(name) for name in spec.HISTORY_NAMES} and
        all(r['status'] == 'success' for r in closed.values()), 'public owners not all closed')
    final = read(root / 'worker_final.json')
    spec.require(final['sessions'] == {} and final['host_mappings'] == {}, 'private owner remains after cohort')
    phases = report['phases']
    expected_phases = [(sid(f'a{i}'), 'IO_WAIT') for i in range(4)] + [(sid(f'a{i}'), 'COMPUTE') for i in range(4)]
    spec.require([(r['id'], r['phase']) for r in phases] == (expected_phases if arm == 'djinn_phase' else []) and
                 all(r['ack'] is True for r in phases), 'selected public phase policy differs')
    pressure = read(root / 'pressure_worker.json')
    snapshots = pressure['snapshots']
    expected_bytes = spec.BALLAST_BYTES if condition == 'pressure' else 0
    for tag in ('ballast_allocated', 'comparison_before_b', 'comparison_b_closed', 'comparison_after_a'):
        value = snapshots[tag]
        spec.require(value['ballast_bytes'] == expected_bytes and value['peak_allocated'] <= spec.MAX_GPU_BYTES and
            value['host_available_bytes'] >= 8 * spec.GIB, 'public changed pressure or resource bounds')
    spec.require(snapshots['ballast_allocated']['monotonic_ns'] < int(rows[6]['submitted_at'] * 1e9) and
        snapshots['ballast_released']['monotonic_ns'] > int(rows[-1]['ended_at'] * 1e9) and
        snapshots['ballast_released']['ballast_bytes'] == 0, 'public ballast did not enclose useful work')
    before = snapshots['comparison_before_b']
    states = before['sessions']
    spec.require(all(states[sid(f'a{i}')]['is_swapped'] == (arm == 'djinn_phase') for i in range(4)),
                 'actual A residency differs from selected policy')
    observations = report['observations']
    b_close = observations[sid('b') + ':closed']
    spec.require(sid('b') not in b_close['sessions'] and sid('b') not in b_close['host_mappings'], 'B close did not release owner')
    spec.require(all(r['submitted_at'] >= b_close['t'] for r in rows if r['owner'].startswith('a') and r['visit']),
                 'A continuation preceded actual B close')
    execution = read(root / 'execution_receipts.json')
    successful = [r for r in rows if not r.get('refused')]
    calls, forwards = execution['executor_calls'], execution['forward_calls']
    spec.require(execution['worker_error'] is None and len(calls) == len(successful) and
                 len(forwards) == 2 * len(successful), 'actual execution/forward inventory differs')
    for index, (row, call) in enumerate(zip(successful, calls, strict=True)):
        owner_sid = sid(row['owner'])
        spec.require(call['session_id'] == owner_sid and call['success'] is True and call['error'] is None and
            row['submitted_at'] <= call['started_ns'] / 1e9 <= call['ended_ns'] / 1e9 <= row['ended_at'],
            'execution is not contained in its actual request')
        actual = forwards[2 * index:2 * index + 2]
        spec.require([v['shape'] for v in actual] == [[1, 9 if row['visit'] else 8192], [1, 1]] and
            all(v['session_id'] == owner_sid and v['device'] == 'cuda:0' for v in actual),
            'model did not execute the declared cached request geometry')
    exit_record = read(root / 'exit.json')
    spec.require(exit_record == {'worker': 0, 'client': 0, 'failure': None, 'cleanup_errors': []}, 'public child cleanup failed')
    shutdown = read(root / 'shutdown/result.json')
    # Reuse the independently recomputed general shutdown checks; inventory
    # and simultaneous image checks below use this comparison's actual owners.
    old_checks = public_shutdown_checks(shutdown, report, arm)
    copies = shutdown['copies']
    owned = observations['comparison_before_b']['resource_gate']['shutdown']
    images = owned['host_tensors']
    expected_images = ({sid(f'a{i}'): public_audit.KV_BYTES for i in range(4)} if arm == 'djinn_phase' else {})
    spec.require(owned['host_tensor_inventory_complete'] is True and
        owned['host_tensor_inventory_scope'] == 'complete_current' and
        owned['host_mappings'] == expected_images and set(images) == set(expected_images),
        'simultaneous host-image ownership differs from selected A policy')
    tracked = {r['storage_cdata']: r for r in shutdown['tracked_storages']}
    leaves = [leaf for group in images.values() for leaf in group]
    if arm == 'djinn_phase':
        spec.require(all(public_audit._host_leaves(group, 56) for group in images.values()) and
            public_audit._host_leaves(leaves, 4 * 56), 'actual host images are missing/aliased/malformed')
        host = owned['host_allocator']
        spec.require(host['segment.current'] >= 224 and host['reserved_bytes.current'] >= 224 * 16 * 1024 ** 2,
                     'actual rounded pinned-image footprint is absent')
    spec.require(all(leaf['storage_cdata'] in tracked and
        tracked[leaf['storage_cdata']]['storage_expired'] is True and
        tracked[leaf['storage_cdata']]['tensor_wrappers_alive'] == 0 for leaf in leaves),
        'parked-image storage aliases survived final teardown')
    return rows, {'valid': True, 'resource_snapshots': snapshots, 'cleanup': exit_record,
        'phase_policy': arm, 'typed_refusals': refused, 'general_shutdown_checks': old_checks,
        'actual_dma_copies': copies, 'actual_forwards': len(forwards)}


def reduce_capture(outer, native, oracle, auditor_cpu=None):
    roots = [outer, outer / 'acquisition', native, oracle]
    for root in roots:
        verify(root)
    seals = {str(root): digest(root / 'manifest.json') for root in roots}
    selected, policy = read(outer / 'result.json'), read(outer / 'prospective_contract.json')
    native_report, scores = read(native / 'reference.json'), read(oracle / 'scores.json')
    fixture = spec.validate_fixture(native_report['fixture'])
    wanted = spec.contract(fixture)
    spec.require(all(policy.get(k) == v for k, v in wanted.items()), 'prospective contract was changed')
    copied_inputs = [r for r in read(outer / 'source_manifest.json')['files'] if r['original'] == policy['fixture_file']]
    spec.require(len(copied_inputs) == 1 and copied_inputs[0]['sha256'] == policy['fixture_file_sha256'] and
        read(outer / copied_inputs[0]['file']) == fixture, 'exact selected fixture file was not captured/bound')
    spec.require(policy['reference_manifest_sha256'] == seals[str(native)] and
                 selected['prospective_contract_sha256'] == digest(outer / 'prospective_contract.json'), 'source contract binding differs')
    arm, condition = selected['arm'], selected['condition']
    spec.require((arm, condition) == (policy['selected_arm'], policy['selected_condition']), 'selected cell differs')
    command_record = read(outer / 'selected_command.json')
    spec.require(command_record['command'] == selected['command'] and
        all(command_record['environment'].get(k) == v for k, v in spec.public_environment().items()) and
        all(command_record['environment'].get(k) == v for k, v in wanted['baseline_environment'].items()),
        'prospective environment differs or inherits an unselected policy')
    cpu = Path(selected['cpu_gate'])
    verify(cpu)
    cpu_result = read(cpu / 'result.json')
    spec.require(digest(cpu / 'manifest.json') == selected['cpu_gate_manifest_sha256'] == policy['cpu_gate_manifest_sha256'] and
        cpu_result['returncode'] == 0 and cpu_result['role'] == 'cpu' and
        cpu_result['frozen_sources'] == selected['frozen_sources'] == policy['frozen_sources'] and
        _freeze_bound(selected['frozen_sources'], read(outer / 'source_manifest.json')) and
        read(outer / 'source_check.json') == {'unchanged': True, 'changed': []}, 'source/CPU gate not bound')
    reader_cpu = cpu if auditor_cpu is None else auditor_cpu
    verify(reader_cpu)
    reader_cpu_result = read(reader_cpu / 'result.json')
    reader_files = [Path(__file__).resolve(), HERE / 'test_b1_comparison.py']
    spec.require(reader_cpu_result['role'] == 'cpu' and reader_cpu_result['returncode'] == 0 and
        read(reader_cpu / 'source_check.json') == {'unchanged': True, 'changed': []} and
        all(reader_cpu_result['frozen_sources'].get(str(p.resolve())) == digest(p) for p in reader_files),
        'current independent reader needs a matching passing CPU gate')
    status = read(outer / 'worker.status.json')
    monitor = monitor_facts(status, lines(outer / 'worker.events.jsonl'))
    spec.require(selected['monitor'] == status and monitor['monitor_valid'] is True and
        status['bounds']['timeout'] == 900 and status['bounds']['host_rss_gib'] == 96 and
        status['bounds']['min_available_gib'] == 8 and status['command'] == selected['command'], 'monitor/command did not qualify')
    if condition == 'pressure':
        prior = policy['no_pressure_prerequisite']
        prior_path = Path(prior['audit'])
        verify(prior_path)
        spec.require(digest(prior_path / 'manifest.json') == prior['manifest_sha256'], 'no-pressure audit seal differs')
        prior_report = read(prior_path / 'reduction.json')
        prior_checked = reduce_capture(Path(prior_report['source_capture']), Path(prior_report['native_reference']),
            Path(prior_report['fp32_oracle']), auditor_cpu=auditor_cpu)
        spec.require(prior_checked['qualified'] and prior_checked['arm'] == arm and
            prior_checked['condition'] == 'no_pressure' and prior_checked['counts']['complete_histories'] == 6 and
            prior_checked['producer_source_sha256'] == spec.producer_identity(selected['frozen_sources']),
            'complete matched no-pressure prerequisite is not established')
    if arm == 'incumbent_apc':
        rows, body = incumbent_body(outer / 'acquisition', fixture, condition)
    else:
        rows, body = public_body(outer / 'acquisition', fixture, arm, condition)
    bound_histories = histories(rows, fixture['rows'][0])
    if policy['oracle_manifest_sha256'] == seals[str(oracle)]:
        numerical_source = reduce_scores(extract_reference(fixture, native_report), scores)
    else:
        numerical_source = reduce_scores({'rows': bound_histories}, scores)
    spec.require(numerical_source['qualified'] is True, 'FP32 score source not qualified for its actual histories')
    numerical = numerical_witnesses(rows, scores)
    # Native bit equality is separately reported for every successful endpoint;
    # the task-level independent FP32 rule remains common to both engines.
    import torch
    native_rows = {r['visit']: r for r in native_report['rows']}
    exact = []
    for row in rows:
        if row.get('refused'):
            continue
        ref = native_rows[row['visit']]
        ref_value = torch.load(native / f'r9r-s000-v{row["visit"]}-cached-logits.pt', weights_only=True, map_location='cpu')
        if arm == 'incumbent_apc':
            value = torch.tensor(decode_vector(child_file(outer / 'acquisition', row['cpu_logits_file']).read_bytes()))
        else:
            value = torch.load(child_file(outer / 'acquisition', row['returned_tensor']), weights_only=True, map_location='cpu').reshape(-1)
        same_prefix = row['full_prompt_ids'] == ref['prompt_ids'] and row['generated_ids'][:-1] == ref['generated_ids'][:-1]
        exact.append({'id': row['id'], 'ids_and_prefix_exact': row['generated_ids'] == ref['generated_ids'] and
                      row['full_prompt_ids'] == ref['prompt_ids'], 'same_final_logit_prefix': same_prefix,
                      'full_vector_bit_exact': torch.equal(value, ref_value) if same_prefix else None,
                      'max_abs_vector_difference': float((value - ref_value).abs().max()) if same_prefix else None})
    for root in roots:
        verify(root)
        spec.require(digest(root / 'manifest.json') == seals[str(root)], 'source changed while reading')
    successful = sum(not row.get('refused') for row in rows)
    return {'schema': 'b1-capable-comparison-audit/1', 'qualified': numerical['qualified'],
        'capture_valid': True, 'arm': arm, 'condition': condition, 'source_capture': str(outer),
        'source_manifests': seals, 'contract': wanted, 'common_task_numerical': numerical,
        'producer_source_sha256': spec.producer_identity(selected['frozen_sources']),
        'source_comparison_scope': 'All frozen sources except b1_compare.py/test_b1_comparison.py; those current reader files require their separately matching passing CPU gate.',
        'native_reference': str(native), 'fp32_oracle': str(oracle),
        'reader_cpu_manifest_sha256': digest(reader_cpu / 'manifest.json'),
        'reader_cpu_gate': str(reader_cpu),
        'native_exact_diagnostic': exact, 'body': body, 'monitor': monitor,
        'counts': {'offered_responses': len(rows), 'successful_responses': successful,
                   'typed_refusals': len(rows) - successful, 'generated_tokens': 2 * successful,
                   'complete_histories': len(bound_histories),
                   'useful_A_complete': sum(h['id'].startswith('b1:a') for h in bound_histories),
                   'useful_B_complete': any(h['id'] == 'b1:b' for h in bound_histories)},
        'actual_histories': {'rows': bound_histories},
        'needs_actual_history_fp32': not numerical['all_actual_tokens_covered'],
        'timing_qualified': False, 'scope': wanted['comparison_scope']}


def compare_cells(values):
    expected = {(arm, condition) for arm in spec.ARMS for condition in spec.CONDITIONS}
    spec.require(len(values) == len(expected) and {(r.get('arm'), r.get('condition')) for r in values} == expected,
                 'all six prospectively selected cells are required without filtering')
    spec.require(all(r.get('qualified') is True and r.get('capture_valid') is True for r in values),
                 'an unqualified cell prevents the matched comparison')
    spec.require(len({spec.identity(r['contract']) for r in values}) == 1 and
        len({r['producer_source_sha256'] for r in values}) == 1, 'sources/resources/work contracts differ across cells')
    rows = [dict(arm=r['arm'], condition=r['condition'], **r['counts']) for r in values]
    controls = all(r['counts']['complete_histories'] == 6 for r in values if r['condition'] == 'no_pressure')
    return {'schema': 'b1-six-cell-comparison/1', 'qualified': controls, 'cells': rows,
        'common_contract': values[0]['contract'], 'source_sha256': values[0]['producer_source_sha256'],
        'all_no_pressure_histories_complete': controls,
        'interpretation': 'Compare complete useful A/B histories and typed refusals under the fixed pressure. Baseline success without explicit parking is a valid capability outcome; no timing or generalized capacity benefit is inferred.'}


def reaudit_cells(paths, auditor_cpu=None):
    """A sealed summary locates raw evidence; it cannot replace its re-audit."""
    recomputed, seals = [], {}
    for path in paths:
        path = path.resolve()
        verify(path)
        before = digest(path / 'manifest.json')
        advertised = read(path / 'reduction.json')
        current = reduce_capture(Path(advertised['source_capture']), Path(advertised['native_reference']),
            Path(advertised['fp32_oracle']), auditor_cpu=(auditor_cpu.resolve()
                if auditor_cpu else Path(advertised['reader_cpu_gate'])))
        spec.require(all(current.get(k) == advertised.get(k) for k in
            ('qualified', 'capture_valid', 'arm', 'condition', 'counts', 'producer_source_sha256')),
            'advertised cell differs from independent raw re-audit')
        recomputed.append(current)
        verify(path)
        spec.require(digest(path / 'manifest.json') == before, 'cell summary changed while reading')
        seals[str(path)] = before
    return recomputed, seals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--auditor-cpu-gate', type=Path)
    parser.add_argument('--matrix', type=Path, nargs=6)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = capture(args.out.resolve(), extra=[*HERE.glob('b1_*.py'), HERE / 'test_b1_comparison.py'])
    result = {'schema': 'b1-capable-comparison-audit/1', 'qualified': False, 'capture_valid': False}
    try:
        if args.matrix is not None:
            spec.require(args.capture is None, 'select individual audit or matrix')
            recomputed, seals = reaudit_cells(args.matrix, args.auditor_cpu_gate)
            result = compare_cells(recomputed)
            result['cell_manifests'] = seals
        else:
            spec.require(all(x is not None for x in (args.capture, args.reference, args.oracle)), 'capture/native/oracle required')
            result = reduce_capture(args.capture.resolve(), args.reference.resolve(), args.oracle.resolve(),
                                    args.auditor_cpu_gate.resolve() if args.auditor_cpu_gate else None)
            write_json(out / 'histories.json', result['actual_histories'])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        result['error'] = repr(exc)
    finally:
        write_json(out / 'reduction.json', result)
        seal(out)
    print(json.dumps({k: result.get(k) for k in ('qualified', 'capture_valid', 'counts', 'needs_actual_history_fp32', 'error')}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
