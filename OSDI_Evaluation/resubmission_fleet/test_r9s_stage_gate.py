"""CPU-only stage/reducer mutations; synthetic evidence never claims GPU acquisition."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet_common import G, KV_BYTES_PER_TOKEN, MODEL, REVISION, digest, identity, seal, write_json
from r9s_histories import extract_incumbent, extract_public, extract_reference
from r9s_incumbent import engine_config, run_protocol
from r9s_oracle import VOCAB_SIZE, prepare_histories, reference_contract
from r9s_stage_gate import (KINDS, STAGES, fixture_gate, incumbent_gate, launcher_gate,
                            oracle_gate, public_gate, source_maps, validate_stage)
from test_r9s_incumbent import Backend


def fixture(context=512, stage='calibration'):
    ids = list(STAGES[stage])
    return {'schema': 'r9r-fixture/1', 'model': MODEL, 'revision': REVISION,
            'context': context, 'n': len(ids), 'generated_tokens': G, 'visits': 2,
            'fixture_role': stage, 'fixture_policy': 'r9s-fixtures/1',
            'rows': [{'id': f'r9r-s{i:03d}', 'prompt_ids': [i + 100] * context,
                      'tool_ids': list(range(i + 1000, i + 1008))} for i in ids]}


def reference(fx):
    rows = []
    for case in fx['rows']:
        first = [12, 13]
        for visit in (0, 1):
            prompt = case['prompt_ids'] if not visit else case['prompt_ids'] + first + case['tool_ids']
            rows.append({'id': case['id'], 'visit': visit, 'prompt_ids': prompt, 'generated_ids': first,
                'repeat_generated_ids': first, 'finite': True, 'repeat_full_logits_exact': True,
                'repeat_prompt_identity': True, 'repeat_cache_boundary_identity': True,
                'observed_cache_length': len(prompt) + 1, 'logical_prefix_sha256': identity(prompt + first[:1]),
                'steps': [{'step': step, 'chosen': token, 'cache_length': len(prompt) + step,
                           'logical_prefix_sha256': identity(prompt + first[:step])} for step, token in enumerate(first)]})
    return {'schema': 'r9s-cached-reference/1', 'fixture': fx, 'fixture_sha256': identity(fx),
            'rows': rows, 'environment': {'dtype': 'torch.float16', 'attention': 'sdpa'}}


def snapshot(sid, length, digest_character='a', placement='device'):
    return {'owner_id': sid, 'cache_len': length, 'placement': placement,
        'signature': {'schema': 'r9s-tree-signature/1', 'sha256': digest_character * 64,
            'tensor_count': 1, 'shapes': [[1, length, KV_BYTES_PER_TOKEN // 2]],
            'dtypes': ['float16'], 'nbytes': length * KV_BYTES_PER_TOKEN, 'finite': True}}


def public(fx, ref):
    report = {'arm': 'djinn_park', 'fixture_sha256': identity(fx), 'rows': [], 'close': {},
              'client_visible_gpus': 0, 'client_cuda_initialized': False, 'controls': []}
    obs = {'final': {'sessions': {}, 'host_mappings': {}, 'executions': []}}
    integrity = {'schema': 'r9s-kv-integrity/1', 'expected': [], 'records': [], 'controls': [],
                 'control_closes': {}, 'snapshot_cleanup': {'remaining_snapshot_ids': []}}
    comparisons = []
    for case in fx['rows']:
        sid, length = case['id'], len(case['prompt_ids']) + 1
        report['close'][sid] = {'status': 'success', 'session_id': sid}
        for row in [r for r in ref['rows'] if r['id'] == sid]:
            visit, generated = row['visit'], row['generated_ids']
            report['rows'].append({'id': sid, 'visit': visit, 'full_prompt_ids': row['prompt_ids'],
                'sent_ids': case['prompt_ids'] if not visit else generated[-1:] + case['tool_ids'],
                'generated_ids': generated, 'kv_scan_complete': True, 'kv_hits': [], 'phase_ack': True,
                'generation': {'contract': 'generation/1', 'generated_ids': generated, 'requested_new_tokens': 2,
                    'generated_token_count': 2, 'cached_generated_tokens': 1, 'pending_suffix': generated[-1:],
                    'stop_reason': 'max_new_tokens', 'stop_on_eos': False}})
            obs[f'{sid}:v{visit}:resident'] = {'sessions': {sid: {'cache_len': len(row['prompt_ids']) + 1}},
                                              'cuda_allocated': 100}
            obs['final']['executions'].append({'id': sid, 'success': True, 'dtype': 'torch.float16',
                                               'revision': REVISION, 'attention': 'sdpa'})
            comparisons.append({'id': sid, 'visit': visit, 'finite': True, 'exact': True, 'elements': VOCAB_SIZE,
                                'actual_argmax': generated[-1], 'reference_argmax': generated[-1]})
        obs[sid + ':park'] = {'host_mappings': {sid: length * KV_BYTES_PER_TOKEN},
                              'sessions': {sid: {'kv_resident': False}}, 'cuda_allocated': 0}
        integrity['expected'].append({'id': sid, 'cache_len': length})
        for phase in ('resident_before_park', 'host_after_park', 'resident_after_restore'):
            value = snapshot(sid, length, placement='host' if phase == 'host_after_park' else 'device')
            obs[sid + ':' + phase] = value
            integrity['records'].append({'id': sid, 'phase': phase, **value})
    for kind, delta in (('omit', -1), ('duplicate', 1)):
        report['controls'].append({'kind': kind, 'correct_cache_len': 20, 'observed_cache_len': 20 + delta,
                                  'resumed': {'generated_ids': [12, 13]}, 'close': {'status': 'success'}})
    report['controls'].append({'kind': 'missing_backing', 'removed': {'released_bytes': 100},
        'resumed': {'error': 'no authoritative KV cache'}, 'execution_count_before': 10,
        'execution_count_after': 10, 'close': {'status': 'success'}})
    for kind in ('wrong_owner', 'finite_corruption', 'stale_image'):
        sid = 'r9r-control-' + kind
        expected = snapshot(sid, 20, placement='host')
        observed = snapshot(sid, 10 if kind == 'stale_image' else 20, 'b')
        control = {'kind': kind, 'id': sid, 'expected': expected, 'observed': observed}
        obs[sid + (':new_host' if kind == 'stale_image' else ':original_host')] = expected
        obs[sid + ':injected_restored'] = observed
        if kind == 'wrong_owner':
            source = 'r9r-control-other'
            control.update(injected_source_id=source, source_signature=observed['signature'])
            obs[source + ':original_host'] = snapshot(source, 20, 'b', 'host')
            integrity['control_closes'][source] = {'status': 'success', 'session_id': source}
        if kind == 'stale_image':
            control['older_image'] = snapshot(sid, 10, 'b', 'host')
            obs[sid + ':original_host'] = control['older_image']
        integrity['controls'].append(control)
        integrity['control_closes'][sid] = {'status': 'success', 'session_id': sid}
    obs['discard_stale_snapshot'] = integrity['snapshot_cleanup']
    return report, obs, integrity, comparisons


def incumbent(fx, connector, zero_reuse=False):
    backend, events = Backend(connector), []
    def request(op, **kwargs):
        reply = backend(op, **kwargs)
        if op == 'generate' and zero_reuse:
            backend.values['vllm:prefix_cache_hits'] = 0
            backend.values['vllm:external_prefix_cache_hits'] = 0
        if op == 'metrics' and connector == 'lmcache':
            reply['lmcache_prometheus'] = '# synthetic CPU observation\nlmcache_mp_num_chunks_loaded_total 1\n'
        if op == 'generate' and len(backend.batches) > 1 and not zero_reuse:
            for row in reply['rows']:
                row['num_cached_tokens'] = 1  # Deliberately legal, non-maximal reuse.
        return reply
    report = run_protocol(fx, connector, 'qualification', request, events.append)
    ready = {'fixture_sha256': identity(fx), 'connector': connector, 'mode': 'qualification',
        'config': engine_config(), 'dtype': 'float16', 'environment': {'vllm': '0.28.0+cu129', 'lmcache': '0.5.4'},
        'resolved': {'kv_connector': 'LMCacheMPConnector' if connector == 'lmcache' else None,
            'kv_cache_dtype': 'auto', 'enforce_eager': False, 'max_num_seqs': 80,
            'max_num_batched_tokens': 8192,
            'compilation_config': "{'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>}"}}
    report.update(server_info=ready, shutdown_ack=True, client_visible_gpus=0, client_cuda_initialized=False)
    return report, ready, events


def oracle(histories):
    env = {'tf32_matmul': False, 'tf32_cudnn': False, 'float32_matmul_precision': 'highest',
           'sdpa_backend': 'EFFICIENT_ATTENTION', 'parameter_dtypes_before_promotion': ['torch.float16'],
           'parameter_dtypes_after_promotion': ['torch.float32']}
    report = {'schema': 'r9s-oracle-scores/1', 'limit_nats': .05, 'reference': reference_contract(),
              'histories_sha256': histories['histories_sha256'], 'rows': [], 'environment': env}
    for history in prepare_histories(histories):
        for step in range(4):
            report['rows'].append({'id': history['id'], 'visit': step // 2, 'step': step % 2,
                'history_sha256': history['history_sha256'], 'transcript_sha256': history['transcript_sha256'],
                'transcript_length': len(history['transcript_ids']), 'position': history['target_positions'][step],
                'prefix_sha256': history['prefix_sha256s'][step], 'target_id': history['target_ids'][step],
                'logits_shape': [4, VOCAB_SIZE], 'logits_dtype': 'float32', 'all_logits_finite': True,
                'vector_sha256': 'a' * 64, 'max_token_id': history['target_ids'][step], 'max_logit': 1, 'selected_logit': 1})
    return report, env


def census():
    return [{'elapsed_s': 1, 'processes': [], 'foreign': [],
             'host': {'rss_sum_bytes': 100, 'host_mem_available_bytes': 16 * 2**30}}]


def capture_example(directory, data):
    directory.mkdir()
    for name, value in data.items():
        if name.endswith('.jsonl'):
            (directory / name).write_text(''.join(json.dumps(row) + '\n' for row in value))
        else:
            write_json(directory / name, value)
    sources = []
    for name in ('executed_source/djinn/__init__.py',
                 'executed_source/OSDI_Evaluation/resubmission_fleet/example.py'):
        file = directory / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('# synthetic source, not an acquisition\n')
        sources.append({'file': name, 'original': str(file), 'sha256': digest(file)})
    if 'input.json' in data:
        file = directory / 'executed_source/input.json'
        write_json(file, data['input.json'])
        sources.append({'file': str(file.relative_to(directory)), 'original': str(file), 'sha256': digest(file)})
    if 'ready.json' in data:
        file = directory / 'incumbent_source/example.py'
        file.parent.mkdir()
        file.write_text('# installed synthetic source\n')
        write_json(directory / 'incumbent_source_manifest.json', {'files': [
            {'file': str(file.relative_to(directory)), 'sha256': digest(file)}]})
    invocation = ['example.py', '--out', str(directory)]
    write_json(directory / 'source_manifest.json', {'invocation': invocation, 'files': sources})
    seal(directory)
    status = {'command': ['python', '-B'] + invocation, 'returncode': 0, 'failure': None, 'elapsed_s': 2,
              'final_gpu_census': [], 'owned_process_cleanup': {'after': []},
              'host_rss_gib_ceiling': 96, 'min_available_gib': 8}
    launcher = directory.with_suffix('.status.json')
    write_json(launcher, status)
    directory.with_suffix('.census.jsonl').write_text(json.dumps(census()[0]) + '\n')
    return {'capture': str(directory), 'launcher': str(launcher)}


class StageTests(unittest.TestCase):
    def test_zero_reuse_workload_exception_is_narrow_and_truthful(self):
        for role in ('calibration', 'confirmation', 'workload'):
            for connector in ('none', 'lmcache'):
                with self.subTest(role=role, connector=connector):
                    fx = fixture(stage=role)
                    report, ready, events = incumbent(fx, connector, zero_reuse=True)
                    if role != 'workload' or connector != 'none':
                        with self.assertRaisesRegex(ValueError, 'no actual retained prefix reuse'):
                            incumbent_gate(fx, report, ready, events, connector)
                        continue
                    reduced = incumbent_gate(fx, report, ready, events, connector)
                    self.assertTrue(reduced['qualified'])
                    self.assertFalse(reduced['retained_reuse_required'])
                    self.assertFalse(reduced['retained_reuse_observed'])
                    for mutate in (lambda r: r.pop('control_policy'),
                                   lambda r: r['control_policy'].update(retained_reuse_required=True),
                                   lambda r: r['control_checks'].update(retained_reuse_observed=True)):
                        changed = copy.deepcopy(report)
                        mutate(changed)
                        with self.assertRaises(ValueError):
                            incumbent_gate(fx, changed, ready, events, connector)

    def test_exact_disjoint_stage_populations(self):
        for stage in STAGES:
            fx = fixture(stage=stage)
            self.assertEqual(fixture_gate(fx, stage, 512)['offered_ids'], [r['id'] for r in fx['rows']])
            for mutate in (lambda f: f['rows'].pop(), lambda f: f['rows'].append(f['rows'][0]),
                           lambda f: f['rows'][0].update(id='r9r-s078')):
                changed = copy.deepcopy(fx)
                mutate(changed)
                with self.assertRaises(ValueError):
                    fixture_gate(changed, stage, 512)

    def test_launcher_raw_status_and_census_not_pass_flag(self):
        invocation = ['example.py', '--out', '/tmp/capture']
        status = {'command': ['python'] + invocation, 'returncode': 0, 'failure': None, 'elapsed_s': 2,
            'final_gpu_census': [], 'owned_process_cleanup': {'after': []},
            'host_rss_gib_ceiling': 96, 'min_available_gib': 8, 'qualified': True}
        self.assertTrue(launcher_gate(status, census(), Path('/tmp/capture'), Path('/'), invocation)['clean'])
        for mutate in (lambda s: s.update(returncode=2), lambda s: s.update(failure='foreign process'),
                       lambda s: s.update(final_gpu_census=[123]), lambda s: s['owned_process_cleanup'].update(after=[123]),
                       lambda s: s['command'].__setitem__(-1, '/tmp/other')):
            changed = copy.deepcopy(status)
            mutate(changed)
            with self.assertRaises(ValueError):
                launcher_gate(changed, census(), Path('/tmp/capture'), Path('/'), invocation)
        bad = census()
        bad[0]['foreign'] = [123]
        with self.assertRaises(ValueError):
            launcher_gate(status, bad, Path('/tmp/capture'), Path('/'), invocation)

    def test_partial_retained_and_external_reuse_are_legal(self):
        fx = fixture()
        for connector in ('none', 'lmcache'):
            report, ready, events = incumbent(fx, connector)
            extract_incumbent(fx, report)
            self.assertTrue(incumbent_gate(fx, report, ready, events, connector)['qualified'])
            mutations = [lambda r: r['server_info']['resolved'].update(enforce_eager=True),
                lambda r: r['server_info']['resolved'].update(compilation_config="{'mode': <CompilationMode.NONE: 0>}"),
                lambda r: r['phase_observations']['retained']['counter_delta'].update({'vllm:prefix_cache_hits': 0}),
                lambda r: r.update(mode='timed'), lambda r: r['rows'].pop()]
            for mutate in mutations:
                changed = copy.deepcopy(report)
                mutate(changed)
                with self.assertRaises(ValueError):
                    incumbent_gate(fx, changed, changed['server_info'], events, connector)

    def test_optional_scrape_gap_is_disclosed_but_required_counters_stay_binding(self):
        fx = fixture()
        report, ready, events = incumbent(fx, 'lmcache')
        for phase, obs in report['phase_observations'].items():
            for edge in ('before', 'after'):
                obs[edge].pop('lmcache_prometheus')
                obs[edge]['lmcache_metrics_error'] = 'Connection refused'
            # The original in-memory event aliases these brackets, just as the
            # acquisition records identical raw observations in its journal.
        result = incumbent_gate(fx, report, ready, events, 'lmcache')
        self.assertTrue(result['qualified'])
        self.assertEqual(len(result['supplemental_mp_observability_gaps']), 6)
        self.assertFalse(result['physical_transferred_bytes_established'])
        report['phase_observations']['retained']['before']['metrics'] = []
        with self.assertRaises(ValueError):
            incumbent_gate(fx, report, ready, events, 'lmcache')

    def test_public_actual_vectors_lifecycle_and_integrity(self):
        fx = fixture()
        ref = reference(fx)
        report, obs, integrity, comparisons = public(fx, ref)
        self.assertTrue(public_gate(fx, report, ref, obs, integrity, comparisons)['qualified'])
        mutations = [lambda r, o, i, c: c[0].update(exact=False),
                     lambda r, o, i, c: r['rows'][0].update(kv_hits=['past_key_values']),
                     lambda r, o, i, c: o['final']['executions'][0].update(dtype='torch.bfloat16'),
                     lambda r, o, i, c: i['records'][0]['signature'].update(sha256='b' * 64),
                     lambda r, o, i, c: i['control_closes'].pop(next(iter(i['control_closes'])))]
        for mutation in mutations:
            values = copy.deepcopy((report, obs, integrity, comparisons))
            mutation(*values)
            with self.assertRaises(ValueError):
                public_gate(fx, values[0], ref, *values[1:])

    def test_fp32_recomputed_history_and_regret(self):
        fx = fixture()
        histories = extract_reference(fx, reference(fx))
        scores, env = oracle(histories)
        self.assertEqual(oracle_gate(histories, scores, histories, env)['accepted_tokens'], 16)
        for mutate in (lambda r: r.update(histories_sha256='b' * 64),
                       lambda r: r['rows'][0].update(max_logit=2, max_token_id=100),
                       lambda r: r['rows'].pop()):
            changed = copy.deepcopy(scores)
            changed['qualified'] = True
            mutate(changed)
            with self.assertRaises(ValueError):
                oracle_gate(histories, changed, histories, env)
        inputs = copy.deepcopy(histories)
        inputs['rows'][0]['first_ids'][0] += 1
        with self.assertRaises(ValueError):
            oracle_gate(histories, scores, inputs, env)

    def full_stage(self, root):
        fixtures = root / 'fixtures'
        fixtures.mkdir()
        spec = {'schema': 'r9s-stage-input/1', 'stage': 'calibration', 'contexts': {}}
        vectors = {}
        for context in (512, 8192):
            fx = fixture(context)
            fx_path = fixtures / f'calibration_{context}.json'
            write_json(fx_path, fx)
            ref = reference(fx)
            report, obs, integrity, comparison = public(fx, ref)
            vectors[context] = comparison
            public_data = {'client_report.json': report, 'observations.json': obs, 'integrity.json': integrity}
            data = {'reference': {'reference.json': ref}, 'public': public_data}
            histories = {'reference': extract_reference(fx, ref), 'public': extract_public(fx, report)}
            for connector in ('none', 'lmcache'):
                report, ready, events = incumbent(fx, connector)
                kind = 'incumbent_' + connector
                data[kind] = {'client_report.json': report, 'ready.json': ready, 'events.jsonl': events,
                              'worker_cleanup.json': {'engine_shutdown': True}, 'owned_cleanup.json': {'remaining_descendants': {}}}
                histories[kind] = extract_incumbent(fx, report)
            cell = {'fixture': str(fx_path), 'acquisitions': {}, 'oracles': {}}
            for kind in KINDS:
                cell['acquisitions'][kind] = capture_example(root / f'{kind}_{context}', data[kind])
                scores, env = oracle(histories[kind])
                # Same serialization as the source copy made by capture_example.
                temporary = root / f'input_{kind}_{context}.json'
                write_json(temporary, histories[kind])
                scores['input_file_sha256'] = digest(temporary)
                cell['oracles'][kind] = capture_example(root / f'oracle_{kind}_{context}',
                    {'scores.json': scores, 'input.json': histories[kind], 'environment.json': env})
            spec['contexts'][str(context)] = cell
        seal(fixtures)
        return spec, vectors

    def test_whole_stage_ignores_pass_flags_and_missing_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory, patch('r9s_stage_gate.RUNTIME_FILE_COUNT', 1):
            root = Path(directory)
            spec, vectors = self.full_stage(root)
            with patch('r9s_stage_gate.compare_vectors', side_effect=lambda p, r, f: vectors[f['context']]):
                result = validate_stage(spec, root)
                self.assertEqual(result['status'], 'passed', result['errors'])
                self.assertFalse(result['launch_performed'])
                missing = copy.deepcopy(spec)
                missing['contexts']['8192']['oracles'].pop('public')
                self.assertEqual(validate_stage(missing, root)['status'], 'incomplete')
                bad = Path(spec['contexts']['512']['acquisitions']['public']['capture']) / 'client_report.json'
                changed = json.loads(bad.read_text())
                changed.update(qualified=True)
                changed['rows'][0]['lifecycle_errors'] = {'park': 'failure after returned output'}
                bad.write_text(json.dumps(changed))  # Do not reseal: seal drift must fail first.
                failed = validate_stage(spec, root)
                self.assertEqual(failed['status'], 'failed')
                self.assertTrue(any('artifact drift' in row['error'] for row in failed['errors']))

    def test_missing_predecessor_and_source_drift_cannot_qualify(self):
        spec = {'schema': 'r9s-stage-input/1', 'stage': 'confirmation', 'contexts': {
            str(c): {'fixture': '/nonexistent', 'acquisitions': {}, 'oracles': {}} for c in (512, 8192)}}
        result = validate_stage(spec)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any(row['at'] == 'previous_gate' for row in result['missing']))
        with tempfile.TemporaryDirectory() as directory, patch('r9s_stage_gate.RUNTIME_FILE_COUNT', 1):
            root = Path(directory)
            descriptor = capture_example(root / 'example', {})
            path = Path(descriptor['capture'])
            manifest = json.loads((path / 'source_manifest.json').read_text())
            runtime, _ = source_maps(path, manifest)
            self.assertEqual(len(runtime), 1)
            (path / 'executed_source/djinn/__init__.py').write_text('# mutation\n')
            with self.assertRaises(ValueError):
                source_maps(path, manifest)


if __name__ == '__main__':
    unittest.main()
