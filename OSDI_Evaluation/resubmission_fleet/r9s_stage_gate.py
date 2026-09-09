"""Read-only R9-S S2 stage reduction. This program never launches acquisitions.

Input schema r9s-stage-input/1: {stage: calibration|confirmation|workload,
contexts: {"512": {fixture: FILE, acquisitions: {KIND: {capture: DIR,
launcher: STATUS_FILE}}, oracles: {KIND: {capture: DIR, launcher: STATUS_FILE}}},
"8192": ...}}. KIND is reference, public, incumbent_none, incumbent_lmcache.
Confirmation/workload also require previous_gate: DIR naming the sealed prior
stage-gate capture; its input is recursively re-reduced (at most two ancestors).
Launcher census is the sibling *.census.jsonl of each explicit *.status.json.
Paths are relative to --base (the repository by default), including launcher
command paths. All stages require qualification captures, not timed pilots.

The CLI copies and seals previously unsealed launcher/census evidence. Capture
manifests are checked before and after reduction. No producer verdict can grant
acceptance. A passed workload gate remains S2, not an S3 performance result.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from fleet_common import (G, KV_BYTES_PER_TOKEN, MODEL, REPO, REVISION, capture, digest, identity,
                          reduce_qualification, seal, verify, write_json)
from r9s_histories import extract_incumbent, extract_public, extract_reference
from r9s_incumbent import CACHE_METRICS, counter_delta, engine_config, phases
from r9s_integrity import reduce_integrity
from r9s_oracle import VOCAB_SIZE, canonical_histories, reduce_scores

KINDS = ('reference', 'public', 'incumbent_none', 'incumbent_lmcache')
STAGES = {'calibration': range(80, 84), 'confirmation': range(84, 88), 'workload': range(80)}
RUNTIME_FILE_COUNT = 283
SCOPE = ('S2 synthetic numerical/lifecycle qualification only; no launch authorization, '
         'performance, application-quality or all-resident claim; known R9R failed gate unchanged')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: require(False, 'nonfinite JSON: ' + value))


def fixture_gate(fixture, stage, context):
    expected = [f'r9r-s{i:03d}' for i in STAGES[stage]]
    require(fixture.get('schema') == 'r9r-fixture/1' and fixture.get('model') == MODEL and
            fixture.get('revision') == REVISION, 'fixture model/schema differs')
    require(fixture.get('fixture_role') == stage and fixture.get('fixture_policy') == 'r9s-fixtures/1',
            'fixture is not the declared disjoint stage partition')
    require(type(fixture.get('context')) is int and fixture['context'] == context and
            type(fixture.get('n')) is int and fixture['n'] == len(expected) and
            fixture.get('generated_tokens') == G and fixture.get('visits') == 2,
            'fixture geometry differs')
    require([row['id'] for row in fixture['rows']] == expected, 'wrong offered IDs/order for stage')
    require(all(len(r['prompt_ids']) == context and len(r['tool_ids']) == 8 for r in fixture['rows']),
            'wrong prompt/tool lengths')
    return {'offered_ids': expected, 'fixture_sha256': identity(fixture)}


def launcher_gate(status, census, acquisition, base, invocation):
    command = status.get('command')
    require(type(command) is list and command and all(type(s) is str for s in command), 'invalid launcher command')
    require(command.count('--out') == 1 and command.index('--out') + 1 < len(command), 'launcher lacks unique --out')
    require((base / command[command.index('--out') + 1]).resolve() == acquisition.resolve(), 'launcher --out binds a different capture')
    require(type(invocation) is list and invocation and command[-len(invocation):] == invocation,
            'launcher command differs from captured invocation')
    require(type(status.get('returncode')) is int and status['returncode'] == 0 and
            'failure' in status and status['failure'] is None and status.get('final_gpu_census') == [] and
            status.get('owned_process_cleanup', {}).get('after') == [], 'launcher did not finish cleanly')
    require(status.get('host_rss_gib_ceiling') == 96 and status.get('min_available_gib') == 8 and
            finite(status.get('elapsed_s')) and status['elapsed_s'] > 0, 'launcher safety policy missing/different')
    require(type(census) is list and bool(census), 'empty launcher census')
    previous = -1
    for sample in census:
        elapsed, host = sample.get('elapsed_s'), sample.get('host', {})
        require(finite(elapsed) and previous < elapsed <= status['elapsed_s'] and
                sample.get('foreign') == [] and type(sample.get('processes')) is list,
                'invalid/nonmonotone/foreign-process census')
        require(finite(host.get('rss_sum_bytes')) and 0 <= host['rss_sum_bytes'] <= 96 * 2**30 and
                finite(host.get('host_mem_available_bytes')) and host['host_mem_available_bytes'] >= 8 * 2**30,
                'missing or violated host-memory census')
        previous = elapsed
    return {'clean': True, 'samples': len(census), 'elapsed_s': status['elapsed_s']}


def source_maps(directory, manifest):
    runtime, experiment = {}, {}
    require(type(manifest.get('files')) is list, 'source manifest lacks files')
    seen = set()
    for entry in manifest['files']:
        name = entry['file']
        require(name not in seen, 'duplicate captured source')
        seen.add(name)
        path = directory / name
        require(path.resolve().is_relative_to(directory.resolve()) and digest(path) == entry['sha256'],
                'captured source identity differs')
        if name.startswith('executed_source/djinn/') and name.endswith('.py'):
            runtime[name.removeprefix('executed_source/')] = entry['sha256']
        if (name.startswith('executed_source/OSDI_Evaluation/resubmission_fleet/') and name.endswith('.py') or
                name == 'executed_source/OSDI_Evaluation/resubmission_continuation/evidence.py'):
            experiment[name.removeprefix('executed_source/')] = entry['sha256']
    require(len(runtime) == RUNTIME_FILE_COUNT, 'runtime source capture must contain all 283 Djinn Python files')
    require(bool(experiment), 'experiment sources missing')
    return runtime, experiment


def compare_vectors(public, reference, fixture):
    """Load only already-saved tensors on CPU; no CUDA or model initialization."""
    import torch
    torch.set_num_threads(1)
    result = []
    for case in fixture['rows']:
        for visit in (0, 1):
            name = f'{case["id"]}-v{visit}'
            actual = torch.load(public / (name + '-returned.pt'), map_location='cpu', weights_only=True)
            expected = torch.load(reference / (name + '-cached-logits.pt'), map_location='cpu', weights_only=True)
            require(torch.is_tensor(actual) and torch.is_tensor(expected) and
                    actual.is_floating_point() and expected.is_floating_point() and
                    actual.numel() == expected.numel() == VOCAB_SIZE,
                    'wrong saved full-vocabulary tensor dimensions/type: ' + name)
            actual, expected = actual.float().reshape(-1), expected.float().reshape(-1)
            valid = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
            result.append({'id': case['id'], 'visit': visit, 'finite': valid,
                           'exact': valid and torch.equal(actual, expected), 'elements': actual.numel(),
                           'actual_argmax': int(actual.argmax()), 'reference_argmax': int(expected.argmax())})
    return result


def public_gate(fixture, report, reference, observations, integrity, comparisons):
    require(report.get('arm') == 'djinn_park', 'public qualification must be the park arm')
    reduction = reduce_qualification(report, reference, observations, comparisons)
    require(reduction['lifecycle_qualified'], 'public cached-vector/lifecycle reduction failed: ' +
            repr([k for k, value in reduction['checks'].items() if not value]))
    generated = {(r['id'], r['visit']): r['generated_ids'][-1] for r in report['rows']}
    require(all(c['finite'] is True and c['elements'] == VOCAB_SIZE and
                c['actual_argmax'] == c['reference_argmax'] == generated[(c['id'], c['visit'])]
                for c in comparisons), 'saved public/native logits do not select actual last outputs')
    executions = observations.get('final', {}).get('executions', [])
    for case in fixture['rows']:
        actual = [r for r in executions if r.get('id') == case['id']]
        require(len(actual) == 2 and all(r.get('success') is True and r.get('dtype') == 'torch.float16' and
                r.get('revision') == REVISION and r.get('attention') == 'sdpa' for r in actual),
                'actual public execution dtype/revision/attention/count differs')
    checked = reduce_integrity(integrity)
    require(checked['qualified'], 'independent KV integrity reduction failed')
    require(integrity['expected'] == [{'id': r['id'], 'cache_len': len(r['prompt_ids']) + G - 1}
                                     for r in fixture['rows']], 'integrity offered population differs')
    for row in integrity['records']:
        observed = observations.get(row['id'] + ':' + row['phase'])
        require(observed == {k: v for k, v in row.items() if k not in ('id', 'phase')},
                'integrity record not bound to actual worker observation')
        require(row['signature']['nbytes'] == row['cache_len'] * KV_BYTES_PER_TOKEN,
                'integrity fingerprint does not cover the complete pinned-model KV')
    control_ids = set()
    for control in integrity['controls']:
        sid, kind = control['id'], control['kind']
        control_ids.add(sid)
        expected_tag = ':new_host' if kind == 'stale_image' else ':original_host'
        require(control['expected'] == observations.get(sid + expected_tag) and
                control['observed'] == observations.get(sid + ':injected_restored'),
                'integrity control not bound to actual worker observations')
        if kind == 'wrong_owner':
            source = control['injected_source_id']
            control_ids.add(source)
            require(control['source_signature'] == observations.get(source + ':original_host', {}).get('signature'),
                    'wrong-owner source signature not acquired')
        if kind == 'stale_image':
            require(control['older_image'] == observations.get(sid + ':original_host'), 'older KV image not acquired')
    closes = integrity.get('control_closes', {})
    require(set(closes) == control_ids and all(c.get('status') == 'success' and c.get('session_id') == sid
            for sid, c in closes.items()), 'integrity control cleanup missing/failed')
    require(integrity.get('snapshot_cleanup') == observations.get('discard_stale_snapshot') ==
            {'remaining_snapshot_ids': []}, 'stale snapshot references not released')
    return {'qualified': True, 'lifecycle': reduction, 'integrity': checked, 'worker_observations_bound': True}


def incumbent_gate(fixture, report, ready, events, connector):
    require(report.get('mode') == 'qualification' and report.get('connector') == connector,
            'baseline requires the declared connector and qualification mode')
    require(report['server_info'] == ready, 'baseline report differs from actual ready record')
    config, resolved = ready.get('config', {}), ready.get('resolved', {})
    require(config == engine_config(), 'baseline requested configuration differs from frozen capable configuration')
    require(ready.get('dtype') == 'float16' and resolved.get('enforce_eager') is False and
            type(resolved.get('max_num_seqs')) is int and resolved['max_num_seqs'] == 80 and
            type(resolved.get('max_num_batched_tokens')) is int and resolved['max_num_batched_tokens'] == 8192 and
            resolved.get('kv_connector') == ('LMCacheMPConnector' if connector == 'lmcache' else None) and
            resolved.get('kv_cache_dtype') == 'auto' and
            type(resolved.get('compilation_config')) is str and bool(resolved['compilation_config']),
            'actual baseline engine configuration differs/missing')
    compilation = resolved['compilation_config']
    require("'mode': <CompilationMode.VLLM_COMPILE: 3>" in compilation and "'backend': 'inductor'" in compilation and
            'CUDAGraphMode.FULL_AND_PIECEWISE' in compilation,
            'actual pinned-vLLM configuration did not enable its normal compiled backend')
    environment = ready.get('environment', {})
    require(str(environment.get('vllm', '')).split('+')[0] == '0.28.0' and environment.get('lmcache') == '0.5.4',
            'baseline installed versions differ')
    schedule = phases(connector, 'qualification')
    require(set(report.get('phase_observations', {})) == {p for p, _ in schedule}, 'missing/extra baseline phase counters')
    deltas, supplemental_gaps = {}, []
    for phase, visit in schedule:
        rows = [r for r in report['rows'] if r['phase'] == phase]
        observation = report['phase_observations'][phase]
        deltas[phase] = counter_delta(observation['before']['metrics'], observation['after']['metrics'])
        require(deltas[phase] == observation.get('counter_delta'), 'recorded cache deltas disagree with actual brackets')
        require(all(type(r.get('num_cached_tokens')) is int and 0 <= r['num_cached_tokens'] < len(r['prompt_ids'])
                    for r in rows), 'invalid actual engine cached-token count')
        expected = {'phase_submitted': {'phase': phase, 'visit': visit,
                        'requests': [{'id': r['id'], 'prompt_ids': r['submitted_prompt_ids']} for r in rows], 'skipped': []},
                    'phase_response': {'phase': phase, 'rows': rows, 'batch_s': observation['batch_s']},
                    'phase_observations': {'phase': phase, **observation}}
        require([r['id'] for r in rows] == [r['id'] for r in fixture['rows']], 'baseline did not submit all ready cases as one batch')
        for kind, wanted in expected.items():
            matches = [e for e in events if e.get('kind') == kind and e.get('phase') == phase]
            require(len(matches) == 1 and matches[0] == dict(kind=kind, **wanted), 'baseline durable phase evidence differs: ' + kind)
        if connector == 'lmcache':
            # The frozen protocol requires vLLM local/external counter brackets,
            # not this supplemental MP Prometheus endpoint. Never reinterpret
            # those token counters as physically transferred-byte measurements.
            for edge in ('before', 'after'):
                if (observation[edge].get('lmcache_metrics_error') or
                        not isinstance(observation[edge].get('lmcache_prometheus'), str) or
                        not observation[edge]['lmcache_prometheus'].strip()):
                    supplemental_gaps.append({'phase': phase, 'edge': edge,
                        'error': observation[edge].get('lmcache_metrics_error', 'missing scrape')})
    require(not any(e.get('kind') in ('protocol_failure', 'invalid_response', 'unfinished_rows') for e in events),
            'baseline durable journal records failure')
    local, external = CACHE_METRICS[1], CACHE_METRICS[3]
    require(deltas['cold'][local] == deltas['cold'][external] == 0, 'cold phase reused a prefix')
    reuse_required = not (connector == 'none' and fixture.get('fixture_role') == 'workload')
    expected_policy = {'schema': 'r9s-reuse-controls/2', 'retained_reuse_required': reuse_required}
    # Historical small-fixture captures retain their original positive-reuse
    # obligation. A newly acquired workload exemption must explicitly declare it.
    require((reuse_required and 'control_policy' not in report) or
            report.get('control_policy') == expected_policy, 'reuse control policy differs/missing')
    retained_observed = deltas['retained'][local] + deltas['retained'][external] > 0
    require(report.get('control_checks', {}).get('retained_reuse_observed') is retained_observed,
            'retained reuse observation contradicts raw counters')
    if reuse_required:
        require(retained_observed and any(r['num_cached_tokens'] > 0 for r in report['rows']
                if r['phase'] == 'retained'), 'no actual retained prefix reuse')
    resets = report.get('reset_attempts')
    require(type(resets) is list and [dict(kind='reset', **r) for r in resets] ==
            [e for e in events if e.get('kind') == 'reset'], 'reset journal differs')
    if connector == 'lmcache':
        require(resets and resets[-1].get('success') is True and
                deltas['external_restore'][external] > 0 and deltas['external_restore'][local] == 0 and
                any(r['num_cached_tokens'] > 0 for r in report['rows'] if r['phase'] == 'external_restore'),
                'GPU-only reset/external replay evidence failed')
    else:
        require(resets == [] and all(d[external] == 0 for d in deltas.values()), 'no-connector control used external reuse/reset')
    return {'qualified': True, 'counter_deltas': deltas, 'partial_reuse_allowed': True,
            'retained_reuse_required': reuse_required, 'retained_reuse_observed': retained_observed,
            'supplemental_mp_observability_gaps': supplemental_gaps,
            'physical_transferred_bytes_established': False,
            'retained_is_not_assumed_gpu_only': True, 'no_offload_is_not_all_resident': True}


def oracle_gate(histories, report, input_data, environment):
    require(canonical_histories(input_data) == histories['rows'], 'FP32 actual input differs from freshly extracted acquisition histories')
    require(report.get('environment') == environment and environment.get('tf32_matmul') is False and
            environment.get('tf32_cudnn') is False and environment.get('float32_matmul_precision') == 'highest' and
            environment.get('sdpa_backend') == 'EFFICIENT_ATTENTION' and
            environment.get('parameter_dtypes_before_promotion') == ['torch.float16'] and
            environment.get('parameter_dtypes_after_promotion') == ['torch.float32'], 'FP32 actual environment differs/missing')
    reduction = reduce_scores(histories, report)
    require(reduction['qualified'], 'FP32 every-token regret/identity gate failed: ' + repr(reduction.get('errors')))
    reduction['external_input_lineage_verified'] = True
    return reduction


def validate_stage(spec, base=REPO, _visited=()):
    """Pure, read-only stage reduction; absent evidence is incomplete, never run."""
    base = Path(base).resolve()
    result = {'schema': 'r9s-stage-gate/1', 'stage': spec.get('stage'), 'base': str(base), 'qualified': False,
              'status': 'incomplete', 'contexts': {}, 'missing': [], 'errors': [], 'sources': [],
              'launch_performed': False, 'known_r9r_failed_gate_unchanged': True, 'scope': SCOPE}
    sealed, files, runtime_maps, experiment_maps, installed_maps = {}, {}, {}, {}, {}

    def path(value, label):
        if type(value) is not str or not value or not (base / value).exists():
            raise FileNotFoundError(label + ': ' + str(value))
        return (base / value).resolve()

    def read(file, kind='artifact'):
        value = read_json(file)
        files[str(file)] = {'path': str(file), 'sha256': digest(file), 'kind': kind}
        return value

    def jsonl(file, kind='artifact'):
        # JSONL has no producer summary; all durable events are consumed.
        lines = file.read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        files[str(file)] = {'path': str(file), 'sha256': digest(file), 'kind': kind}
        return rows

    def checked(label, action):
        try:
            return action()
        except FileNotFoundError as exc:
            result['missing'].append({'at': label, 'error': str(exc)})
        except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            result['errors'].append({'at': label, 'error': str(exc)})
        return None

    def sealed_dir(directory):
        if directory not in sealed:
            verify(directory)
            sealed[directory] = digest(directory / 'manifest.json')
            require(not (directory / 'failure.json').exists(), 'capture records acquisition failure')
            if (directory / 'exit.json').exists():
                exits = read(directory / 'exit.json')
                require(type(exits) is dict and exits and all(type(v) is int and v == 0 for v in exits.values()),
                        'capture process exit missing/failed')

    def acquisition(entry, label):
        require(type(entry) is dict, 'missing/invalid capture descriptor')
        directory = path(entry.get('capture'), label + ' capture')
        status_path = path(entry.get('launcher'), label + ' launcher')
        require(status_path.name.endswith('.status.json'), 'launcher must name *.status.json')
        census_path = path(str(status_path)[:-len('.status.json')] + '.census.jsonl', label + ' census')
        sealed_dir(directory)
        manifest = read(directory / 'source_manifest.json')
        launcher = launcher_gate(read(status_path, 'launcher'), jsonl(census_path, 'census'), directory, base, manifest['invocation'])
        runtime_maps[label], experiment_maps[label] = source_maps(directory, manifest)
        return {'directory': directory, 'manifest': manifest, 'launcher': launcher}

    try:
        require(spec.get('schema') == 'r9s-stage-input/1' and spec.get('stage') in STAGES, 'invalid stage input schema/stage')
        require(len(_visited) <= 2, 'predecessor recursion exceeds the three declared stages')
        require(type(spec.get('contexts')) is dict and set(spec['contexts']) == {'512', '8192'}, 'stage requires exactly both contexts')
        for context in ('512', '8192'):
            cell = result['contexts'][context] = {'acquisitions': {}, 'oracles': {}}
            source = spec['contexts'][context]
            fixture_path = checked(context + '.fixture', lambda: path(source.get('fixture'), 'fixture'))
            fixture = None
            if fixture_path:
                def load_fixture():
                    sealed_dir(fixture_path.parent)
                    fx = read(fixture_path)
                    cell['fixture'] = fixture_gate(fx, spec['stage'], int(context))
                    return fx
                fixture = checked(context + '.fixture', load_fixture)
            records, histories, reports = {}, {}, {}
            for group in ('acquisitions', 'oracles'):
                offered = source.get(group, {})
                require(type(offered) is dict and not set(offered).difference(KINDS), 'unknown acquisition kind')
                for kind in KINDS:
                    label = context + '.' + group + '.' + kind
                    if kind not in offered:
                        result['missing'].append({'at': label, 'error': 'descriptor absent'})
                        continue
                    record = checked(label, lambda: acquisition(offered[kind], label))
                    if record is None:
                        continue
                    records[(group, kind)] = record
                    cell[group][kind] = {'capture': str(record['directory']), 'launcher': record['launcher']}
            if fixture is None:
                continue
            for kind in KINDS:
                record = records.get(('acquisitions', kind))
                if not record:
                    continue
                directory = record['directory']
                def extract():
                    report = read(directory / ('reference.json' if kind == 'reference' else 'client_report.json'))
                    extractor = extract_reference if kind == 'reference' else extract_public if kind == 'public' else extract_incumbent
                    bound = extractor(fixture, report)
                    reports[kind] = report
                    if kind == 'public' and spec['stage'] != 'calibration':
                        require(report.get('lifetime_policy') == 'close_after_final_response',
                                'public confirmation/workload must close each completed session before the next restore')
                    if kind == 'reference':
                        require(report.get('environment', {}).get('dtype') == 'torch.float16' and
                                report['environment'].get('attention') == 'sdpa', 'cached native actual environment differs')
                    if kind.startswith('incumbent_'):
                        cell['acquisitions'][kind]['controls'] = incumbent_gate(fixture, report,
                            read(directory / 'ready.json'), jsonl(directory / 'events.jsonl'), kind.removeprefix('incumbent_'))
                        cleanup = read(directory / 'worker_cleanup.json')
                        require(cleanup.get('engine_shutdown') is True and not cleanup.get('engine_shutdown_error') and
                                read(directory / 'owned_cleanup.json').get('remaining_descendants') == {}, 'baseline cleanup failed')
                        require(not (directory / 'worker_request_failure.json').exists(), 'baseline worker request failure')
                        installed = read(directory / 'incumbent_source_manifest.json')['files']
                        mapping = {e['file']: e['sha256'] for e in installed}
                        require(mapping and len(mapping) == len(installed) and all(
                            (directory / e['file']).resolve().is_relative_to(directory) and
                            digest(directory / e['file']) == e['sha256'] for e in installed), 'baseline installed-source capture differs')
                        installed_maps[context + '.' + kind] = mapping
                    cell['acquisitions'][kind]['histories_sha256'] = bound['histories_sha256']
                    return bound
                bound = checked(context + '.acquisitions.' + kind, extract)
                if bound:
                    histories[kind] = bound
            if 'public' in histories and 'reference' in histories:
                public_dir = records[('acquisitions', 'public')]['directory']
                ref_dir = records[('acquisitions', 'reference')]['directory']
                cell['acquisitions']['public']['controls'] = checked(context + '.public_controls', lambda:
                    public_gate(fixture, reports['public'], reports['reference'], read(public_dir / 'observations.json'),
                                read(public_dir / 'integrity.json'), compare_vectors(public_dir, ref_dir, fixture)))
            for kind in KINDS:
                record = records.get(('oracles', kind))
                if record is None or kind not in histories:
                    continue
                directory = record['directory']
                def score():
                    report = read(directory / 'scores.json')
                    inputs = read(directory / 'input.json')
                    candidates = [e for e in record['manifest']['files'] if e['sha256'] == report.get('input_file_sha256')]
                    require(any(read(directory / e['file']) == inputs for e in candidates), 'FP32 input not bound to source-captured bytes')
                    return oracle_gate(histories[kind], report, inputs, read(directory / 'environment.json'))
                cell['oracles'][kind]['reduction'] = checked(context + '.oracles.' + kind, score)
        require(not runtime_maps or all(m == next(iter(runtime_maps.values())) for m in runtime_maps.values()),
                'captured Djinn runtime changed across matching stage')
        if spec['stage'] != 'calibration':
            require(not experiment_maps or all(m == next(iter(experiment_maps.values())) for m in experiment_maps.values()),
                    'experiment Python sources changed after the pre-confirmation freeze')
        require(not installed_maps or all(m == next(iter(installed_maps.values())) for m in installed_maps.values()),
                'installed baseline sources changed across matching stage')
        if spec['stage'] == 'calibration':
            require(spec.get('previous_gate') is None, 'calibration cannot have a predecessor')
        else:
            def previous_gate():
                previous = path(spec.get('previous_gate'), 'previous stage gate')
                require(str(previous) not in _visited, 'cyclic predecessor gate')
                sealed_dir(previous)
                prior_report = read(previous / 'stage_gate.json')
                prior_input = read(previous / 'input.json')
                expected_stage = 'calibration' if spec['stage'] == 'confirmation' else 'confirmation'
                require(prior_report.get('schema') == 'r9s-stage-gate/1' and
                        prior_report.get('stage') == prior_input.get('stage') == expected_stage and
                        prior_report.get('base') == str(base), 'wrong predecessor stage/schema/base')
                reduced = validate_stage(prior_input, base, _visited + (str(previous),))
                if reduced['missing']:
                    raise FileNotFoundError('predecessor cannot be recomputed: ' + repr(reduced['missing']))
                require(reduced['qualified'] and prior_report.get('qualified') is True,
                        'predecessor failed independent re-reduction')
                for row in reduced['sources']:
                    files[row['path']] = row
                if spec['stage'] == 'workload':
                    for kind, maps in (('runtime', runtime_maps), ('experiment', experiment_maps),
                                       ('installed_baseline', installed_maps)):
                        prior_ids = set(reduced['source_identities'][kind].values())
                        require(all(identity(m) in prior_ids for m in maps.values()),
                                'source changed from confirmation through workload: ' + kind)
                return {'capture': str(previous), 'stage': expected_stage, 'recomputed_qualified': True,
                        'manifest_sha256': digest(previous / 'manifest.json')}
            result['previous_gate'] = checked('previous_gate', previous_gate)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        result['errors'].append({'at': 'stage', 'error': str(exc)})
    for directory, sha in sealed.items():
        checked('post-read seal ' + str(directory), lambda: (verify(directory), require(digest(directory / 'manifest.json') == sha,
                                                                                     'capture manifest changed during reduction')))
    for file in files.values():
        checked('post-read source ' + file['path'], lambda: require(digest(file['path']) == file['sha256'], 'source changed during reduction'))
    result['sources'] = list(files.values())
    result['capture_manifests'] = {str(p): sha for p, sha in sealed.items()}
    result['source_identities'] = {'runtime': {k: identity(v) for k, v in runtime_maps.items()},
                                   'experiment': {k: identity(v) for k, v in experiment_maps.items()},
                                   'installed_baseline': {k: identity(v) for k, v in installed_maps.items()}}
    result['status'] = 'failed' if result['errors'] else 'incomplete' if result['missing'] else 'passed'
    result['qualified'] = result['status'] == 'passed'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=REPO)
    args = parser.parse_args()
    input_digest = digest(args.input)
    spec = read_json(args.input)
    result = validate_stage(spec, args.base)
    extras = [args.input] + [Path(r['path']) for r in result['sources'] if r['kind'] in ('launcher', 'census')]
    out = capture(args.out, extra=extras)
    try:
        copied = {e['original']: e['sha256'] for e in read_json(out / 'source_manifest.json')['files']}
        require(copied.get(str(args.input.resolve())) == input_digest, 'stage input changed before capture')
        for row in result['sources']:
            if row['kind'] in ('launcher', 'census') and copied.get(row['path']) != row['sha256']:
                result['errors'].append({'at': row['path'], 'error': 'launcher evidence changed before final capture'})
                result.update(status='failed', qualified=False)
        write_json(out / 'input.json', spec)
        write_json(out / 'stage_gate.json', result)
        print(json.dumps({'stage': result['stage'], 'status': result['status'], 'qualified': result['qualified'],
                          'missing': len(result['missing']), 'errors': len(result['errors']), 'launch_performed': False}))
        return 0 if result['qualified'] else 2 if result['status'] == 'failed' else 3
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
