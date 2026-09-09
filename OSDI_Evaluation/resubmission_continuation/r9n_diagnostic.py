"""R9-N one-case placement qualification; no timing or application-value verdict.

Reuse the actual public lifecycle and informed NN worker. New work here is the
prospective scope/source binding and independent physical-alias/resource gate.
"""
import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import shlex

from evidence import REPO, RUNTIME_SOURCES, digest, seal, snapshot, verify, write_json

HERE = Path(__file__).resolve().parent
ROOT = REPO / 'artifacts/resubmission'
PARENT_SCOPE = ROOT / '20260907_r9_4_scope_v1'
REFERENCE = ROOT / '20260907_r9_4_reference_v2'
GIB = 1024 ** 3
RING_BYTES = 42682716160
RING_GIB = RING_BYTES / GIB
ALIAS_NAMES = {'model.decoder.embed_tokens.weight', 'lm_head.weight'}
COPY_OPERATIONS = {'donor', 'capture', 'B', 'identity',
                   'donor_all_channels', 'donor_first_half_channels'}
CONFIG_ORDER = ('djinn_original_tail32_one', 'nn_tail33',
                'djinn_separate_tail33_head_streamed', 'djinn_exact_tail33_one')
EXECUTION_FILES = {
    'comparison_run.py', 'comparison_reduce.py', 'differentiation_compare.py',
    'public.py', 'allocator_observer.py', 'headroom_observations.py',
    'residency_audit.py', 'residency_nnsight_backend.py',
    'nnsight_backend.py', 'nnsight_qualification.py', 'improved_nnsight_backend.py',
    'attribution_policy.py', 'attribution_audit.py', 'optimized_lifecycle_audit.py',
    'host_telemetry.py', 'evidence.py', 'run_guarded.py', 'execute_frozen_commands.py',
    'r9n_diagnostic.py', 'resident_view_observation.py',
}


def load(path):
    return json.loads(Path(path).read_text())


def protocol():
    p = copy.deepcopy(load(HERE / 'headroom_protocol.json'))
    base = p['configurations']['opt']
    original = copy.deepcopy(base['djinn_tail32_one'])
    original.update(expected_resident_aliases='separate', expected_lm_head_resident=True,
                    qualification_case_ids=[0])
    original['worker_environment']['DJINN_RING_RESIDENT_ALIASES'] = 'separate'
    separate, exact = copy.deepcopy(original), copy.deepcopy(original)
    for spec, mode in ((separate, 'separate'), (exact, 'exact')):
        spec['worker_environment'].update(
            GENIE_VMU_TEXT_CAP_GB=str(RING_GIB), GENIE_VMU_RING_BUFFER_GB=str(RING_GIB),
            DJINN_RING_RESIDENT_ALIASES=mode)
        spec.update(expected_text_cap_gib=RING_GIB, expected_ring_gib=RING_GIB,
                    resident_layer_count=33, expected_resident_aliases=mode,
                    expected_lm_head_resident=mode == 'exact', qualification_case_ids=[0])
    nn = copy.deepcopy(base['nn_tail33'])
    nn['qualification_case_ids'] = [0]
    p.update(packet='R9-N', initial_blocks=1, measured_case_ids=[0],
             configurations={'opt': dict(zip(CONFIG_ORDER, (original, nn, separate, exact)))},
             arm_orders={'opt': [list(CONFIG_ORDER)]}, contrasts={'opt': []},
             status='prospective case-0/cut-27 physical-placement diagnostic; not timed evidence',
             qualification='Exactly one unchanged original development case and cut per arm; all six exact full outputs, actual copies, actual resident views, complete startup allocator peaks.',
             decision='Stop on any failed acquisition or independent assertion. No pilot, layout sweep, application-quality or publication conclusion is authorized by this qualification.',
             warmup='No warmup in this qualification. First donor includes Djinn registration; instrumented elapsed times are not performance comparisons.',
             numerical_contract='Original OPT fp16/eager exact six full outputs; no changed model, token ids, precision, tolerance or output contract.',
             setup='Allocator observation begins before worker/model construction; keep loading-inclusive host HWM and setup separate. PyTorch coverage is not all driver memory.')
    p['worker_environment_defaults']['DJINN_RING_RESIDENT_ALIASES'] = 'separate'
    return p


def derived_scope_checks(parent_protocol, parent_cases, parent_env, child_protocol, child_cases, child_env):
    expected = copy.deepcopy(parent_protocol)
    expected['cuts_zero_based'] = [27]
    expected['case_ids'] = [0]
    candidates = [c for c in parent_cases if c['id'] == 0]
    return {'unique_original_case': len(candidates) == 1,
            'protocol_only_restricts_case_and_cut': child_protocol == expected,
            'case_unchanged': len(candidates) == 1 and child_cases == candidates,
            'environment_unchanged': child_env == parent_env}


def source_binding(capture, *, require=True, current=False):
    """Manifest claims alone are insufficient; verify each copied source byte."""
    entries = load(capture / 'source_manifest.json')['files']
    originals = [e['original'] for e in entries]
    if not originals or len(set(originals)) != len(originals):
        raise ValueError('empty/duplicate source identity')
    internal, external = {}, {}
    for e in entries:
        name = e['original']
        is_external = '/site-packages/' in name
        is_internal = Path(name).name in EXECUTION_FILES or '/djinn/' in name
        if not (is_internal or is_external):
            continue
        copied = capture / e['file']
        if (not copied.resolve().is_relative_to(capture.resolve()) or
                not copied.is_file() or copied.stat().st_size != e['bytes'] or
                digest(copied) != e['sha256']):
            raise ValueError('copied execution-source identity mismatch')
        if current and (not Path(name).is_file() or digest(name) != e['sha256']):
            raise ValueError('live execution-source drift: ' + name)
        (external if is_external else internal)[name] = e['sha256']
    if require:
        required = EXECUTION_FILES | {p.name for p in RUNTIME_SOURCES}
        if not required <= {Path(n).name for n in internal}:
            raise ValueError('missing required execution source')
    return {'sources': internal, 'external_sources': external}


def validate_scope(scope):
    verify(scope)
    derivation = load(scope / 'derivation.json')
    if Path(derivation['parent']).resolve() != PARENT_SCOPE.resolve():
        raise ValueError('wrong original scope')
    verify(PARENT_SCOPE)
    if derivation['manifest_sha256'] != digest(PARENT_SCOPE / 'manifest.json'):
        raise ValueError('parent scope identity drift')
    checks = derived_scope_checks(
        load(PARENT_SCOPE / 'protocol.json'), load(PARENT_SCOPE / 'cases.json'),
        load(PARENT_SCOPE / 'environment.json'), load(scope / 'protocol.json'),
        load(scope / 'cases.json'), load(scope / 'environment.json'))
    if not all(checks.values()):
        raise ValueError('scope derivation changes the selected operation')
    return checks


def frozen_source_checks(frozen, gates, arms):
    """Common acquisition code is not necessarily the CPU-qualified code."""
    return {'cpu_sources_equal_freeze': bool(gates) and all(
                b['sources'] == frozen['sources'] for b in gates),
            'acquisition_sources_equal_freeze': bool(arms) and all(
                b['sources'] == frozen['sources'] for b in arms),
            'incumbent_sources_equal_freeze': bool(frozen['external_sources']) and
                any(b['external_sources'] for b in arms) and all(
                    b['external_sources'] == frozen['external_sources']
                    for b in arms if b['external_sources'])}


def freeze(a):
    gates, tests = [], set()
    for path in a.cpu_gates:
        verify(path)
        result = load(path / 'command.json')
        if result['returncode'] != 0 or result.get('cuda_visible_devices') != '' or result.get('host_lock') != 'exclusive':
            raise ValueError('failed/unisolated CPU gate')
        source_binding(path, current=True)
        tests.update(Path(v.split('::', 1)[0]).name for v in result['command'])
        gates.append({'path': str(path.resolve()), 'manifest_sha256': digest(path / 'manifest.json')})
    required = {'test_r9n_diagnostic.py', *a.required_test}
    if not required <= tests:
        raise ValueError('missing named CPU tests: ' + repr(sorted(required - tests)))
    if not a.tag.isalnum():
        raise ValueError('simple fresh tag required')
    verify(PARENT_SCOPE); verify(REFERENCE)
    scope = snapshot(a.scope_out)
    parent = load(PARENT_SCOPE / 'protocol.json')
    parent['cuts_zero_based'] = [27]; parent['case_ids'] = [0]
    write_json(scope / 'protocol.json', parent)
    write_json(scope / 'cases.json', [c for c in load(PARENT_SCOPE / 'cases.json') if c['id'] == 0])
    write_json(scope / 'environment.json', load(PARENT_SCOPE / 'environment.json'))
    write_json(scope / 'derivation.json', {'parent': str(PARENT_SCOPE),
        'manifest_sha256': digest(PARENT_SCOPE / 'manifest.json'),
        'changes': ['protocol.cuts_zero_based=[27]', 'protocol.case_ids=[0]', 'cases=original case 0 only']})
    seal(scope); validate_scope(scope)
    p = protocol()
    from comparison_run import incumbent_sources
    out = snapshot(a.out, incumbent_sources(p['configurations']['opt']['nn_tail33']))
    protocol_path = out.resolve() / 'r9n_protocol.json'
    write_json(protocol_path, p)
    write_json(out / 'gate.json', gates)
    write_json(out / 'inputs.json', {key: {'path': str(path.resolve()),
        'manifest_sha256': digest(path / 'manifest.json')}
        for key, path in (('scope', scope), ('reference', REFERENCE))})
    jobs = []
    for name in CONFIG_ORDER:
        config = p['configurations']['opt'][name]
        capture_name = f'20260908_r9n_qualify_opt_{name}_b0_{a.tag}'
        capture = ROOT / capture_name
        if capture.exists():
            raise ValueError('capture already exists: ' + str(capture))
        command = ['../.venv-a40-py311/bin/python',
            'OSDI_Evaluation/resubmission_pilot/run_guarded.py', '--exclusive-host',
            '--timeout', '3000', '--log', str(ROOT / f'20260908_r9n_gpu_logs_{a.tag}' / (capture_name + '.log')),
            '--', '../.venv-a40-py311/bin/python', str(HERE / 'comparison_run.py'), 'run',
            '--protocol', str(protocol_path), '--arm', config['arm'], '--configuration', name,
            '--mode', 'qualify', '--block', '0', '--scope', str(scope.resolve()),
            '--reference', str(REFERENCE), '--out', str(capture)]
        jobs.append({'name': capture_name, 'capture': str(capture), 'model': 'opt',
            'configuration': name, 'arm': config['arm'], 'block': 0,
            'cmd': 'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ' + shlex.join(command)})
    write_json(out / 'planned_commands.json', jobs)
    print(json.dumps({'jobs': len(jobs), 'campaign': str(out), 'scope': str(scope),
                      'status': 'frozen; no acquisition executed; campaign seals on completion'}))


def cumulative_checks(row, *, djinn, ceiling=40 * GIB):
    r = row['resources']
    if not djinn:
        value = r.get('cuda_peak_allocated')
        return {'baseline_cumulative_peak': type(value) is int and 0 < value <= ceiling}
    fields = ('cumulative_peak_allocated', 'cumulative_peak_reserved', 'observed_resets')
    typed = all(type(r.get(k)) is int and r[k] >= 0 for k in fields)
    operations = row.get('execution', {})
    peaks = [e.get('cuda_peak_allocated') for e in operations.values()]
    peak_valid = (set(operations) == COPY_OPERATIONS and
                  all(type(v) is int and v > 0 for v in peaks))
    return {'typed_cumulative': typed,
            'coverage_before_worker': r.get('coverage') == 'installed-before-worker-construction; PyTorch device-0 allocator',
            'operation_peak_coverage': peak_valid,
            'startup_ceiling': typed and 0 < r['cumulative_peak_allocated'] <= ceiling,
            'earlier_peak_not_erased': typed and peak_valid and
                r['cumulative_peak_allocated'] >= max([r.get('cuda_peak_allocated', 0), r.get('cuda_allocated', 0)] + peaks),
            'reserved_consistent': typed and r['cumulative_peak_reserved'] >= r['cumulative_peak_allocated'] and
                r['cumulative_peak_reserved'] >= r.get('cuda_reserved', 0)}


def alias_checks(event, spec):
    """Count observed allocation views, not the producer's saved-byte claim.

    resident_views are real ring allocation views; binding offsets independently
    observe current module Parameters. In separate mode tied Parameters may both
    point to either legal duplicate allocation; that is not unique allocation.
    """
    layout = event.get('ring_layout', {})
    rows = event.get('resident_views')
    mode = spec['expected_resident_aliases']
    checks = {'alias_policy': layout.get('resident_aliases') == mode,
              'observed_views_present': isinstance(rows, list) and bool(rows)}
    if not checks['observed_views_present']:
        return checks
    names = [r.get('name') for r in rows]
    head_resident = spec.get('expected_lm_head_resident', True)
    wanted_aliases = ALIAS_NAMES if head_resident else {'model.decoder.embed_tokens.weight'}
    checks['names_unique_and_alias_present'] = (len(set(names)) == len(names) and
        set(names) & ALIAS_NAMES == wanted_aliases)
    if not checks['names_unique_and_alias_present']:
        return checks
    by_name = {r['name']: r for r in rows}
    valid = all(type(r.get('offset_bytes')) is int and r['offset_bytes'] >= 0 and
        type(r.get('bytes')) is int and r['bytes'] > 0 and
        type(r.get('binding_offset_bytes')) is int and r['binding_offset_bytes'] >= 0 and
        r.get('allocation_storage_is_ring') is True and r.get('binding_storage_is_ring') is True and
        r.get('contiguous') is True and isinstance(r.get('shape'), list) and
        isinstance(r.get('stride'), list) and r.get('dtype') == 'torch.float16' and
        all(type(n) is int and n > 0 for n in r['shape']) and
        2 * math.prod(r['shape']) == r['bytes'] and
        r.get('binding_shape') == r['shape'] and r.get('binding_stride') == r['stride'] and
        r.get('binding_dtype') == r['dtype'] and r.get('binding_bytes') == r['bytes']
        for r in rows)
    checks['actual_ring_views_typed'] = valid
    if not valid:
        return checks
    def key(r):
        return (r['offset_bytes'], r['bytes'], tuple(r['shape']), tuple(r['stride']), r['dtype'])
    def geometry(r):
        return (r['bytes'], r['shape'], r['stride'], r['dtype'])
    alias_rows = [by_name[n] for n in sorted(wanted_aliases)]
    legal_alias_offsets = {r['offset_bytes'] for r in alias_rows}
    checks['tie_geometry_equal'] = not head_resident or geometry(alias_rows[0]) == geometry(alias_rows[1])
    checks['tie_physical_layout'] = len(legal_alias_offsets) == (1 if mode == 'exact' or not head_resident else 2)
    if not head_resident:
        # Resident embedding and streamed output are one Parameter. Between
        # requests the actual binding may be the previous head's staging view;
        # the existing pre-hook restores the embedding before the next full pass.
        offsets = event.get('streaming_slot_offsets', [])
        checks['observed_head_slot'] = (len(offsets) == 1 and type(offsets[0]) is int and
            offsets[0] == layout.get('resident_footprint_bytes') and
            offsets[0] + alias_rows[0]['bytes'] <= event.get('ring_capacity_bytes', -1))
        if checks['observed_head_slot']:
            legal_alias_offsets.add(offsets[0])
    checks['module_bindings_use_legal_views'] = all(
        r['binding_offset_bytes'] in (legal_alias_offsets if r['name'] in ALIAS_NAMES else {r['offset_bytes']})
        for r in rows)
    keys = {key(r) for r in rows}
    unique = sum(k[1] for k in keys)
    logical = sum(r['bytes'] for r in rows)
    pairs = [(a, b) for i, a in enumerate(rows) for b in rows[i + 1:]
             if max(a['offset_bytes'], b['offset_bytes']) <
                min(a['offset_bytes'] + a['bytes'], b['offset_bytes'] + b['bytes'])]
    checks['no_unexpected_overlap'] = all(
        mode == 'exact' and {a['name'], b['name']} == ALIAS_NAMES and key(a) == key(b)
        for a, b in pairs)
    footprint = layout.get('resident_footprint_bytes', -1)
    checks['views_inside_resident_extent'] = all(r['offset_bytes'] + r['bytes'] <= footprint for r in rows)
    checks['logical_payload_reconciles'] = layout.get('resident_weight_bytes') == logical
    checks['unique_payload_reconciles'] = layout.get('resident_unique_weight_bytes') == unique
    checks['savings_reconciles'] = layout.get('resident_alias_saved_bytes') == logical - unique == (
        alias_rows[0]['bytes'] if mode == 'exact' else 0)
    alias_map = layout.get('resident_alias_map')
    checks['alias_map'] = (alias_map == {} if mode == 'separate' else
        isinstance(alias_map, dict) and len(alias_map) == 1 and
        set(alias_map) | set(alias_map.values()) == ALIAS_NAMES)
    return checks


def expected_blocks(spec, g):
    count = spec['resident_layer_count']
    result = []
    for b in g['blocks']:
        name = b['name']
        if name.startswith('model.decoder.layers.'):
            resident = int(name.rsplit('.', 1)[1]) >= 48 - count
        elif name == 'lm_head':
            resident = spec['expected_lm_head_resident']
        else:
            resident = True
        result.append(dict(b, resident=resident))
    return result


def block_checks(event, spec, g, *, suffix, cut=27):
    """Named non-layer output head is a legal suffix copy, not a layer index."""
    blocks = expected_blocks(spec, g)
    wanted = Counter((b['index'], b['bytes']) for b in blocks if not b['resident'] and
        (not suffix or b['name'] == 'lm_head' or
         b['name'].startswith('model.decoder.layers.') and int(b['name'].rsplit('.', 1)[1]) > cut))
    actual = Counter((c['block'], c['bytes']) for c in event.get('copies', []))
    layout = event.get('ring_layout', {})
    capacity = int(spec['expected_ring_gib'] * GIB)
    slot_bytes = max(b['bytes'] for b in g['blocks'])
    completion = event.get('copy_completions', [])
    views = event.get('resident_views', [])
    expected_names = {}
    for b in blocks:
        if not b['resident']:
            continue
        if b['name'].startswith('model.decoder.layers.'):
            expected_names.update({b['name'] + '.' + module + '.' + name: size
                                  for module, name, size in g['template']})
        elif b['name'] == 'model.decoder.final_layer_norm':
            expected_names.update({b['name'] + '.' + n: b['bytes'] // 2 for n in ('weight', 'bias')})
        else:
            expected_names[b['name'] + '.weight'] = b['bytes']
    return {'exact_named_blocks': event.get('ring_blocks') == blocks,
        'ring_capacity': event.get('ring_capacity_bytes') == capacity,
        'one_exact_slot': event.get('ring_slots') == 1 and layout.get('slot_capacity_bytes') == slot_bytes,
        'staging_bytes': layout.get('staging_bytes') == slot_bytes,
        'observed_slot_offset': event.get('streaming_slot_offsets') == [layout.get('resident_footprint_bytes')],
        'ledger_covers_capacity': sum(layout.get(k, -1) for k in
            ('resident_footprint_bytes', 'staging_bytes', 'unused_bytes')) == capacity and layout.get('unused_bytes', -1) >= 0,
        'resident_logical_payload': layout.get('resident_weight_bytes') == sum(b['bytes'] for b in blocks if b['resident']),
        'tail_policy': layout.get('residency_policy') == 'tail_layers',
        'actual_copy_multiset': actual == wanted,
        'copy_counter_bytes': event.get('weight_bytes') == sum(size * n for (_, size), n in wanted.items()),
        'copy_completion': len(completion) == sum(actual.values()) and all(v is True for v in completion),
        'all_resident_named_views': len(views) == len(expected_names) and
            {v.get('name'): v.get('bytes') for v in views} == expected_names,
        'private_budgets_observed': all(type(event.get(k)) is int and event[k] > 0
            for k in ('data_capacity_bytes', 'stack_capacity_bytes'))}


def extra_checks(raw, spec):
    result = {}
    for row in raw['rows']:
        prefix = str(row['serial']) + ':'
        result.update({prefix + k: v for k, v in cumulative_checks(row, djinn=spec['arm'] == 'djinn').items()})
        if spec['arm'] == 'djinn':
            for name, event in row['execution'].items():
                result.update({prefix + name + ':' + k: v for k, v in alias_checks(event, spec).items()})
    return result


def negative_controls(raw, spec):
    if not all(extra_checks(raw, spec).values()):
        raise ValueError('mutation control is not passing')
    names = (['missing_cumulative', 'startup_over_budget', 'low_cumulative',
              'missing_views', 'invent_savings', 'bad_binding', 'unexpected_overlap', 'alias_policy']
             if spec['arm'] == 'djinn' else ['baseline_over_budget'])
    results = []
    for name in names:
        mutant = copy.deepcopy(raw); row = mutant['rows'][0]
        event = row['execution']['capture']
        if name == 'missing_cumulative': row['resources'].pop('cumulative_peak_allocated')
        elif name == 'startup_over_budget': row['resources']['cumulative_peak_allocated'] = 41 * GIB
        elif name == 'low_cumulative': row['resources']['cumulative_peak_allocated'] = 1
        elif name == 'missing_views': event.pop('resident_views')
        elif name == 'invent_savings': event['ring_layout']['resident_alias_saved_bytes'] += 1
        elif name == 'bad_binding': event['resident_views'][0]['binding_offset_bytes'] = RING_BYTES
        elif name == 'unexpected_overlap':
            untied = [r for r in event['resident_views'] if r['name'] not in ALIAS_NAMES]
            untied[1]['offset_bytes'] = untied[0]['offset_bytes']
        elif name == 'alias_policy': event['ring_layout']['resident_aliases'] = 'unknown'
        else: row['resources']['cuda_peak_allocated'] = 41 * GIB
        try: rejected = not all(extra_checks(mutant, spec).values())
        except (KeyError, TypeError, ValueError): rejected = True
        results.append({'mutation': name, 'rejected': rejected})
    return results


def audit(a):
    from attribution_audit import campaign_audit
    from comparison_reduce import campaign_checks, reduce_arm
    from differentiation_compare import reduce_nn
    from residency_audit import geometry, check_nn_event, nn_placement_checks
    verify(a.campaign)
    frozen = source_binding(a.campaign)
    gate_bindings = []
    for identity in load(a.campaign / 'gate.json'):
        gate = Path(identity['path']); verify(gate)
        if digest(gate / 'manifest.json') != identity['manifest_sha256']:
            raise ValueError('frozen CPU gate identity drift')
        command = load(gate / 'command.json')
        if command['returncode'] != 0 or command.get('cuda_visible_devices') != '' or command.get('host_lock') != 'exclusive':
            raise ValueError('failed/unisolated frozen CPU gate')
        gate_bindings.append(source_binding(gate))
    p = load(a.campaign / 'r9n_protocol.json')
    if p != protocol():
        raise ValueError('unrecognized prospective protocol')
    inputs = load(a.campaign / 'inputs.json')
    if set(inputs) != {'scope', 'reference'}:
        raise ValueError('missing input binding')
    scope = Path(inputs['scope']['path']); validate_scope(scope); verify(REFERENCE)
    if Path(inputs['reference']['path']).resolve() != REFERENCE.resolve():
        raise ValueError('wrong independent reference')
    for info in inputs.values():
        if digest(Path(info['path']) / 'manifest.json') != info['manifest_sha256']:
            raise ValueError('frozen input drift')
    jobs = load(a.campaign / 'planned_commands.json')
    if [j['configuration'] for j in jobs] != list(CONFIG_ORDER):
        raise ValueError('missing/duplicate/reordered configurations')
    captures = [Path(j['capture']) for j in jobs]
    guards = campaign_audit(a.campaign, captures)
    g = geometry(); pairs = []
    for job, capture in zip(jobs, captures):
        verify(capture)
        if load(capture / 'comparison_protocol.json') != p or load(capture / 'inputs.json') != inputs:
            raise ValueError('acquisition protocol/input mismatch')
        command = shlex.split(job['cmd'])
        for option, expected in (('--protocol', str((a.campaign / 'r9n_protocol.json').resolve())),
                ('--scope', str(scope.resolve())), ('--reference', str(REFERENCE)),
                ('--arm', p['configurations']['opt'][job['configuration']]['arm']),
                ('--configuration', job['configuration']), ('--mode', 'qualify'), ('--block', '0'),
                ('--out', str(capture))):
            if command.count(option) != 1 or command[command.index(option) + 1] != expected:
                raise ValueError('frozen command/configuration mismatch')
        binding = source_binding(capture)
        spec = p['configurations']['opt'][job['configuration']]
        if spec['arm'] != 'djinn' and not binding['external_sources']:
            raise ValueError('missing actual incumbent sources')
        arm, raw = (reduce_arm(capture, mutations=True) if spec['arm'] == 'djinn'
                    else reduce_nn(capture))
        if raw['configuration'] != job['configuration'] or raw['mode'] != 'qualify' or raw['block'] != 0:
            raise ValueError('returned configuration mismatch')
        checks = extra_checks(raw, spec)
        if spec['arm'] != 'djinn':
            placement = load(capture / 'ready.json')['placement']
            checks.update(nn_placement_checks(placement, spec, g, 'opt', 'qualify'))
        copy_mutations = []
        for row in raw['rows']:
            for name, event in row['execution'].items():
                kwargs = dict(spec=spec, g=g, cut=row['cut'], suffix=name not in ('donor', 'capture', 'B'))
                checker = ((lambda e: block_checks(e, **kwargs)) if spec['arm'] == 'djinn' else
                    (lambda e: check_nn_event(e, mode='qualify', kind='opt', **kwargs)))
                result = checker(event)
                checks.update({f'{row["serial"]}:{name}:copy:{k}': v for k, v in result.items()})
                if not all(result.values()):
                    continue
                bad = copy.deepcopy(event)
                if spec['arm'] == 'djinn':
                    bad['copies'].append({'block': 0, 'bytes': 1})
                else:
                    bad['offload_observation']['copies'].append(
                        {'module': 'model.decoder.layers.0.fc1', 'name': 'weight', 'bytes': 1, 'source_pinned': True})
                copy_mutations.append({'operation': name, 'mutation': 'invent_prefix_copy',
                                       'rejected': not all(checker(bad).values())})
        controls = negative_controls(raw, spec) if all(checks.values()) else []
        controls += copy_mutations
        arm.update(binding, r9n_checks=checks, r9n_mutations=controls)
        arm['qualified'] = arm['qualified'] and all(checks.values()) and bool(controls) and all(c['rejected'] for c in controls)
        pairs.append((arm, raw))
    checks = campaign_checks(pairs, p)
    checks.update(frozen_source_checks(frozen, gate_bindings, [arm for arm, _ in pairs]))
    private_budgets = {(event.get('data_capacity_bytes'), event.get('stack_capacity_bytes'))
        for arm, raw in pairs if arm['arm'] == 'djinn'
        for row in raw['rows'] for event in row['execution'].values()}
    checks.update(guards=all(guards['checks'].values()),
        common_current_execution_sources=len({json.dumps(x['sources'], sort_keys=True) for x, _ in pairs}) == 1,
        common_actual_private_budgets=len(private_budgets) == 1 and
            all(type(x) is int and x > 0 for pair in private_budgets for x in pair))
    out = snapshot(a.out)
    report = {'qualified': all(checks.values()), 'checks': checks,
        'arms': [arm for arm, _ in pairs], 'campaign': guards, 'geometry_inputs': g['inputs'],
        'inputs': inputs, 'latency_claim': False, 'application_value_claim': False,
        'scope': 'One original development case, cut 27, exact six-output physical placement qualification. Cold/instrumented timings are not comparative performance evidence; no held-out or general capacity claim.'}
    write_json(out / 'summary.json', report); seal(out)
    print(json.dumps({'qualified': report['qualified'], 'checks': checks,
                      'bad': [x['configuration'] for x, _ in pairs if not x['qualified']]}))
    return 0 if report['qualified'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest='action', required=True)
    f = subs.add_parser('freeze')
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--scope-out', type=Path, required=True)
    f.add_argument('--cpu-gates', type=Path, nargs='+', required=True)
    f.add_argument('--required-test', action='append', default=[])
    f.add_argument('--tag', default='v1')
    r = subs.add_parser('audit')
    r.add_argument('--campaign', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    return freeze(a) if a.action == 'freeze' else audit(a)


if __name__ == '__main__':
    raise SystemExit(main())
