"""CPU-only nonvacuity for N scope, source, alias allocation and startup gates."""
import copy
import json
from pathlib import Path

import pytest

from evidence import digest
from r9n_diagnostic import (ALIAS_NAMES, CONFIG_ORDER, COPY_OPERATIONS, GIB,
    RING_BYTES, alias_checks, block_checks, expected_blocks, cumulative_checks, derived_scope_checks,
    extra_checks, frozen_source_checks, negative_controls, protocol, source_binding)


def view(name, offset):
    return {'name': name, 'offset_bytes': offset, 'bytes': 8,
        'shape': [4], 'stride': [1], 'dtype': 'torch.float16', 'contiguous': True,
        'allocation_storage_is_ring': True, 'binding_offset_bytes': offset,
        'binding_storage_is_ring': True, 'binding_shape': [4],
        'binding_stride': [1], 'binding_dtype': 'torch.float16', 'binding_bytes': 8}


def passing_alias(mode):
    names = sorted(ALIAS_NAMES)
    rows = [view(names[0], 0), view(names[1], 0 if mode == 'exact' else 8),
            view('model.decoder.layers.47.fc1.weight', 16),
            view('model.decoder.layers.47.fc2.weight', 24)]
    # The separate control shares Parameter identity, not allocation identity.
    # Both actual module bindings may use the second legal allocation.
    if mode == 'separate':
        rows[0]['binding_offset_bytes'] = rows[1]['binding_offset_bytes'] = 8
    event = {'resident_views': rows, 'ring_layout': {
        'resident_aliases': mode, 'resident_weight_bytes': 32,
        'resident_unique_weight_bytes': 24 if mode == 'exact' else 32,
        'resident_alias_saved_bytes': 8 if mode == 'exact' else 0,
        'resident_footprint_bytes': 32,
        'resident_alias_map': {names[1]: names[0]} if mode == 'exact' else {}}}
    return event, {'arm': 'djinn', 'expected_resident_aliases': mode}


def passing_row(mode='exact'):
    event, spec = passing_alias(mode)
    event['cuda_peak_allocated'] = 30 * GIB
    row = {'serial': 0, 'resources': {
        'cumulative_peak_allocated': 39 * GIB, 'cumulative_peak_reserved': 40 * GIB,
        'observed_resets': 6,
        'coverage': 'installed-before-worker-construction; PyTorch device-0 allocator',
        'cuda_peak_allocated': 30 * GIB, 'cuda_allocated': 20 * GIB,
        'cuda_reserved': 40 * GIB},
        'execution': {name: copy.deepcopy(event) for name in COPY_OPERATIONS}}
    return row, spec


@pytest.mark.parametrize('mode', ['separate', 'exact'])
def test_real_allocation_dedup_not_shared_parameter_identity(mode):
    event, spec = passing_alias(mode)
    assert all(alias_checks(event, spec).values())
    opposite = 'exact' if mode == 'separate' else 'separate'
    assert not all(alias_checks(event, dict(spec, expected_resident_aliases=opposite)).values())


@pytest.mark.parametrize('mode', ['separate', 'exact'])
@pytest.mark.parametrize('mutation', ['missing', 'duplicate_name', 'wrong_storage', 'wrong_binding',
    'wrong_binding_shape', 'wrong_binding_stride', 'wrong_binding_dtype', 'wrong_binding_bytes',
    'wrong_bytes', 'outside', 'overlap', 'missing_alias', 'fake_savings', 'fake_unique', 'fake_map'])
def test_alias_views_reject_mutations_after_passing_control(mode, mutation):
    event, spec = passing_alias(mode)
    assert all(alias_checks(event, spec).values())
    if mutation == 'missing': event.pop('resident_views')
    elif mutation == 'duplicate_name': event['resident_views'].append(copy.deepcopy(event['resident_views'][0]))
    elif mutation == 'wrong_storage': event['resident_views'][0]['allocation_storage_is_ring'] = False
    elif mutation == 'wrong_binding': event['resident_views'][0]['binding_offset_bytes'] = 99
    elif mutation == 'wrong_binding_shape': event['resident_views'][0]['binding_shape'] = [2, 2]
    elif mutation == 'wrong_binding_stride': event['resident_views'][0]['binding_stride'] = [2]
    elif mutation == 'wrong_binding_dtype': event['resident_views'][0]['binding_dtype'] = 'torch.float32'
    elif mutation == 'wrong_binding_bytes': event['resident_views'][0]['binding_bytes'] = 16
    elif mutation == 'wrong_bytes': event['resident_views'][0]['bytes'] = 9
    elif mutation == 'outside': event['resident_views'][-1]['offset_bytes'] = 100
    elif mutation == 'overlap': event['resident_views'][-1]['offset_bytes'] = 16
    elif mutation == 'missing_alias': event['resident_views'][0]['name'] = 'wrong.name'
    elif mutation == 'fake_savings': event['ring_layout']['resident_alias_saved_bytes'] += 1
    elif mutation == 'fake_unique': event['ring_layout']['resident_unique_weight_bytes'] -= 1
    else: event['ring_layout']['resident_alias_map'] = {'wrong': 'other'}
    assert not all(alias_checks(event, spec).values())


@pytest.mark.parametrize('mutation', ['missing', 'over_startup', 'low_startup', 'float',
    'coverage', 'missing_operation', 'over_earlier', 'reserved_low'])
def test_early_startup_and_operation_peaks_cannot_be_erased(mutation):
    row, _ = passing_row()
    assert all(cumulative_checks(row, djinn=True).values())
    if mutation == 'missing': row['resources'].pop('cumulative_peak_allocated')
    elif mutation == 'over_startup': row['resources']['cumulative_peak_allocated'] = 41 * GIB
    elif mutation == 'low_startup': row['resources']['cumulative_peak_allocated'] = GIB
    elif mutation == 'float': row['resources']['cumulative_peak_allocated'] = float(39 * GIB)
    elif mutation == 'coverage': row['resources']['coverage'] = 'sampled after the final operation'
    elif mutation == 'missing_operation': row['execution'].pop('donor')
    elif mutation == 'over_earlier': row['execution']['donor']['cuda_peak_allocated'] = 41 * GIB
    else: row['resources']['cumulative_peak_reserved'] = 1
    assert not all(cumulative_checks(row, djinn=True).values())


@pytest.mark.parametrize('mode', ['separate', 'exact'])
def test_saved_artifact_mutations_start_from_nonvacuous_control(mode):
    row, spec = passing_row(mode)
    raw = {'rows': [row]}
    assert all(extra_checks(raw, spec).values())
    controls = negative_controls(raw, spec)
    assert len(controls) == 8 and all(c['rejected'] for c in controls)
    raw['rows'][0]['resources'].pop('cumulative_peak_allocated')
    with pytest.raises(ValueError, match='not passing'):
        negative_controls(raw, spec)


def test_baseline_cumulative_resource_control():
    row, _ = passing_row()
    spec = {'arm': 'retained_stepwise'}
    assert all(extra_checks({'rows': [row]}, spec).values())
    assert negative_controls({'rows': [row]}, spec) == [
        {'mutation': 'baseline_over_budget', 'rejected': True}]


def test_mixed_resident_embedding_binding_may_be_previous_head_slot():
    event, spec = passing_alias('separate')
    event['resident_views'] = [r for r in event['resident_views'] if r['name'] != 'lm_head.weight']
    spec['expected_lm_head_resident'] = False
    event.update(streaming_slot_offsets=[32], ring_capacity_bytes=128)
    event['ring_layout'].update(resident_weight_bytes=24, resident_unique_weight_bytes=24)
    embedding = next(r for r in event['resident_views'] if r['name'] in ALIAS_NAMES)
    for offset in (embedding['offset_bytes'], 32):
        embedding['binding_offset_bytes'] = offset
        assert all(alias_checks(event, spec).values())
    embedding['binding_offset_bytes'] = 40
    assert not all(alias_checks(event, spec).values())
    embedding['binding_offset_bytes'] = 32
    event['streaming_slot_offsets'] = [40]
    assert not all(alias_checks(event, spec).values())


def test_streamed_output_head_counts_in_full_and_suffix_copy_sets():
    g = {'template': [('fc1', 'weight', 8)], 'blocks':
        [{'index': 0, 'name': 'model.decoder.embed_tokens', 'bytes': 8, 'resident': True},
         {'index': 1, 'name': 'model.decoder.embed_positions', 'bytes': 8, 'resident': True}] +
        [{'index': i + 2, 'name': f'model.decoder.layers.{i}', 'bytes': 8, 'resident': i >= 16} for i in range(48)] +
        [{'index': 50, 'name': 'model.decoder.final_layer_norm', 'bytes': 16, 'resident': True},
         {'index': 51, 'name': 'lm_head', 'bytes': 8, 'resident': True}]}
    spec = {'resident_layer_count': 33, 'expected_lm_head_resident': False,
            'expected_ring_gib': 512 / GIB}
    blocks = expected_blocks(spec, g)
    assert not blocks[-1]['resident']
    rows = []
    for b in blocks:
        if not b['resident']:
            continue
        if b['name'].startswith('model.decoder.layers.'):
            rows.append({'name': b['name'] + '.fc1.weight', 'bytes': 8})
        elif b['name'] == 'model.decoder.final_layer_norm':
            rows.extend({'name': b['name'] + '.' + n, 'bytes': 8} for n in ('weight', 'bias'))
        else:
            rows.append({'name': b['name'] + '.weight', 'bytes': 8})
    event = {'ring_blocks': blocks, 'ring_capacity_bytes': 512, 'ring_slots': 1,
        'streaming_slot_offsets': [400], 'resident_views': rows,
        'data_capacity_bytes': 100, 'stack_capacity_bytes': 100,
        'ring_layout': {'slot_capacity_bytes': 16, 'staging_bytes': 16,
            'resident_footprint_bytes': 400, 'unused_bytes': 96,
            'resident_weight_bytes': sum(b['bytes'] for b in blocks if b['resident']),
            'residency_policy': 'tail_layers'}}
    for suffix in (False, True):
        copies = ([{'block': 51, 'bytes': 8}] if suffix else
                  [{'block': b['index'], 'bytes': b['bytes']} for b in blocks if not b['resident']])
        event.update(copies=copies, copy_completions=[True] * len(copies),
                     weight_bytes=sum(c['bytes'] for c in copies))
        assert all(block_checks(event, spec, g, suffix=suffix).values())
        altered = copy.deepcopy(event); altered['copies'] = []
        assert not all(block_checks(altered, spec, g, suffix=suffix).values())
        altered = copy.deepcopy(event); altered['copies'].append({'block': 2, 'bytes': 8})
        assert not all(block_checks(altered, spec, g, suffix=suffix).values())


def test_scope_derivation_preserves_case_and_model():
    parent = {'model': {'revision': 'original'}, 'cuts_zero_based': [15, 27, 39], 'case_ids': [0, 1]}
    cases = [{'id': 0, 'clean_ids': [1, 2], 'corrupt_ids': [1, 3]}, {'id': 1}]
    env = {'model_snapshot': '/pinned'}
    child = dict(parent, cuts_zero_based=[27], case_ids=[0])
    args = [parent, cases, env, child, [cases[0]], env]
    assert all(derived_scope_checks(*args).values())
    for mutation in ('case', 'cut', 'revision', 'environment'):
        changed = [copy.deepcopy(arg) for arg in args]
        if mutation == 'case': changed[4][0]['clean_ids'] = [9]
        elif mutation == 'cut': changed[3]['cuts_zero_based'] = [39]
        elif mutation == 'revision': changed[3]['model']['revision'] = 'main'
        else: changed[5]['model_snapshot'] = '/other'
        assert not all(derived_scope_checks(*changed).values())


def test_protocol_keeps_common_ring_and_baseline_information():
    p = protocol()
    assert p['packet'] == 'R9-N' and p['initial_blocks'] == 1
    assert list(p['configurations']['opt']) == list(CONFIG_ORDER)
    original, nn, separate, exact = [p['configurations']['opt'][k] for k in CONFIG_ORDER]
    for spec in (separate, exact):
        assert int(spec['expected_ring_gib'] * GIB) == RING_BYTES
        assert spec['expected_slots'] == 1
        assert spec['worker_environment']['GENIE_VMU_DATA_RATIO'] == '.03' or spec['worker_environment']['GENIE_VMU_DATA_RATIO'] == '0.03'
        assert spec['qualification_case_ids'] == [0]
    assert original['expected_ring_gib'] == 39.5 and original['resident_layer_count'] == 32
    assert original['expected_lm_head_resident'] is True
    assert separate['resident_layer_count'] == exact['resident_layer_count'] == 33
    assert separate['expected_lm_head_resident'] is False and exact['expected_lm_head_resident'] is True
    assert nn['offload_policy'] == 'pinned_no_clear' and nn['resident_layer_count'] == 33
    assert nn['qualification_case_ids'] == [0] and p['contrasts'] == {'opt': []}
    assert p['gpu_ceiling_gib'] == 40 and p['host_ceiling_gib'] == 112


def test_copied_source_hash_and_live_drift_are_separate_checks(tmp_path):
    live = tmp_path / 'r9n_diagnostic.py'; live.write_text('original\n')
    cap = tmp_path / 'capture'; cap.mkdir()
    copied = cap / 'executed_source.py'; copied.write_bytes(live.read_bytes())
    entry = {'original': str(live), 'file': copied.name,
             'sha256': digest(copied), 'bytes': copied.stat().st_size}
    manifest = cap / 'source_manifest.json'
    manifest.write_text(json.dumps({'files': [entry]}))
    assert source_binding(cap, require=False, current=True)['sources']
    copied.write_text('corrupt!\n')
    with pytest.raises(ValueError, match='copied execution-source'):
        source_binding(cap, require=False)
    copied.write_bytes(live.read_bytes())
    live.write_text('changed\n')
    assert source_binding(cap, require=False)['sources']
    with pytest.raises(ValueError, match='live execution-source drift'):
        source_binding(cap, require=False, current=True)
    with pytest.raises(ValueError, match='missing required execution source'):
        source_binding(cap)


def test_source_manifest_duplicates_and_escaping_path_refused(tmp_path):
    copied = tmp_path / 'outside.py'; copied.write_text('original')
    cap = tmp_path / 'capture'; cap.mkdir()
    entry = {'original': str(tmp_path / 'r9n_diagnostic.py'), 'file': '../outside.py',
             'sha256': digest(copied), 'bytes': copied.stat().st_size}
    manifest = cap / 'source_manifest.json'
    manifest.write_text(json.dumps({'files': [entry]}))
    with pytest.raises(ValueError, match='copied execution-source'):
        source_binding(cap, require=False)
    manifest.write_text(json.dumps({'files': [entry, entry]}))
    with pytest.raises(ValueError, match='duplicate source'):
        source_binding(cap, require=False)


def test_common_post_freeze_source_change_is_not_cpu_qualified():
    frozen = {'sources': {'runtime.py': 'qualified'}, 'external_sources': {'nn.py': 'baseline'}}
    gate = {'sources': dict(frozen['sources']), 'external_sources': {}}
    djinn = copy.deepcopy(gate)
    nn = copy.deepcopy(frozen)
    assert all(frozen_source_checks(frozen, [gate], [djinn, nn]).values())
    # The same untested runtime in every arm passes an inter-arm-equality gate.
    # It must still fail the frozen CPU -> command -> acquisition chain.
    changed = [copy.deepcopy(djinn), copy.deepcopy(nn)]
    for arm in changed:
        arm['sources']['runtime.py'] = 'common-but-untested'
    assert changed[0]['sources'] == changed[1]['sources']
    assert not all(frozen_source_checks(frozen, [gate], changed).values())
    changed_gate = copy.deepcopy(gate); changed_gate['sources']['runtime.py'] = 'other-test-source'
    assert not all(frozen_source_checks(frozen, [changed_gate], [djinn, nn]).values())
    changed_nn = copy.deepcopy(nn); changed_nn['external_sources']['nn.py'] = 'changed-baseline'
    assert not all(frozen_source_checks(frozen, [gate], [djinn, changed_nn]).values())
