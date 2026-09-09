"""CPU controls for the conditional one-case N cost comparison."""
import copy
import json

import pytest

from evidence import digest
from r9n_diagnostic import CONFIG_ORDER, COPY_OPERATIONS, GIB, protocol
from r9n_timing import (ARMS, ORDERS, contrast_rows, pilot_extra_checks,
    pilot_mutations, qualification_shape_checks, qualified_to_pilot_sources, source_chain_checks,
    timed_event_checks, timing_protocol, timing_source_binding)


def test_three_arms_and_latin_order_exclude_only_known_worse_control():
    p = timing_protocol(protocol())
    assert p['packet'] == 'R9-N2' and p['initial_blocks'] == 3
    assert set(p['configurations']['opt']) == set(ARMS)
    assert 'djinn_separate_tail33_head_streamed' not in p['configurations']['opt']
    assert p['arm_orders']['opt'] == ORDERS
    for position in range(3):
        assert {order[position] for order in ORDERS} == set(ARMS)
    assert p['measured_case_ids'] == [0]
    assert p['gpu_ceiling_gib'] == 40 and p['host_ceiling_gib'] == 112
    assert p['configurations']['opt'][ARMS[0]]['expected_ring_gib'] == 39.5
    assert p['configurations']['opt'][ARMS[1]]['expected_ring_gib'] > 39.5


def test_partial_or_failed_qualification_cannot_select_timing():
    summary = {'qualified': True, 'checks': {'whole_matrix': True},
        'arms': [{'configuration': n, 'qualified': True, 'mode': 'qualify',
                  'model': 'opt', 'block': 0} for n in CONFIG_ORDER]}
    assert all(qualification_shape_checks(summary).values())
    for mutation in ('missing', 'duplicate', 'failed', 'wrong_mode', 'check_false'):
        v = copy.deepcopy(summary)
        if mutation == 'missing': v['arms'].pop()
        elif mutation == 'duplicate': v['arms'][-1] = copy.deepcopy(v['arms'][0])
        elif mutation == 'failed': v['arms'][0]['qualified'] = False
        elif mutation == 'wrong_mode': v['arms'][0]['mode'] = 'pilot'
        else: v['checks']['whole_matrix'] = False
        assert not all(qualification_shape_checks(v).values())


def passing(djinn):
    qual_event = {'ring_blocks': [{'index': 0}], 'ring_layout': {'unused_bytes': 4},
        'ring_slots': 1, 'ring_capacity_bytes': 39 * GIB, 'text_capacity_bytes': 39 * GIB,
        'weight_bytes': 100, 'cuda_peak_allocated': 30 * GIB}
    event = dict(qual_event, copies=[]) if djinn else {
        'offload_policy': 'pinned_no_clear', 'offload_observation': None, 'weight_bytes': None}
    qual = {'rows': [{'execution': {n: copy.deepcopy(qual_event) for n in COPY_OPERATIONS}}]}
    resources = {'cuda_peak_allocated': 30 * GIB, 'cuda_allocated': 20 * GIB,
        'cuda_reserved': 40 * GIB, 'cumulative_peak_allocated': 39 * GIB,
        'cumulative_peak_reserved': 40 * GIB, 'observed_resets': 6,
        'coverage': 'installed-before-worker-construction; PyTorch device-0 allocator'}
    raw = {'rows': [{'serial': i, 'case_id': 0, 'cut': 27, 'warmup': i == 0,
        'resources': copy.deepcopy(resources),
        'execution': {n: copy.deepcopy(event) for n in COPY_OPERATIONS}} for i in range(2)]}
    return raw, qual


@pytest.mark.parametrize('djinn', [True, False])
def test_timed_observer_and_resource_controls_are_nonvacuous(djinn):
    raw, qual = passing(djinn)
    assert all(pilot_extra_checks(raw, qual, djinn=djinn).values())
    mutations = pilot_mutations(raw, qual, djinn=djinn)
    assert len(mutations) == (7 if djinn else 3)
    assert all(m['rejected'] for m in mutations)


def test_wrong_static_layout_or_qual_only_observers_rejected():
    raw, qual = passing(True)
    e = raw['rows'][0]['execution']['capture']; q = qual['rows'][0]['execution']['capture']
    assert all(timed_event_checks(e, q, djinn=True).values())
    for key, value in [('ring_slots', 2), ('weight_bytes', 0), ('resident_views', []),
                       ('streaming_slot_offsets', [0]), ('copy_completions', [])]:
        changed = copy.deepcopy(e); changed[key] = value
        assert not all(timed_event_checks(changed, q, djinn=True).values())


def test_source_chain_rejects_common_untested_runtime_and_changed_wrapper():
    frozen = {'sources': {'runtime': 'R', 'r9n_timing.py': 'T'}, 'external_sources': {'nn': 'N'}}
    gate = {'sources': dict(frozen['sources']), 'external_sources': {}}
    arms = [copy.deepcopy(gate), copy.deepcopy(frozen)]
    assert all(source_chain_checks(frozen, [gate], arms).values())
    for name in ('runtime', 'r9n_timing.py'):
        changed = copy.deepcopy(arms)
        for a in changed: a['sources'][name] = 'postfreeze'
        assert not all(source_chain_checks(frozen, [gate], changed).values())
    changed = copy.deepcopy(arms); changed[-1]['external_sources']['nn'] = 'other'
    assert not all(source_chain_checks(frozen, [gate], changed).values())


def test_wrapper_actual_copied_bytes_are_checked(tmp_path):
    live = tmp_path / 'r9n_timing.py'; live.write_text('qualified')
    cap = tmp_path / 'capture'; cap.mkdir()
    copied = cap / 'copied.py'; copied.write_bytes(live.read_bytes())
    (cap / 'source_manifest.json').write_text(json.dumps({'files': [{
        'original': str(live), 'file': copied.name, 'bytes': copied.stat().st_size,
        'sha256': digest(copied)}]}))
    assert timing_source_binding(cap, current=True, require=False)['sources']
    copied.write_text('corrupted')
    with pytest.raises(ValueError, match='timing wrapper copied source'):
        timing_source_binding(cap, require=False)


def test_new_cpu_gate_cannot_replace_missing_runtime_qualification():
    summary = {'arms': [{'sources': {'runtime': 'R'}, 'external_sources': {}},
        {'sources': {'runtime': 'R'}, 'external_sources': {'nn': 'N'}}]}
    frozen = {'sources': {'runtime': 'R', '/wrapper/r9n_timing.py': 'T'},
              'external_sources': {'nn': 'N'}}
    assert all(qualified_to_pilot_sources(summary, frozen).values())
    for field, name in (('sources', 'runtime'), ('external_sources', 'nn')):
        changed = copy.deepcopy(frozen); changed[field][name] = 'newly-tested-not-qualified'
        assert not all(qualified_to_pilot_sources(summary, changed).values())


def test_all_nine_cells_required_and_paired_ratios_recomputed():
    cells = [{'configuration': name, 'block': b, 'episode_ms': value}
             for b in range(3) for name, value in zip(ARMS, (100, 90, 80))]
    rows = contrast_rows(cells)
    assert rows[0]['block_ratios'] == [.9] * 3
    assert rows[1]['block_ratios'] == [1.25] * 3
    assert rows[2]['block_ratios'] == [1.125] * 3
    assert rows[0]['geomean'] == pytest.approx(.9)
    for changed in (cells[:-1], cells + [cells[0]], cells[:-1] + [cells[0]]):
        with pytest.raises(ValueError, match='matrix'):
            contrast_rows(changed)
