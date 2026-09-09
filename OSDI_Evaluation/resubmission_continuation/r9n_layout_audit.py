"""R9-N stdlib-only reconstruction of the frozen OPT placement/traffic gap.

This checks only the captured JSON/source members used by the byte argument.
It does not rerun numerical qualification, validate all tensor artifacts, or
establish unobserved startup peaks. No PyTorch import or GPU work is performed.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import re
from types import MethodType, SimpleNamespace

GIB = 1024 ** 3
FULL = ('donor', 'capture', 'B')
SUFFIX = ('identity', 'donor_all_channels', 'donor_first_half_channels')
INPUTS = {
    'djinn_tail32_one': '93a2301c6561ffa9e4ea55e32d92ef1770d810a5b03b65f3c23367727bcdd0b1',
    'nn_tail33': '5c17e0346fa112446359c6fa527ebd6fecf96cd5f42e16210581e96da0f246d5',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verified_member(root, manifest, name):
    matches = [row for row in manifest['files'] if row['file'] == name]
    require(len(matches) == 1, 'missing/duplicate member: ' + name)
    path = root / name
    require(path.resolve().is_relative_to(root.resolve()), 'escaping member')
    entry = matches[0]
    require(path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'],
            'member drift: ' + name)
    return path


def tensor_template(hidden=7168, intermediate=28672, width=2):
    """OPT-30B's 16 tensor geometries, independently checked against copies."""
    rows = {}
    for norm in ('self_attn_layer_norm', 'final_layer_norm'):
        for name in ('weight', 'bias'):
            rows[(norm, name)] = hidden * width
    for projection in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
        rows[('self_attn.' + projection, 'weight')] = hidden * hidden * width
        rows[('self_attn.' + projection, 'bias')] = hidden * width
    rows[('fc1', 'weight')] = rows[('fc2', 'weight')] = hidden * intermediate * width
    rows[('fc1', 'bias')] = intermediate * width
    rows[('fc2', 'bias')] = hidden * width
    return rows


def replay_frozen_selector(source, captured_blocks, capacity):
    """Run the actual frozen partition/selector on shape-only stand-ins.

    One aggregate fp16 tensor per captured block preserves this fixture's
    footprint because every actual tensor and block has zero 16-byte padding.
    This executes the historical selector, not a rewritten greedy algorithm.
    It does not execute allocation, binding, hooks, or tensor operations.
    """
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WeightRingBuffer')
    names = ('_partition_into_blocks', '_resident_block_indices', '_align_up')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require(len(methods) == len(names), 'frozen selector methods missing')
    namespace = {'re': re, 'logger': logging.getLogger(__name__),
                 'TransformerBlock': SimpleNamespace, 'RING_ALIGNMENT': 16}
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + methods, type_ignores=[]))
    exec(compile(module, '<frozen-ring-selector>', 'exec'), namespace)
    ring = SimpleNamespace(residency_policy='tail_layers')
    for name in names:
        setattr(ring, name, MethodType(namespace[name], ring))
    state = {b['name'] + '.weight': SimpleNamespace(
        numel=lambda size=b['bytes']: size // 2, element_size=lambda: 2)
             for b in captured_blocks}
    blocks = ring._partition_into_blocks(state, list(state))
    slot = max(b.total_bytes for b in blocks)
    selected = ring._resident_block_indices(blocks, state, capacity - slot)
    return {'resident_blocks': [b.block_name for b in blocks if b.block_idx in selected],
            'streamed_blocks': [b.block_name for b in blocks if b.block_idx not in selected],
            'resident_layer_count': sum('.layers.' in b.block_name for b in blocks if b.block_idx in selected),
            'full_forward_bytes': sum(b.total_bytes for b in blocks if b.block_idx not in selected),
            'suffix_bytes_at_declared_cuts': sum(b.total_bytes for b in blocks
                if b.block_idx not in selected and '.layers.' not in b.block_name)}


def audit(djinn, nn, ready, djinn_ready=None, *, case_ids=range(16), cuts=(15, 27, 39)):
    template = tensor_template()
    layer = sum(template.values())
    embed, positions, norm = 50272 * 7168 * 2, 2050 * 7168 * 2, 2 * 7168 * 2
    capacity = 79 * GIB // 2
    named_nonlayers = 2 * embed + positions + norm
    resident_named = 32 * layer + named_nonlayers
    expected_layout = {
        'residency_policy': 'tail_layers', 'slot_sizing': 'exact',
        'requested_slots': 1, 'allocated_slots': 1,
        'capacity_bytes': capacity, 'resident_weight_bytes': resident_named,
        'resident_footprint_bytes': resident_named,
        'streamed_weight_bytes_per_pass': 16 * layer,
        'slot_capacity_bytes': layer, 'staging_bytes': layer,
        'unused_bytes': capacity - resident_named - layer,
    }
    blocks = [
        {'index': 0, 'name': 'model.decoder.embed_tokens', 'bytes': embed, 'resident': True},
        {'index': 1, 'name': 'model.decoder.embed_positions', 'bytes': positions, 'resident': True},
        {'index': 2, 'name': 'model.decoder.final_layer_norm', 'bytes': norm, 'resident': True},
    ] + [{'index': i + 3, 'name': f'model.decoder.layers.{i}', 'bytes': layer,
          'resident': i >= 16} for i in range(48)] + [
        {'index': 51, 'name': 'lm_head', 'bytes': embed, 'resident': True}]
    cells = {(case, cut) for case in case_ids for cut in cuts}
    checked_events = {}
    for arm, raw in (('djinn_tail32_one', djinn), ('nn_tail33', nn)):
        require(raw['configuration'] == arm and raw['mode'] == 'qualify'
                and raw['completed'] is True, 'wrong/incomplete acquisition')
        rows = raw['rows']
        require(len(rows) == len(cells) and {(r['case_id'], r['cut']) for r in rows} == cells,
                'missing/duplicate case-cut cell')
        for row in rows:
            require(set(row['execution']) == set(FULL + SUFFIX), 'missing/extra operation')
            for op, event in row['execution'].items():
                full = op in FULL
                if arm.startswith('djinn'):
                    require(event['ring_layout'] == expected_layout, 'Djinn ring ledger mismatch')
                    require(event['ring_blocks'] == blocks, 'Djinn placement mismatch')
                    expected = Counter((i + 3, layer) for i in range(16)) if full else Counter()
                    actual = Counter((r['block'], r['bytes']) for r in event['copies'])
                    require(actual == expected, 'Djinn actual-copy multiset mismatch')
                    require(event['weight_bytes'] == (16 * layer if full else 0), 'Djinn counter mismatch')
                    # The producer omits completion records when no copy occurs.
                    # Missing records still fail a nonzero expected-copy count.
                    completions = event.get('copy_completions', [])
                    require(len(completions) == sum(expected.values())
                            and all(v is True for v in completions),
                            'copy completion missing')
                else:
                    obs = event['offload_observation']
                    expected = Counter((f'model.decoder.layers.{i}.' + module, name, size)
                                       for i in range(15) for (module, name), size in template.items()) if full else Counter()
                    actual = Counter((r['module'], r['name'], r['bytes']) for r in obs['copies'])
                    require(actual == expected, 'NN actual-copy multiset mismatch')
                    require(all(r['source_pinned'] is True for r in obs['copies']), 'NN unpinned copy')
                    require(obs['cache_clear_calls'] == 0, 'NN cache policy mismatch')
            require(row['warmup'] is False, 'unexpected qualification warmup')
        checked_events[arm] = len(rows) * len(FULL + SUFFIX)

    placement = ready['placement']
    mapping = {b['name']: 0 for b in blocks if '.layers.' not in b['name']}
    mapping.update({f'model.decoder.layers.{i}': 'cpu' if i < 15 else 0 for i in range(48)})
    require(placement['device_map'] == mapping, 'NN device map mismatch')
    unique_nonlayers = embed + positions + norm
    nn_resident = 33 * layer + unique_nonlayers
    require(placement['resources']['cuda_allocated'] == nn_resident,
            'NN ready live allocation no longer equals unique resident geometry')
    require(placement['pinned_host_map']['unique_bytes'] == 15 * layer, 'NN host-map bytes mismatch')
    slack = expected_layout['unused_bytes']
    derived_capacity = nn_resident + layer
    result = {
        'schema': 'r9n-layout-audit/1', 'checked_events': checked_events,
        'layer_bytes': layer, 'embedding_alias_bytes': embed,
        'named_model_bytes': 48 * layer + named_nonlayers,
        'unique_model_geometry_bytes': 48 * layer + unique_nonlayers,
        'djinn_layout': expected_layout,
        'djinn_unique_resident_geometry_bytes': 32 * layer + unique_nonlayers,
        'nn_ready_live_equals_unique_resident_bytes': nn_resident,
        'nn_largest_streamed_tensor_bytes': max(template.values()),
        'episode_bytes': {'djinn': 3 * 16 * layer, 'nn': 3 * 15 * layer, 'difference': 3 * layer},
        'fixed_ring_alias_only_shortfall_for_layer33_bytes': layer - embed - slack,
        'fixed_ring_module_stage_only_shortfall_for_layer33_bytes': max(template.values()) - slack,
        'single_derived_profile': {
            'capacity_bytes': derived_capacity, 'capacity_gib': derived_capacity / GIB,
            'increment_over_r9i_bytes': derived_capacity - capacity,
            'deduplicated_resident_payload_bytes': nn_resident,
            'staging_bytes': layer, 'unused_bytes': 0,
            'legacy_same_cap_shortfall_for_33_layers_AND_resident_head_bytes': embed,
            'legacy_same_cap_resident_layer_count': 33,
            'legacy_same_cap_lm_head_streamed': True,
            'legacy_same_cap_episode_bytes': 3 * 15 * layer + 6 * embed,
            'candidate_episode_bytes': 3 * 15 * layer,
            'predicted_byte_difference_not_latency': 6 * embed,
            'remaining_under_40gib_before_other_allocations_bytes': 40 * GIB - derived_capacity,
            'prospective_not_qualified': True,
        },
        'limits': [
            'Named ring allocations are not independently observed storage addresses.',
            'Unique geometry uses OPT embedding/output tying; exact NN ready allocation corroborates it.',
            'No full tensor-oracle requalification or startup-peak reconstruction.',
            'Derived profile requires alias-aware allocation and fresh whole-process resource qualification.',
            'No latency prediction follows from byte equivalence.',
        ],
    }
    if djinn_ready is not None:
        budgets = djinn_ready['vmu_budget_stats']
        require(budgets['text_segment']['capacity_bytes'] == capacity, 'startup Text cap mismatch')
        result['recorded_private_budgets_bytes'] = {
            name: budgets[name + '_segment']['capacity_bytes'] for name in ('data', 'stack')}
        # Source derives these directly from safe_capacity, independently of
        # the separately capped Text allocation. This is not a pressure test.
        result['single_derived_profile']['same_data_stack_ratios_required'] = True
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    captured, bindings = {}, {}
    for arm, expected_hash in INPUTS.items():
        path = args.repo / 'artifacts/resubmission' / f'20260908_r9i_qualify_opt_{arm}_b0_v2'
        require(sha(path / 'manifest.json') == expected_hash, 'frozen manifest identity mismatch')
        manifest = json.loads((path / 'manifest.json').read_text())
        captured[arm] = json.loads(verified_member(path, manifest, 'result.json').read_text())
        ready = json.loads(verified_member(path, manifest, 'ready.json').read_text())
        if arm == 'nn_tail33':
            nn_ready = ready
        else:
            djinn_ready = ready
        source = json.loads(verified_member(path, manifest, 'source_manifest.json').read_text())
        selected = {}
        for row in source['files']:
            if Path(row['original']).name in ('ring_buffer.py', 'weight_hooks.py', 'unified_vmu.py',
                    'residency_nnsight_backend.py', 'attribution_policy.py', 'nnsight_backend.py'):
                member = verified_member(path, manifest, row['file'])
                require(sha(member) == row['sha256'], 'copied source binding mismatch')
                selected[row['original']] = row['sha256']
                if arm == 'djinn_tail32_one' and Path(row['original']).name == 'ring_buffer.py':
                    frozen_ring_source = member.read_text()
        bindings[arm] = {'capture': str(path), 'manifest_sha256': expected_hash,
                         'selected_source_members': selected}
    result = audit(captured['djinn_tail32_one'], captured['nn_tail33'], nn_ready, djinn_ready)
    blocks = captured['djinn_tail32_one']['rows'][0]['execution']['capture']['ring_blocks']
    historical = replay_frozen_selector(frozen_ring_source, blocks, result['djinn_layout']['capacity_bytes'])
    derived = replay_frozen_selector(frozen_ring_source, blocks, result['single_derived_profile']['capacity_bytes'])
    require(historical['resident_layer_count'] == 32 and 'lm_head' in historical['resident_blocks'],
            'historical selector did not reproduce captured placement')
    require(derived['resident_layer_count'] == 33 and 'lm_head' in derived['streamed_blocks'],
            'derived selector contradicts corrected late-head prediction')
    require(3 * derived['full_forward_bytes'] + 3 * derived['suffix_bytes_at_declared_cuts']
            == result['single_derived_profile']['legacy_same_cap_episode_bytes'],
            'derived legacy episode byte mismatch')
    result['frozen_selector_replay'] = {'historical': historical, 'derived_legacy': derived}
    result['input_bindings'] = bindings
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
