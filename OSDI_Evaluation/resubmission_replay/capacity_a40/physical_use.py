"""Expensive use-boundary observation for a small correctness acquisition only.

Checkpoint hashes are derived without Djinn. The observer reads module tensors
after the real binding hook and before block compute, on every forward. A final
isolated wrong-source request changes a cloned bounded source and must refuse.
This instrumentation synchronizes readback and cannot qualify service timing.
"""
import hashlib
import json
from pathlib import Path


def tensor_digest(tensor):
    import torch
    value = tensor.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(value.numpy()).hexdigest()


def checkpoint_tensor_digests(snapshot):
    import torch
    from safetensors import safe_open
    result = {}
    for path in sorted(Path(snapshot).glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as source:
            for name in source.keys():
                tensor = source.get_tensor(name)
                if tensor.is_floating_point():
                    tensor = tensor.to(torch.float16)
                result[name] = dict(sha256=tensor_digest(tensor), shape=list(tensor.shape),
                                    dtype=str(tensor.dtype), bytes=tensor.numel() * tensor.element_size())
    if not result:
        raise ValueError('no independent checkpoint tensors')
    return result


def observe_block(manager, block_idx, expected, *, pass_id, control=False):
    registration = manager.ring_buffer.registrations[manager.model_id]
    block = registration.blocks[block_idx]
    tensors = dict(manager.model.named_parameters(remove_duplicate=False))
    tensors.update(dict(manager.model.named_buffers(remove_duplicate=False)))
    slot_id = registration.block_to_slot.get(block_idx) if not block.is_resident else None
    slot = registration.streaming_slots[slot_id] if slot_id is not None else None
    rows = {}
    base = manager.ring_buffer.buffer.data_ptr()
    for name in block.param_names:
        tensor = tensors[name]
        allocation = registration.layer_allocations[name]
        offset = (allocation.offset if block.is_resident
                  else slot.offset + block.param_offsets[name][0])
        reference = expected.get(name)
        row = dict(sha256=tensor_digest(tensor), shape=list(tensor.shape), dtype=str(tensor.dtype),
                   bytes=tensor.numel() * tensor.element_size(), device=str(tensor.device),
                   observed_ring_offset=tensor.data_ptr() - base, expected_ring_offset=offset)
        row['matches_checkpoint'] = reference is not None and all(row[k] == reference[k]
            for k in ('sha256', 'shape', 'dtype', 'bytes'))
        row['matches_binding'] = (tensor.device == manager.ring_buffer.device
                                  and row['observed_ring_offset'] == offset)
        rows[name] = row
    return dict(schema='capacity-physical-use/1', fingerprint=manager.model_id,
                placement_identity=dict(getattr(registration, 'placement_identity', {}) or {}),
                pass_id=pass_id, block_idx=block_idx, block_name=block.block_name,
                resident=block.is_resident, slot_id=slot_id,
                slot_offset=slot.offset if slot else None,
                control=control, tensors=rows,
                matched=all(r['matches_checkpoint'] and r['matches_binding'] for r in rows.values()))


def install_observer(expected_path, events_path, control_path):
    """Process-local instrumentation, installed before the worker registers."""
    import torch
    from djinn.backend.runtime.weight_hooks import RingBufferHookManager
    expected = json.loads(Path(expected_path).read_text())
    original_factory = RingBufferHookManager._create_block_pre_hook
    original_begin = RingBufferHookManager._begin_model_pass

    def begin(manager, module, inputs):
        manager._physical_pass = getattr(manager, '_physical_pass', 0) + 1
        if Path(control_path).exists() and not getattr(manager, '_physical_control', False):
            registration = manager.ring_buffer.registrations[manager.model_id]
            block = next(b for b in registration.blocks if not b.is_resident)
            if not block.host_sources:
                raise RuntimeError('physical control requires bounded backing')
            name = next(iter(block.host_sources))
            # Retain all checkpoint mappings untouched. Only this worker's new
            # anonymous diagnostic source is changed, then the worker closes.
            altered = block.host_sources[name].clone()
            altered.reshape(-1)[0] += 1
            block.host_sources[name] = altered
            manager._physical_control = True
            Path(control_path + '.applied.json').write_text(json.dumps(dict(
                name=name, pass_id=manager._physical_pass, operation='clone source, increment element 0',
                checkpoint_modified=False)))
        return original_begin(manager, module, inputs)

    def factory(manager, block_idx):
        original = original_factory(manager, block_idx)
        def observed(module, inputs):
            original(module, inputs)
            event = observe_block(manager, block_idx, expected,
                pass_id=manager._physical_pass, control=getattr(manager, '_physical_control', False))
            with Path(events_path).open('a') as log:
                log.write(json.dumps(event, sort_keys=True) + '\n')
            if not event['matched']:
                raise RuntimeError('E0_PHYSICAL_SOURCE_MISMATCH: use-time checkpoint/binding disagreement')
        return observed

    RingBufferHookManager._begin_model_pass = begin
    RingBufferHookManager._create_block_pre_hook = factory


RECEIPT_FILES = ('result.json', 'result_repeat.json', 'control_result.json',
                 'physical_use.jsonl', 'physical_expected.json', 'physical_control.applied.json',
                 'worker_observations.json', 'client_identity.json', 'checkpoint.json',
                 'inputs.json', 'scope.json', 'source_manifest.json',
                 'server_executed.py', 'client_executed.py')


def seal_acquisition(capture):
    capture = Path(capture)
    receipt = {name: hashlib.sha256((capture/name).read_bytes()).hexdigest() for name in RECEIPT_FILES}
    with (capture/'acquisition_receipt.json').open('x') as output:
        json.dump(dict(schema='capacity-acquisition-receipt/1', files=receipt), output, indent=2)


def physical_use_checks(events, expected, observation, tokens, *, applied=None, permitted_alias_groups=()):
    """Check use evidence against checkpoint, placement, and applied control.

    Shared resident spans need independently derived permissible groups. Equal
    hashes or a self-reported alias map alone never authorize overlap.
    Recorded match/pass flags are never acceptance authority.
    """
    from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import spans_allowed
    resident_check = 'use_resident_aliases_authorized' if permitted_alias_groups else 'use_resident_disjoint'
    blocks = {b['name']: b for b in observation['physical_blocks']}
    indices = {name: i for i, name in enumerate(blocks)}
    slots = {s['slot_id']: s for s in observation['ring_slots']}
    fingerprint = observation.get('fingerprint')
    good = [e for e in events if e.get('control') is False]
    control = [e for e in events if e.get('control') is True]
    required = {(p, b) for p in range(1, 2 * tokens + 1) for b in blocks}
    coverage = [(e.get('pass_id'), e.get('block_name')) for e in good]
    checks = dict(
        use_schema=bool(events) and all(e.get('schema') == 'capacity-physical-use/1'
                                       and type(e.get('control')) is bool for e in events),
        use_complete_passes=len(coverage) == len(required) and set(coverage) == required,
        use_checkpoint_bytes=bool(good), use_actual_binding=bool(good),
        use_event_identity=bool(fingerprint) and isinstance(fingerprint, str),
        use_slot_reuse=False, use_wrong_source_refused=False,
    )
    checks[resident_check] = bool(good)
    pass_ids = [e.get('pass_id') for e in events]
    valid_pass_ids = all(type(p) is int for p in pass_ids)
    checks['use_complete_passes'] &= valid_pass_ids and pass_ids == sorted(pass_ids)
    orders = [[e['block_name'] for e in good if e.get('pass_id') == p]
              for p in range(1, 2 * tokens + 1)]
    checks['use_complete_passes'] &= bool(orders) and all(order == orders[0] for order in orders)
    # A control is a fresh final request, never interleaved into a positive pass.
    checks['use_complete_passes'] &= events == good + control
    resident_spans = {}
    resident_start = observation.get('buffer_start_offset')
    footprint = (observation.get('streaming_layout') or {}).get('resident_footprint_bytes')
    resident_end = (resident_start + footprint
                    if type(resident_start) is int and type(footprint) is int else None)
    applied = applied or {}
    target = applied.get('name')
    target_block = next((name for name, block in blocks.items()
                         if not block['resident'] and target in block['param_names']), None)
    control_bytes_ok = bool(control)
    wrong_targets = []
    occupants = {slot_id: set() for slot_id in slots}
    for event in good + control:
        is_control = event['control']
        block = blocks.get(event.get('block_name'))
        if block is None:
            checks['use_checkpoint_bytes'] = checks['use_actual_binding'] = False
            checks['use_event_identity'] = False
            continue
        checks['use_event_identity'] &= (event.get('fingerprint') == fingerprint
            and type(event.get('block_idx')) is int
            and event['block_idx'] == indices[event['block_name']]
            and event.get('resident') is block['resident'])
        rows = event.get('tensors', {})
        names_match = set(rows) == set(block['param_names'])
        if is_control:
            control_bytes_ok &= names_match
        else:
            checks['use_checkpoint_bytes'] &= names_match
        spans = []
        for name, row in rows.items():
            reference = expected.get(name)
            geometry_ok = reference is not None and all(
                row.get(k) == reference[k] for k in ('shape', 'dtype', 'bytes'))
            bytes_ok = geometry_ok and row.get('sha256') == reference['sha256']
            if is_control:
                if name == target and event['block_name'] == target_block:
                    wrong = (geometry_ok and isinstance(row.get('sha256'), str)
                             and len(row['sha256']) == 64 and not bytes_ok)
                    control_bytes_ok &= wrong
                    if wrong:
                        wrong_targets.append((event.get('pass_id'), event['block_name'], name))
                else:
                    control_bytes_ok &= bytes_ok
            else:
                checks['use_checkpoint_bytes'] &= bytes_ok
            lo = row.get('observed_ring_offset', -1)
            size = row.get('bytes', 0)
            if type(lo) is not int or type(size) is not int or size <= 0:
                checks['use_actual_binding'] = False
                continue
            hi = lo + size
            bound = (row.get('device') == 'cuda:0' and lo >= 0
                     and hi <= observation['ring_capacity_bytes']
                     and lo == row.get('expected_ring_offset'))
            if block['resident']:
                bound &= (event.get('slot_id') is None and event.get('slot_offset') is None
                          and resident_end is not None and resident_start <= lo < hi <= resident_end)
                bound &= all(
                    hi <= s['offset'] or lo >= s['offset'] + s['capacity_bytes'] for s in slots.values())
                prior = resident_spans.setdefault(name, (lo, hi))
                checks[resident_check] &= prior == (lo, hi)
            else:
                slot = slots.get(event.get('slot_id'))
                bound &= (slot is not None and event.get('slot_offset') == slot['offset']
                          and slot['offset'] <= lo < hi <= slot['offset'] + slot['capacity_bytes'])
                if slot is not None and not is_control:
                    occupants[event['slot_id']].add(event['block_name'])
            spans.append((name, lo, hi))
            checks['use_actual_binding'] &= bound
        checks['use_actual_binding'] &= spans_allowed(spans, permitted_alias_groups if block['resident'] else ())
    spans = [(name, lo, hi) for name, (lo, hi) in resident_spans.items()]
    checks[resident_check] &= spans_allowed(spans, permitted_alias_groups)
    checks['use_slot_reuse'] = any(len(names) >= 2 for names in occupants.values())
    # The observer stops before compute at the changed source's first use. Bind
    # the complete control prefix and its one changed tensor to the applied record.
    next_pass = 2 * tokens + 1
    if target_block is not None and orders and target_block in orders[0]:
        prefix = orders[0][:orders[0].index(target_block) + 1]
        checks['use_wrong_source_refused'] = (control_bytes_ok
            and applied.get('checkpoint_modified') is False
            and type(applied.get('pass_id')) is int and applied['pass_id'] == next_pass
            and applied.get('operation') == 'clone source, increment element 0'
            and [(e.get('pass_id'), e.get('block_name')) for e in control]
                == [(next_pass, name) for name in prefix]
            and wrong_targets == [(next_pass, target_block, target)])
    return checks
