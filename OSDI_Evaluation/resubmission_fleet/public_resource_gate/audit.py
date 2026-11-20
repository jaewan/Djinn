"""Independent CPU qualification of the three prospectively selected R9-W stages.

Only delivered histories are scored: the fleet stage contains 80 first visits
and one continuation, not 80 completed histories. Output, ownership/DMA,
allocator observations, admission and process monitoring remain separate gates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fleet_common import MODEL, REVISION, REPO, KV_BYTES_PER_TOKEN, capture, digest, identity, seal, verify, write_json
from r9s_histories import extract_reference
from r9s_oracle import reduce_scores
from service_projection.reduce_smoke import (MODE, VOCAB, NATIVE, ORACLE, _object, _tokens,
    _number, _ordered, _plain_equal, _tensor, _shape, _kv_paths, _projection)
from resource_lifecycle.audit import monitor_facts, _freeze_bound
from OSDI_Evaluation.resubmission_fleet.quick_pilot.monitor import Config as MonitorConfig
from OSDI_Evaluation.resubmission_fleet.public_resource_gate.pressure import PressureConfig

GIB, MIB = 1024 ** 3, 1024 ** 2
KV_BYTES = 8193 * KV_BYTES_PER_TOKEN
RESERVATION_FIELDS = ('phase', 'required_bytes', 'free_bytes', 'safety_margin_bytes')
SCOPE = ("Single selected public lifecycle/admission witnesses, not a campaign or capacity comparison. "
         "Fleet means 80 genuine first visits plus one restored continuation (81 responses), not 80 completed histories. "
         "Pinned-host drain, allocator-address overlap and driver-visible admission are distinct observations. "
         "No sustainable capacity, service speedup, G1/EOS pressure, C2/C3, or historical-monitor repair claim.")


def _list(value):
    return value if type(value) is list else []


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def call_inventory(stage):
    """Selected identities are compiled here, never accepted from a producer list."""
    if stage in ('small', 'fleet'):
        owners = [f's{i:03}' for i in range(1 if stage == 'small' else 80)]
        return [dict(label=owner + '_v0', owner=owner, case_id='r9r-' + owner, visit=0, refused=False)
                for owner in owners] + [dict(label='s000_v1', owner='s000', case_id='r9r-s000', visit=1, refused=False)]
    if stage in ('pressure', 'pressure_resume'):
        calls = [('warm_v0', 'warm', 0), ('warm_v1', 'warm', 1)]
        calls += [(f'blocker{i}_v0', f'blocker{i}', 0) for i in range(4)]
        calls += [('target_refused', 'target', 0), ('target_v0', 'target', 0), ('target_v1', 'target', 1)]
        if stage == 'pressure_resume':
            calls += [(f'blocker{i}_v1', f'blocker{i}', 1) for i in range(4)]
        return [dict(label=label, owner=owner, case_id='r9r-s000', visit=visit, refused=label == 'target_refused')
                for label, owner, visit in calls]
    raise ValueError('unselected R9-W stage')


def _safe_load(loader, name):
    if type(name) is not str or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('not a capture-local tensor filename')
    return loader(name)


def _wire_matches(decoded, receipt, *, owning=False):
    """Reconstruct the actual protocol payload, not merely its producer digest."""
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    wire = ModelExecutionSerializer.serialize_execute_response(*decoded)
    return (type(receipt.get('wire_bytes')) is int and receipt['wire_bytes'] == len(wire)
            and receipt.get('wire_sha256') == hashlib.sha256(wire).hexdigest()
            and (not owning or receipt.get('observer_schema') == 'merged-fleet-owned-decoded/1'
                and receipt.get('receive_hashing') is True
                and receipt.get('received_frame_sha256') == hashlib.sha256(len(wire).to_bytes(8, 'big') + wire).hexdigest()))


def _physical_refusal(metrics, message):
    """Validate the selected public error, including its actual wire typing.

    Only workspace lookup normalizes ``llm_prefill`` to ``prefill``. The
    ReservationSample, exception and serialized metrics retain the request
    phase; the server also adds error_code/error_reason and queue telemetry.
    """
    metrics = _object(metrics)
    required, free, margin = (metrics.get(k) for k in RESERVATION_FIELDS[1:])
    expected = (f'RESOURCE_EXHAUSTED: llm_prefill requires {required} bytes plus {margin} safety bytes, '
                f'but only {free} GPU bytes are free')
    return (metrics.get('phase') == 'llm_prefill' and metrics.get('error_code') == 'RESOURCE_EXHAUSTED'
        and metrics.get('error_reason') == 'physical_hbm_reservation'
        and _int(required, 1) and _int(free) and _int(margin) and margin == int(2.5 * GIB)
        and free < required + margin and message == expected)


def numerical_facts(report, tensor_loader, native_reference, native_tensor_loader, fp32_scores, input_record):
    data, inputs, source = _object(report), _object(input_record), _object(native_reference)
    stage, run_id = data.get('stage'), data.get('run_id')
    specs = call_inventory(stage)
    rows = _list(data.get('rows'))
    checks, numerical, decoded_rows = {}, [], {}
    checks['schema_and_run'] = (data.get('schema') == 'r9w-public-resource/1'
        and type(run_id) is str and bool(re.fullmatch('[a-f0-9]{12}', run_id))
        and inputs.get('stage') == stage and inputs.get('run_id') == run_id)
    checks['exact_unique_offered_inventory'] = [_object(r).get('label') for r in rows] == [s['label'] for s in specs]
    checks['cpu_only_client'] = type(data.get('client_visible_gpus')) is int and data['client_visible_gpus'] == 0 and data.get('client_cuda_initialized') is False
    checks['no_recorded_failure'] = not any(data.get(k) for k in ('failure', 'cleanup_errors', 'journal_errors'))
    fixture = _object(source.get('fixture'))
    if stage == 'pressure_resume':
        population = _list(fixture.get('rows'))
        checks['explicit_reference_population'] = (
            fixture.get('fixture_role') == 'workload' and len(population) == 80
            or fixture.get('fixture_role') == 'pressure_resume' and fixture.get('n') == 1
            and len(population) == 1 and _object(population[0]).get('id') == 'r9r-s000')
    source_cases = {_object(c).get('id'): c for c in _list(fixture.get('rows'))}
    case_ids = [f'r9r-s{i:03}' for i in range(80 if stage == 'fleet' else 1)]
    cases = [source_cases.get(sid, {}) for sid in case_ids]
    checks['selected_original_cases'] = (all(_tokens(c.get('prompt_ids'), 8192) and _tokens(c.get('tool_ids'), 8) for c in cases)
        and _plain_equal(inputs.get('cases'), cases) and inputs.get('reference_fixture_sha256') == identity(fixture)
        and inputs.get('model') == MODEL and inputs.get('revision') == REVISION)
    try:
        source_gate = reduce_scores(extract_reference(fixture, source), fp32_scores)
        checks['independent_native_and_fp32_source'] = source_gate['qualified'] is True
    except (ValueError, TypeError, KeyError) as exc:
        source_gate = dict(qualified=False, error=str(exc))
        checks['independent_native_and_fp32_source'] = False
    refs = {(_object(r).get('id'), _object(r).get('visit')): r for r in _list(source.get('rows'))}
    scorebook = defaultdict(list)
    for score in _list(_object(fp32_scores).get('rows')):
        if type(score) is dict:
            scorebook[(score.get('prefix_sha256'), score.get('target_id'))].append(score)
    indexed = {_object(r).get('label'): _object(r) for r in rows}
    first_ids, filenames, previous_end = {}, [], None
    for spec in specs:
        label, owner, visit = spec['label'], spec['owner'], spec['visit']
        row, case = indexed.get(label, {}), _object(source_cases.get(spec['case_id']))
        base, sid = label + '.', f'r9w-{run_id}-{owner}'
        opted_in = stage in ('pressure', 'pressure_resume')
        prompt, tool = _list(case.get('prompt_ids')), _list(case.get('tool_ids'))
        actual_first = first_ids.get(owner, [])
        full = prompt + (actual_first + tool if visit else [])
        sent = actual_first[-1:] + tool if visit else prompt
        hints = _object(row.get('hints'))
        checks[base + 'identity'] = (row.get('id') == sid and row.get('case_id') == spec['case_id']
            and type(row.get('visit')) is int and row['visit'] == visit and row.get('kind') == 'long'
            and row.get('arm') == ('optin' if opted_in else 'ordinary'))
        checks[base + 'own_actual_prefix'] = (_tokens(row.get('sent_ids')) and row['sent_ids'] == sent
            and _tokens(row.get('full_prompt_ids')) and row['full_prompt_ids'] == full
            and (not visit or _tokens(actual_first, 2)))
        checks[base + 'requested_contract'] = (hints.get('session_id') == sid and hints.get('execution_phase') == 'llm_prefill'
            and hints.get('use_generate') is True and hints.get('generation_response') is True
            and hints.get('do_sample') is False and hints.get('stop_on_eos') is False
            and type(hints.get('max_new_tokens')) is int and hints['max_new_tokens'] == 2
            and (hints.get('generation_projection') == MODE if opted_in else 'generation_projection' not in hints))
        checks[base + 'call_order'] = (row.get('attempted') is True and _ordered(row.get('submitted_at'), row.get('ended_at'))
            and (previous_end is None or _ordered(previous_end, row.get('submitted_at'))))
        previous_end = row.get('ended_at')
        records = _list(row.get('decoded_responses'))
        one = len(records) == 1 and type(records[0]) is dict
        receipt = records[0] if one else {}
        filenames.append(receipt.get('file'))
        try:
            decoded = _safe_load(tensor_loader, receipt.get('file'))
        except (OSError, ValueError, TypeError, RuntimeError, KeyError):
            decoded = None
        decoded_ok = type(decoded) in (tuple, list) and len(decoded) == 4 and type(decoded[1]) is dict
        checks[base + 'one_actual_decoded_tuple'] = one and decoded_ok and receipt.get('label') == label
        checks[base + 'no_kv_in_actual_tree'] = decoded_ok and not _kv_paths(decoded) and not _kv_paths(row.get('metrics'))
        try:
            checks[base + 'actual_wire_binding'] = decoded_ok and _wire_matches(decoded, receipt)
            if stage == 'pressure_resume':
                checks[base + 'owning_receive_evidence'] = decoded_ok and _wire_matches(decoded, receipt, owning=True)
        except (ValueError, TypeError, RuntimeError, OverflowError):
            checks[base + 'actual_wire_binding'] = False
            if stage == 'pressure_resume':
                checks[base + 'owning_receive_evidence'] = False
        metrics = decoded[1] if decoded_ok else {}
        decoded_rows[label] = dict(metrics=metrics, status=decoded[2] if decoded_ok else None,
                                   message=decoded[3] if decoded_ok else None)
        if spec['refused']:
            checks[base + 'actual_typed_preallocation_refusal'] = (decoded_ok and decoded[0] is None
                and decoded[2] == receipt.get('status') == 'error' and decoded[3] == receipt.get('message')
                and _physical_refusal(metrics, decoded[3])
                and row.get('expected_refusal') is True and row.get('returned_tensor') is None
                and row.get('generation') is None and 'generation' not in metrics)
            continue
        checks[base + 'delivered_success'] = (decoded_ok and decoded[2] == receipt.get('status') == 'success'
            and decoded[3] == receipt.get('message') and row.get('response_received') is True
            and not any(row.get(k) for k in ('error', 'failure', 'evidence_error', 'lifecycle_errors'))
            and _ordered(row.get('submitted_at'), row.get('response_at'), row.get('ended_at')))
        try:
            value = _safe_load(tensor_loader, row.get('returned_tensor'))
            native_value = _safe_load(native_tensor_loader, f"{spec['case_id']}-v{visit}-cached-logits.pt")
        except (OSError, ValueError, TypeError, RuntimeError, KeyError):
            value, native_value = None, None
        shape, generation = [1, 1, VOCAB], _object(row.get('generation'))
        payload_ok = _tensor(value, shape)
        checks[base + 'finite_entire_payload'] = (payload_ok and decoded_ok and _tensor(decoded[0], shape)
            and torch.equal(value, decoded[0]) and _shape(row.get('result_shape'), shape)
            and row.get('result_dtype') == 'torch.float32' and row.get('returned_tensor') == label + '-returned.pt')
        ids = generation.get('generated_ids')
        ids_ok = _tokens(ids, 2)
        checks[base + 'actual_generation_boundary'] = (ids_ok and generation.get('contract') == 'generation/1'
            and all(type(generation.get(k)) is int and generation[k] == v for k, v in
                    {'generated_token_count': 2, 'requested_new_tokens': 2, 'cached_generated_tokens': 1}.items())
            and _tokens(generation.get('pending_suffix'), 1) and generation['pending_suffix'] == ids[-1:]
            and generation.get('stop_on_eos') is False and generation.get('stop_reason') == 'max_new_tokens'
            and _plain_equal(generation, metrics.get('generation'))
            and _plain_equal(generation, _object(row.get('metrics')).get('generation'))
            and _plain_equal(row.get('generated_ids'), ids))
        checks[base + 'projection_or_default_contract'] = _projection(generation, 'long', opted_in, len(sent))
        expected = _object(refs.get((spec['case_id'], visit)))
        checks[base + 'independent_native_ids_prefix_and_entire_vector'] = (ids_ok and ids == expected.get('generated_ids')
            and full == expected.get('prompt_ids') and payload_ok and _tensor(native_value, [VOCAB])
            and torch.equal(value.reshape(VOCAB), native_value) and int(value[0, 0].argmax()) == ids[-1])
        if not visit:
            first_ids[owner] = list(ids) if ids_ok else []
        for step in range(2):
            prefix = identity(full + ids[:step]) if ids_ok else None
            token = ids[step] if ids_ok else None
            witnesses = scorebook.get((prefix, token), [])
            regrets = [s['max_logit'] - s['selected_logit'] for s in witnesses
                       if _number(s.get('max_logit')) and _number(s.get('selected_logit'))]
            checks[base + f'fp32_actual_prefix_token_{step}'] = (bool(witnesses) and len(regrets) == len(witnesses)
                and all(0 <= r <= .05 for r in regrets))
            numerical.append(dict(label=label, step=step, prefix_sha256=prefix, chosen=token,
                reused_witness_count=len(witnesses), max_regret_nats=max(regrets) if regrets else None))
    checks['unique_actual_decoded_files'] = (len(filenames) == len(specs) and all(type(x) is str for x in filenames)
                                           and len(set(filenames)) == len(filenames))
    if stage in ('pressure', 'pressure_resume'):
        before, after = indexed.get('target_refused', {}), indexed.get('target_v0', {})
        checks['same_target_contract_across_refusal'] = all(_plain_equal(before.get(k), after.get(k))
            for k in ('id', 'case_id', 'visit', 'sent_ids', 'full_prompt_ids', 'hints'))
    return dict(valid=all(checks.values()), checks=checks, source_gate=source_gate, numerical=numerical,
                decoded=decoded_rows, offered_calls=len(specs), observed_calls=len(rows),
                delivered_responses=sum(not s['refused'] for s in specs))


def public_lifecycle_facts(report, worker_final):
    """Actual placement and executor receipts; no phase ACK substitutes for state."""
    data, final = _object(report), _object(worker_final)
    stage, run_id = data.get('stage'), data.get('run_id')
    specs = call_inventory(stage)
    observations = _object(data.get('observations'))
    rows = {_object(r).get('label'): _object(r) for r in _list(data.get('rows'))}
    checks, drops = {}, []
    owners = list(dict.fromkeys(s['owner'] for s in specs))
    sid = lambda owner: f'r9w-{run_id}-{owner}'
    closed = _object(data.get('close'))
    checks['all_selected_authoritative_close_acks'] = set(closed) == {sid(o) for o in owners} and all(
        _object(reply).get('status') == 'success' and _object(reply).get('session_id') == name
        for name, reply in closed.items())
    for tag, observed in [('before', observations.get('before')), ('final', observations.get('final')), ('worker_final', final)]:
        item = _object(observed)
        checks[tag + '.all_owners_absent'] = item.get('sessions') == {} and item.get('host_mappings') == {}
    for owner in owners:
        item = _object(observations.get(sid(owner) + ':closed'))
        checks[owner + '.actual_close_absence'] = (type(item.get('sessions')) is dict and sid(owner) not in item['sessions']
            and type(item.get('host_mappings')) is dict and sid(owner) not in item['host_mappings'])

    def placement(tag, resident, parked):
        item = _object(observations.get(tag))
        sessions, host = _object(item.get('sessions')), _object(item.get('host_mappings'))
        valid = (type(item.get('sessions')) is dict and set(sessions) == {sid(o) for o in [*resident, *parked]}
                 and _plain_equal(host, {sid(o): n * KV_BYTES_PER_TOKEN for o, n in parked.items()}))
        for owner, length in {**resident, **parked}.items():
            state = _object(sessions.get(sid(owner)))
            is_parked = owner in parked
            valid &= (type(state.get('device_bytes')) is int and state['device_bytes'] == (0 if is_parked else length * KV_BYTES_PER_TOKEN)
                and state.get('kv_resident') is (not is_parked) and state.get('is_swapped') is is_parked
                and (state.get('cache_len') is None if is_parked else type(state.get('cache_len')) is int and state['cache_len'] == length))
        checks[tag + '.exact_placement_inventory'] = bool(valid)
        return item

    phases = _list(data.get('phases'))
    is_pressure = stage in ('pressure', 'pressure_resume')
    expected_phases = [(sid(o), 'IO_WAIT') for o in (owners if not is_pressure else [f'blocker{i}' for i in range(4)])]
    if not is_pressure:
        expected_phases.append((sid('s000'), 'COMPUTE'))
    elif stage == 'pressure_resume':
        expected_phases.extend((sid(f'blocker{i}'), 'COMPUTE') for i in range(4))
    checks['exact_phase_inventory_and_acks'] = ([(p.get('id'), p.get('phase')) for p in phases if type(p) is dict] == expected_phases
        and len(phases) == len(expected_phases) and all(type(p) is dict and p.get('ack') is True and not p.get('error')
            and _ordered(p.get('started_at'), p.get('ended_at')) for p in phases))
    if stage in ('small', 'fleet'):
        parked = {}
        previous_park = None
        for index, owner in enumerate(owners):
            first = placement('first_' + owner, {owner: 8193}, parked)
            parked[owner] = 8193
            park = placement('parked_' + owner, {}, parked)
            phase = _object(phases[index]) if len(phases) > index else {}
            row = rows.get(owner + '_v0', {})
            checks[owner + '.generation_then_real_park_order'] = (_ordered(row.get('response_at'), first.get('t'),
                phase.get('started_at'), phase.get('ended_at'), park.get('t'))
                and (previous_park is None or _ordered(previous_park, row.get('submitted_at'))))
            previous_park = park.get('t')
            a, b = first.get('cuda_allocated'), park.get('cuda_allocated')
            good = _int(a) and _int(b) and a - b >= KV_BYTES
            checks[owner + '.actual_aggregate_live_drop'] = good
            drops.append(dict(owner=owner, logical_kv_bytes=KV_BYTES, aggregate_live_drop_bytes=a - b if _int(a) and _int(b) else None))
        barrier = placement('barrier_parked', {}, parked)
        restored = placement('restored_s000', {'s000': 8193}, {})
        continued = placement('continued_s000', {'s000': 8203}, {})
        last_phase = _object(phases[-1]) if phases else {}
        resumed = rows.get('s000_v1', {})
        checks['barrier_then_restore_and_actual_continuation_order'] = _ordered(previous_park, barrier.get('t'),
            last_phase.get('started_at'), last_phase.get('ended_at'), restored.get('t'), resumed.get('submitted_at'),
            resumed.get('response_at'), continued.get('t'), _object(observations.get(sid('s000') + ':closed')).get('t'))
        for owner in owners[1:]:
            checks[owner + '.closed_between_barrier_and_restore'] = _ordered(barrier.get('t'),
                _object(observations.get(sid(owner) + ':closed')).get('t'), last_phase.get('started_at'))
    if stage == 'pressure_resume':
        # Compile the new tail independently of the acquisition's offered list.
        previous_close = _object(observations.get(sid('target') + ':closed')).get('t')
        checks['target_finished_before_tail_close'] = _ordered(rows.get('target_v1', {}).get('response_at'), previous_close)
        for index in range(4):
            owner = f'blocker{index}'
            remaining = {f'blocker{i}': 8193 for i in range(index + 1, 4)}
            restored = placement('restored_' + owner, {owner: 8193}, remaining)
            continued = placement('continued_' + owner, {owner: 8203}, remaining)
            closed_at = placement(sid(owner) + ':closed', {}, remaining).get('t')
            phase = _object(phases[4 + index]) if len(phases) > 4 + index else {}
            row = rows.get(owner + '_v1', {})
            checks[owner + '.same_owner_resume_then_close_before_next_restore'] = _ordered(previous_close,
                phase.get('started_at'), phase.get('ended_at'), restored.get('t'), row.get('submitted_at'),
                row.get('response_at'), continued.get('t'), closed_at)
            previous_close = closed_at
    executions = _list(final.get('executions'))
    expected = [sid(s['owner']) for s in specs if not s['refused']]
    checks['actual_below_admission_execution_inventory'] = len(executions) == len(expected) and [_object(e).get('id') for e in executions] == expected
    checks['actual_executor_source_and_success'] = bool(executions) and all(
        type(e) is dict and e.get('dtype') == 'torch.float16' and e.get('revision') == REVISION
        and e.get('attention') == 'sdpa' and e.get('success') is True and _ordered(e.get('started'), e.get('ended')) for e in executions)
    return dict(valid=all(checks.values()), checks=checks, aggregate_live_drops=drops,
                final_execution_count=len(executions), barrier=observations.get('barrier_parked'))


def _host_leaves(rows, count):
    ranges = []
    valid = type(rows) is list and len(rows) == count
    for row in _list(rows):
        r = _object(row)
        valid &= (_shape(r.get('shape'), [1, 4, 8193, 128]) and r.get('dtype') == 'torch.float16'
            and r.get('device') == 'cpu' and r.get('pinned') is True
            and type(r.get('logical_bytes')) is int and r['logical_bytes'] == KV_BYTES // 56
            and r.get('storage_bytes') == r.get('logical_bytes') and _int(r.get('storage_cdata'), 1)
            and _int(r.get('data_ptr'), 1) and r.get('storage_data_ptr') == r.get('data_ptr'))
        if _int(r.get('storage_data_ptr'), 1) and _int(r.get('storage_bytes'), 1):
            ranges.append((r['storage_data_ptr'], r['storage_bytes']))
    ranges.sort()
    return bool(valid and len(ranges) == count and all(a + size <= b for (a, size), (b, _) in zip(ranges, ranges[1:])))


def _owners_empty(value):
    item = _object(value)
    return (all(item.get(k) == {} for k in ('sessions', 'host_mappings', 'host_tensors'))
        and all(item.get(k) == [] for k in ('control_image_ids', 'pending_execution_ids', 'retained_execution_result_ids'))
        and type(item.get('leases')) is dict and all(_object(r).get('state') == 'cleaned'
            and _object(r).get('refs') == [] and _object(r).get('reference_count') == {}
            and _object(r).get('cleanup_in_progress') is False for r in item['leases'].values()))


def _staging_geometry(value):
    tensor = _object(value)
    return (_shape(tensor.get('shape'), [32 * MIB]) and tensor.get('dtype') == 'torch.uint8'
        and tensor.get('device') == 'cpu' and tensor.get('pinned') is True and tensor.get('contiguous') is True
        and all(type(tensor.get(k)) is int and tensor[k] == 32 * MIB for k in ('logical_bytes', 'storage_bytes'))
        and _int(tensor.get('storage_cdata'), 1) and _int(tensor.get('data_ptr'), 1)
        and tensor.get('storage_data_ptr') == tensor.get('data_ptr'))


def staging_facts(raw, public):
    """The persistent process staging owner is separate from session KV owners.

Identity and actual metadata are compared across observations; the helper's
same_tensor/metadata_matches_capture verdicts cannot grant this gate by themselves.
The original zero-segment/zero-reserved requirement remains in shutdown_facts.
"""
    data, report = _object(raw), _object(public)
    owner = _object(data.get('staging_owner'))
    initial = _object(owner.get('tensor'))
    checks = {'captured_actual_named_pinned_owner': owner.get('schema') == 'r9w-vmu-staging/1'
        and owner.get('captured_at') == 'observer_started' and _int(owner.get('captured_ns'))
        and _int(owner.get('vmu_identity'), 1) and owner.get('device_id') == 0 and owner.get('attribute') == 'staging'
        and type(owner.get('declared_bytes')) is int and owner['declared_bytes'] == 32 * MIB
        and _int(owner.get('tensor_identity'), 1) and _staging_geometry(initial)}
    host = _object(owner.get('host_allocator_at_capture'))
    checks['actual_pre_serving_host_footprint'] = (_int(host.get('allocation.current'), 1)
        and _int(host.get('segment.current'), 1) and _int(host.get('reserved_bytes.current'))
        and host['reserved_bytes.current'] >= 32 * MIB)

    def same(value):
        state = _object(value)
        return (state.get('vmu_alive') is True and state.get('global_owner_same') is True
            and state.get('field_is_none') is False and state.get('tensor_weak_alive') is True and state.get('storage_expired') is False
            and type(state.get('current_declared_bytes')) is int and state['current_declared_bytes'] == 32 * MIB
            and state.get('current_vmu_identity') == owner.get('vmu_identity')
            and state.get('global_vmu_identity') == owner.get('vmu_identity')
            and state.get('current_tensor_identity') == owner.get('tensor_identity')
            and _staging_geometry(state.get('current_tensor')) and _plain_equal(state.get('current_tensor'), initial))

    observed = [_object(_object(o).get('resource_gate')).get('shutdown') for o in _object(report.get('observations')).values()]
    states = [o.get('process_staging') for o in observed if type(o) is dict]
    states += [_object(data.get(k)).get('process_staging') for k in ('owners_before_stop', 'owners_after_stop', 'owners_after_loop')]
    checks['same_owner_retained_through_serving_and_stopping'] = len(states) >= 6 and all(same(state) for state in states)
    checks['actual_same_owner_immediately_before_release'] = same(owner.get('before_release'))
    after = _object(owner.get('after_gc'))
    checks['only_named_field_detached_and_cpp_storage_expired'] = (owner.get('released') is True
        and after.get('vmu_alive') is True and after.get('global_owner_same') is True
        and after.get('current_vmu_identity') == owner.get('vmu_identity') and after.get('global_vmu_identity') == owner.get('vmu_identity')
        and after.get('field_is_none') is True and after.get('current_tensor') is None and after.get('current_tensor_identity') is None
        and type(after.get('current_declared_bytes')) is int and after['current_declared_bytes'] == 32 * MIB
        and after.get('tensor_weak_alive') is False and after.get('storage_expired') is True)
    events = _list(data.get('events'))
    names = ('vmu_staging_captured', 'observer_started', 'after_loop', 'fence_end', 'vmu_staging_release_begin', 'vmu_staging_released', 'gc_begin', 'gc_end', 'drain_begin')
    index = {name: [e for e in events if _object(e).get('event') == name] for name in names}
    event_ok = all(len(rows) == 1 for rows in index.values())
    checks['release_after_real_quiescence_and_final_fence_before_gc_drain'] = (event_ok
        and _ordered(*[_object(index[name][0]).get('monotonic_ns') for name in names])
        and owner.get('captured_ns') == _object(index['vmu_staging_captured'][0]).get('monotonic_ns')
        and owner.get('release_begin_ns') == _object(index['vmu_staging_release_begin'][0]).get('monotonic_ns')
        and owner.get('released_ns') == _object(index['vmu_staging_released'][0]).get('monotonic_ns'))
    tracked = [r for r in _list(data.get('tracked_storages')) if _object(r).get('storage_cdata') == initial.get('storage_cdata')]
    checks['captured_staging_storage_in_final_weak_inventory'] = (len(tracked) == 1
        and all(_object(tracked[0]).get(k) == initial.get(k) for k in ('data_ptr', 'storage_data_ptr', 'storage_bytes', 'logical_bytes', 'shape', 'dtype', 'device', 'pinned'))
        and tracked[0].get('storage_expired') is True and tracked[0].get('tensor_wrappers_alive') == 0)
    return dict(valid=all(checks.values()), checks=checks, observed_owner=owner)


def shutdown_facts(raw, report):
    data, public = _object(raw), _object(report)
    stage, run_id = public.get('stage'), public.get('run_id')
    checks = {}
    env = _object(data.get('environment'))
    checks['enabled_exact_build_and_no_worker_failure'] = (data.get('schema') == 'r9w-shutdown/1' and data.get('enabled') is True
        and env.get('torch') == '2.8.0+cu128' and env.get('torch_git') == 'a1cb3cc05d46d198467bebbb6e8fba50a325d4e7'
        and env.get('cuda_build') == '12.8' and env.get('private_release_api') == 'torch._C._host_emptyCache'
        and data.get('worker_error') is None and data.get('errors') == [] and data.get('interpreter_exit_observed_here') is False)
    for tag in ('owners_before_stop', 'owners_after_stop', 'owners_after_loop'):
        checks[tag + '.actual_empty_owners'] = _owners_empty(data.get(tag))
    checks['server_stopped_after_loop'] = _object(data.get('owners_after_loop')).get('server_running') is False
    tasks, futures, executors, threads = (_list(data.get(k)) for k in ('tasks', 'futures', 'executors', 'threads'))
    checks['actual_tasks_and_futures_finished'] = bool(tasks) and bool(futures) and all(type(r) is dict
        and r.get('done') is True and r.get('error') is None and _ordered(r.get('created_ns'), r.get('completed_ns')) for r in tasks + futures)
    checks['actual_executors_and_owned_threads_ended'] = (bool(executors) and bool(threads)
        and {'registration_executor', 'default_executor'} <= {_object(r).get('kind') for r in executors}
        and all(type(r) is dict and r.get('shutdown') is True and type(r.get('threads')) is list
                and all(_object(t).get('alive') is False for t in r['threads']) for r in executors)
        and all(type(r) is dict and r.get('alive') is False and _int(r.get('ident'), 1) for r in threads))
    listeners = _object(data.get('listeners'))
    checks['actual_listeners_and_loop_closed'] = (set(listeners) == {'tcp_server', 'transport', 'result_transport'}
        and all(v is None or v is False for v in listeners.values()) and data.get('observation_listener_closed') is True
        and data.get('loop_closed') is True and data.get('lease_close_returned') is True)
    checks['no_unaccounted_python_producers'] = bool(_list(data.get('python_threads'))) and data.get('unaccounted_python_threads') == []
    progress = _list(data.get('progress_monitors'))
    checks['bounded_actual_progress_monitor_shutdown'] = type(data.get('progress_monitors')) is list and all(
        type(r) is dict and r.get('tqdm_version') == '4.70.0' and r.get('actual_type') == 'tqdm._monitor.TMonitor'
        and r.get('serving_quiescent') is True and r.get('known_lifecycle') is True
        and type(r.get('bars_before')) is int and r['bars_before'] == 0 and r.get('error') is None
        and _ordered(r.get('started_ns'), r.get('completed_ns')) and r['completed_ns'] - r['started_ns'] <= 5_000_000_000
        and _object(r.get('thread_after')).get('alive') is False
        and _object(r.get('thread_before')).get('ident') == _object(r.get('thread_after')).get('ident')
        and (r.get('stop_requested') is True and r.get('stop_event_after') is True
             and _ordered(r.get('started_ns'), r.get('stop_signal_ns'), r.get('completed_ns'))
            if _object(r.get('thread_before')).get('alive') is True else
            _object(r.get('thread_before')).get('alive') is False and r.get('stop_requested') is False)
        for r in progress)
    tracked = _list(data.get('tracked_storages'))
    checks['nonvacuous_cpp_storage_and_tensor_alias_expiry'] = (bool(tracked) and all(type(r) is dict
        and r.get('storage_expired') is True and type(r.get('tensor_wrappers_alive')) is int and r['tensor_wrappers_alive'] == 0
        and _int(r.get('storage_cdata'), 1) and bool(_list(r.get('sources'))) for r in tracked)
        and len({_object(r).get('storage_cdata') for r in tracked}) == len(tracked))
    copies = _list(data.get('copies'))
    is_pressure = stage in ('pressure', 'pressure_resume')
    owners = [f's{i:03}' for i in range(80 if stage == 'fleet' else 1)] if not is_pressure else [f'blocker{i}' for i in range(4)]
    expected = [('allocate_and_swap', f'r9w-{run_id}-{o}') for o in owners]
    if not is_pressure:
        expected += [('restore_and_copy', f'r9w-{run_id}-s000')]
    elif stage == 'pressure_resume':
        expected += [('restore_and_copy', f'r9w-{run_id}-{o}') for o in owners]
    checks['exact_actual_dma_call_inventory'] = (len(copies) == len(expected)
        and [(_object(r).get('direction'), _object(r).get('session_id')) for r in copies] == expected
        and [_object(r).get('index') for r in copies] == list(range(len(expected))))
    checks['all_real_dma_completion_events_observed'] = bool(copies) and all(type(r) is dict and r.get('success') is True
        and not r.get('error') and r.get('event_recorded') is True and r.get('event_ready_after_fence') is True
        and _ordered(r.get('started_ns'), r.get('returned_ns'))
        and (r.get('direction') != 'allocate_and_swap' or type(r.get('logical_bytes')) is int and r['logical_bytes'] == KV_BYTES) for r in copies)
    events = _list(data.get('events'))
    names = [_object(e).get('event') for e in events]
    required_events = ('before_server_stop', 'after_server_stop', 'after_loop', 'fence_begin', 'fence_end',
                       'gc_begin', 'gc_end', 'quiescent', 'drain_begin', 'drain_end', 'finished')
    event_rows = {name: [e for e in events if _object(e).get('event') == name] for name in required_events}
    event_inventory = all(len(r) == 1 for r in event_rows.values())
    checks['actual_shutdown_event_order'] = (bool(events) and _ordered(*[_object(e).get('monotonic_ns') for e in events])
        and event_inventory and _ordered(*[event_rows[n][0]['monotonic_ns'] for n in required_events]))
    checks['copy_events_bound_to_actual_receipts'] = (len([e for e in events if _object(e).get('event') == 'copy_begin']) == len(expected)
        and len([e for e in events if _object(e).get('event') == 'copy_return']) == len(expected)
        and all(any(_object(e).get('event') == 'copy_begin' and e.get('index') == i and e.get('direction') == direction
                    and e.get('session_id') == sid for e in events) for i, (direction, sid) in enumerate(expected)))
    snapshots = _object(data.get('host_snapshots'))
    stages = ('before_fence', 'after_fence', 'after_gc', 'after_drain')
    hosts = {s: _object(_object(snapshots.get(s)).get('host')) for s in stages}
    keys = ('allocation.current', 'segment.current', 'reserved_bytes.current', 'num_host_alloc', 'num_host_free')
    counters_ok = all(_int(h.get(k)) for h in hosts.values() for k in keys)
    checks['complete_physical_host_counters'] = counters_ok
    before, after = hosts['after_gc'], hosts['after_drain']
    checks['nonzero_cached_footprint_then_actual_host_drain'] = (counters_ok and before['segment.current'] > 0
        and before['reserved_bytes.current'] > 0 and all(after[k] == 0 for k in ('allocation.current', 'segment.current', 'reserved_bytes.current'))
        and after['num_host_free'] - before['num_host_free'] == before['segment.current']
        and after['num_host_alloc'] == before['num_host_alloc'])
    drain = _object(data.get('drain'))
    checks['one_actual_private_call_after_fence_gc_quiescence'] = (event_inventory and drain.get('requested') is True
        and drain.get('called') is True and drain.get('returned') is True and drain.get('api') == 'torch._C._host_emptyCache'
        and drain.get('start_ns') == event_rows['drain_begin'][0]['monotonic_ns']
        and drain.get('end_ns') == event_rows['drain_end'][0]['monotonic_ns']
        and _ordered(*[_object(snapshots.get(s)).get('monotonic_ns') for s in stages])
        and _ordered(_object(snapshots.get('after_gc')).get('monotonic_ns'), drain.get('start_ns'), drain.get('end_ns'),
                     _object(snapshots.get('after_drain')).get('monotonic_ns')))
    barrier = _object(_object(public.get('observations')).get('blockers_parked' if is_pressure else 'barrier_parked'))
    owned = _object(_object(barrier.get('resource_gate')).get('shutdown'))
    host_tensors = _object(owned.get('host_tensors'))
    expected_host = {f'r9w-{run_id}-{o}': KV_BYTES for o in owners}
    all_leaves = [leaf for leaves in host_tensors.values() for leaf in _list(leaves)]
    checks['simultaneous_real_host_image_ownership'] = (owned.get('host_mappings') == expected_host
        and owned.get('host_tensor_inventory_complete') is True and owned.get('host_tensor_inventory_scope') == 'complete_current'
        and set(host_tensors) == set(expected_host) and all(_host_leaves(leaves, 56) for leaves in host_tensors.values())
        and _host_leaves(all_leaves, 56 * len(owners)))
    barrier_host = _object(owned.get('host_allocator'))
    rounded = 56 * len(owners) * (16 * MIB)
    checks['actual_pinned_reserved_footprint'] = (_int(barrier_host.get('segment.current'))
        and barrier_host['segment.current'] >= 56 * len(owners) and _int(barrier_host.get('reserved_bytes.current'))
        and barrier_host['reserved_bytes.current'] >= rounded and _int(before.get('reserved_bytes.current'))
        and before['reserved_bytes.current'] >= rounded)
    tracked_by_storage = {_object(r).get('storage_cdata'): _object(r) for r in tracked}
    checks['barrier_storage_ids_were_watched_until_expiry'] = bool(all_leaves) and all(
        _object(leaf).get('storage_cdata') in tracked_by_storage and tracked_by_storage[leaf['storage_cdata']].get('storage_expired') is True
        for leaf in all_leaves)
    staging = staging_facts(data, public)
    checks.update({'staging.' + key: value for key, value in staging['checks'].items()})
    return dict(valid=all(checks.values()), checks=checks, selected_host_images=len(owners),
        selected_host_logical_bytes=len(owners) * KV_BYTES, selected_rounded_leaf_bytes=rounded,
        observed_barrier_host=barrier_host, observed_after_drain_host=after,
        process_staging=staging,
        active_bytes_counter_informational_only=after.get('allocated_bytes.current'),
        actual_drain_duration_s=(drain['end_ns'] - drain['start_ns']) / 1e9 if _ordered(drain.get('start_ns'), drain.get('end_ns')) else None)


def execution_facts(report, receipts, worker_final):
    data, actual = _object(report), _object(receipts)
    specs = [s for s in call_inventory(data.get('stage')) if not s['refused']]
    rows = {_object(r).get('label'): _object(r) for r in _list(data.get('rows'))}
    executions, forwards = _list(actual.get('executor_calls')), _list(actual.get('forward_calls'))
    checks = {'no_worker_failure': actual.get('worker_error') is None,
              'exact_executor_and_forward_inventory': len(executions) == len(specs) and len(forwards) == 2 * len(specs)}
    for index, spec in enumerate(specs):
        row = rows.get(spec['label'], {})
        e = _object(executions[index]) if index < len(executions) else {}
        fs = forwards[2 * index:2 * index + 2]
        checks[spec['label']] = (e.get('session_id') == row.get('id') and e.get('success') is True and e.get('error') is None
            and _ordered(e.get('started_ns'), *[_object(f).get('monotonic_ns') for f in fs], e.get('ended_ns'))
            and len(fs) == 2 and all(_object(f).get('session_id') == row.get('id') and _object(f).get('device') == 'cuda:0' for f in fs)
            and _shape(_object(fs[0]).get('shape'), [1, len(_list(row.get('sent_ids')))])
            and _shape(_object(fs[-1]).get('shape'), [1, 1]))
    final = _object(_object(worker_final).get('resource_gate'))
    checks['post_loop_receipts_match_last_worker_observation'] = (_plain_equal(actual.get('executor_calls'), final.get('executor_calls'))
        and _plain_equal(actual.get('forward_calls'), final.get('forward_calls')))
    if data.get('stage') in ('pressure', 'pressure_resume'):
        obs = _object(data.get('observations'))
        for tag, count in [('refusal_before', 6), ('refusal_after', 6), ('blockers_parked', 6), ('admitted_after', 7), ('continued', 8)]:
            value = _object(_object(obs.get(tag)).get('resource_gate'))
            checks[tag + '.actual_noop_or_new_forward_boundary'] = (_plain_equal(value.get('executor_calls'), executions[:count])
                and _plain_equal(value.get('forward_calls'), forwards[:2 * count]))
    return dict(valid=all(checks.values()), checks=checks, actual_executor_calls=len(executions), actual_model_forwards=len(forwards))


def _device_ranges(state, length):
    rows, ranges = _list(_object(state).get('ranges')), []
    good = len(rows) == 56
    for item in rows:
        r = _object(item)
        size = length * KV_BYTES_PER_TOKEN // 56
        good &= (_shape(r.get('shape'), [1, 4, length, 128]) and r.get('dtype') == 'torch.float16'
            and r.get('device') == 'cuda:0' and r.get('contiguous') is True
            and type(r.get('bytes')) is int and r['bytes'] == size and r.get('storage_bytes') == size and _int(r.get('address'), 1))
        if _int(r.get('address'), 1) and _int(r.get('bytes'), 1):
            ranges.append((r['address'], r['bytes']))
    ranges.sort()
    return ranges if good and all(a + size <= b for (a, size), (b, _) in zip(ranges, ranges[1:])) else None


def pressure_facts(raw, report, decoded):
    data, public = _object(raw), _object(report)
    checks, run_id = {}, public.get('run_id')
    config = dict(blocker_count=4, max_live_device_bytes=41 * GIB, max_ballast_bytes=40 * GIB,
        min_host_available_bytes=8 * GIB, target_shortfall_bytes=128 * MIB, tolerance_bytes=32 * MIB, ballast_chunk_bytes=GIB)
    checks['schema_fixed_prospective_caps_and_no_failure'] = (data.get('schema') == 'r9w-public-pressure-worker/1'
        and _plain_equal(data.get('configuration'), config) and data.get('failure') is None)
    snapshots = _object(data.get('snapshots'))
    tags = ('prepared', 'ballast_allocated', 'refusal_before', 'refusal_after', 'blockers_parked', 'admitted_after', 'continued', 'ballast_released')
    snap = {tag: _object(snapshots.get(tag)) for tag in tags}
    checks['fresh_ordered_complete_physical_snapshots'] = (all(all(_int(s.get(k)) for k in
        ('allocated', 'reserved', 'free', 'total', 'peak_allocated', 'peak_reserved', 'ballast_bytes', 'executor_begins', 'num_device_alloc', 'num_device_free'))
        and 0 < s['total'] and s['free'] <= s['total'] and s['allocated'] <= s['reserved']
        and s['allocated'] <= s['peak_allocated'] <= 41 * GIB and s['reserved'] <= s['peak_reserved']
        and _int(s.get('host_available_bytes')) and s['host_available_bytes'] >= 8 * GIB
        for s in snap.values()) and _ordered(*[snap[t].get('monotonic_ns') for t in tags]))
    checks['fixed_physical_device_total'] = len({s.get('total') for s in snap.values()}) == 1
    observations = _object(public.get('observations'))
    checks['client_binds_fresh_pressure_observations'] = all(_plain_equal(_object(observations.get(tag)).get('pressure_observation'), snap[tag])
        for tag in ('refusal_before', 'refusal_after', 'blockers_parked', 'admitted_after', 'continued'))
    rows = {_object(r).get('label'): _object(r) for r in _list(public.get('rows'))}
    specs = [s for s in call_inventory(public.get('stage')) if not s['refused']]
    executions = _list(data.get('executions'))
    inventory_key = ('twelve' if public.get('stage') == 'pressure_resume' else 'eight') + '_actual_same_model_public_generation_executions'
    checks[inventory_key] = len(executions) == len(specs) and len({_object(e).get('model_identity') for e in executions}) == 1
    for index, spec in enumerate(specs):
        e = _object(executions[index]) if index < len(executions) else {}
        request, row = _object(e.get('request')), rows.get(spec['label'], {})
        params = _object(request.get('generation_params'))
        checks['execution.' + spec['label']] = (type(e.get('index')) is int and e['index'] == index and e.get('session_id') == row.get('id')
            and e.get('completed') is True and not e.get('capture_error') and not e.get('error')
            and _ordered(e.get('began_ns'), e.get('ended_ns')) and _int(e.get('memory_peak_bytes'), 1)
            and e.get('known_logits_floor_bytes') == VOCAB * 6 and e.get('cache_supplied') is bool(spec['visit'])
            and request.get('input_ids') == [row.get('sent_ids')] and request.get('execution_phase') == 'llm_prefill'
            and request.get('model_class') == 'transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM'
            and request.get('model_revision') == REVISION and params.get('generation_projection') == MODE
            and type(params.get('max_new_tokens')) is int and params['max_new_tokens'] == 2
            and params.get('do_sample', False) is False and params.get('stop_on_eos', False) is False
            and e.get('request_sha256') == hashlib.sha256(json.dumps(request, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            and _projection({'projection': e.get('projection')}, 'long', True, len(_list(row.get('sent_ids')))))
    plan, calibrated = _object(data.get('plan')), _object(_object(data.get('plan')).get('calibration'))
    prepared = snap['prepared']
    highwater = _object(_object(prepared.get('controller')).get('workspace_highwater_bytes')).get('prefill')
    peaks = [_object(e).get('memory_peak_bytes') for e in executions]
    arithmetic_ready = (_int(highwater, 1) and len(peaks) == len(specs) and all(_int(p, 1) for p in peaks)
        and all(_int(prepared.get(k)) for k in ('free', 'allocated')))
    ballast = threshold = overlap = None
    if arithmetic_ready:
        required, margin = max(highwater, VOCAB * 6), int(2.5 * GIB)
        threshold, target = required + margin, required + margin - 128 * MIB
        ballast = (prepared['free'] - target) // (2 * MIB) * (2 * MIB)
        peak_screen = max(required, peaks[0], KV_BYTES + peaks[1])
        expected = dict(required_bytes=required, phase='llm_prefill', phase_highwater_bytes=highwater,
            known_logits_floor_bytes=VOCAB * 6, safety_margin_bytes=margin, threshold_bytes=threshold,
            target_free_bytes=target, expected_free_bytes=prepared['free'] - ballast, ballast_bytes=ballast,
            blocker_release_bytes=4 * KV_BYTES, before_live_bound=prepared['allocated'] + ballast,
            after_peak_screen_bytes=prepared['allocated'] + ballast - 4 * KV_BYTES + peak_screen,
            calibrated_peak_screen_bytes=peak_screen)
        checks['independently_recomputed_one_shot_plan'] = (all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items())
            and _plain_equal(plan.get('basis_memory'), prepared) and 0 < ballast <= 40 * GIB
            and max(expected['before_live_bound'], expected['after_peak_screen_bytes']) <= 41 * GIB
            and prepared['free'] - ballast > margin and highwater >= max(peaks[:6])
            and calibrated.get('warm_first_peak_bytes') == peaks[0] and calibrated.get('warm_resume_peak_bytes') == peaks[1]
            and calibrated.get('warm_first_resident_bytes') == KV_BYTES and calibrated.get('phase_highwater_bytes') == highwater
            and calibrated.get('known_logits_floor_bytes') == VOCAB * 6 and calibrated.get('safety_margin_bytes') == margin
            and plan.get('host_park_logical_bytes') == 4 * KV_BYTES and plan.get('host_park_reserved_bound_bytes') == 224 * 16 * MIB
            and _int(prepared.get('host_available_bytes')) and prepared['host_available_bytes'] >= 224 * 16 * MIB + 8 * GIB)
        checks['actual_ballast_and_no_retuning_across_boundary'] = (all(snap[t].get('ballast_bytes') == ballast for t in tags[1:-1])
            and prepared.get('ballast_bytes') == snap['ballast_released'].get('ballast_bytes') == 0
            and snap['ballast_allocated'].get('allocated') == prepared['allocated'] + ballast
            and all(_int(snap[t].get('free')) and margin < snap[t]['free'] < threshold
                and abs(snap[t]['free'] - target) <= 32 * MIB for t in ('ballast_allocated', 'refusal_before', 'refusal_after')))
    else:
        checks['independently_recomputed_one_shot_plan'] = checks['actual_ballast_and_no_retuning_across_boundary'] = False
    policies = {t: _object(s.get('controller')) for t, s in snap.items()}
    checks['unchanged_margin_no_retries_and_highwater_retained'] = all(p.get('safety_margin_bytes') == int(2.5 * GIB)
        and all(p.get(k) == 0 for k in ('retry_count', 'telemetry_errors', 'cache_reclaim_errors', 'active'))
        and _int(_object(p.get('workspace_highwater_bytes')).get('prefill'), 1)
        and _object(p.get('workspace_highwater_bytes'))['prefill'] >= highwater for p in policies.values()) if _int(highwater, 1) else False
    blockers, target_sid = [f'r9w-{run_id}-blocker{i}' for i in range(4)], f'r9w-{run_id}-target'
    old_ranges = []
    for tag in ('prepared', 'refusal_after', 'blockers_parked', 'admitted_after', 'continued'):
        sessions, host = _object(snap[tag].get('sessions')), _object(snap[tag].get('host_mappings'))
        parked = tag in ('blockers_parked', 'admitted_after', 'continued')
        good = set(sessions) == set(blockers + ([] if tag == 'prepared' else [target_sid])) and host == ({sid: KV_BYTES for sid in blockers} if parked else {})
        for sid in blockers:
            state = _object(sessions.get(sid))
            ranges = _device_ranges(state, 8193) if not parked else []
            good &= (state.get('kv_resident') is (not parked) and state.get('is_swapped') is parked
                and state.get('device_bytes') == (0 if parked else KV_BYTES)
                and state.get('cache_len') == (None if parked else 8193)
                and (state.get('ranges') == [] if parked else ranges is not None))
            if tag == 'prepared' and ranges is not None:
                old_ranges += ranges
        if tag != 'prepared':
            state = _object(sessions.get(target_sid))
            length = 8193 if tag == 'admitted_after' else 8203 if tag == 'continued' else None
            good &= (state.get('kv_resident') is (length is not None) and state.get('is_swapped') is False
                and state.get('cache_len') == length and state.get('device_bytes') == (length * KV_BYTES_PER_TOKEN if length else 0)
                and state.get('step_count') == (3 if tag == 'admitted_after' else 5 if tag == 'continued' else 1)
                and state.get('had_authoritative_kv') is (length is not None)
                and (_device_ranges(state, length) is not None if length else state.get('ranges') == []))
        checks['actual_placement.' + tag] = bool(good)
    old_ranges.sort()
    checks['four_disjoint_real_blocker_images'] = len(old_ranges) == 224 and all(a + size <= b for (a, size), (b, _) in zip(old_ranges, old_ranges[1:]))
    a, b = snap['refusal_after'].get('allocated'), snap['blockers_parked'].get('allocated')
    checks['identified_kv_park_has_real_aggregate_live_release'] = _int(a) and _int(b) and a - b >= 4 * KV_BYTES
    for before_tag, after_tag, admitted in [('refusal_before', 'refusal_after', False), ('blockers_parked', 'admitted_after', True)]:
        p, q = policies[before_tag], policies[after_tag]
        sample = _object(q.get('last_sample'))
        good = (arithmetic_ready and set(sample) == set(RESERVATION_FIELDS) and sample.get('phase') == 'llm_prefill'
            and all(_int(sample.get(k)) for k in RESERVATION_FIELDS[1:])
            and sample.get('required_bytes') == plan.get('required_bytes')
            and sample.get('safety_margin_bytes') == int(2.5 * GIB)
            and all(_int(policy.get(k)) for policy in (p, q) for k in ('admitted', 'rejected', 'cache_reclaim_attempts'))
            and q['admitted'] - p['admitted'] == int(admitted) and q['rejected'] - p['rejected'] == int(not admitted)
            and _int(snap[after_tag].get('executor_begins')) and _int(snap[before_tag].get('executor_begins'))
            and snap[after_tag].get('executor_begins') - snap[before_tag].get('executor_begins') == int(admitted))
        if admitted:
            good &= _int(sample.get('free_bytes')) and _int(threshold) and sample['free_bytes'] >= threshold
        else:
            refusal = _object(decoded.get('target_refused'))
            metrics = _object(refusal.get('metrics'))
            good &= (_plain_equal(sample, {k: metrics.get(k) for k in RESERVATION_FIELDS})
                and refusal.get('status') == 'error' and _physical_refusal(metrics, refusal.get('message'))
                and _int(sample.get('free_bytes')) and _int(threshold) and sample['free_bytes'] < threshold
                and q.get('cache_reclaim_attempts', 0) - p.get('cache_reclaim_attempts', 0) == 1)
        checks['real_public_admission.' + after_tag] = bool(good)
    new_ranges = _device_ranges(_object(snap['admitted_after'].get('sessions')).get(target_sid), 8193)
    if len(old_ranges) == 224 and new_ranges is not None:
        overlap = sum(max(0, min(a + n, b + m) - max(a, b)) for a, n in old_ranges for b, m in new_ranges)
    operations = [_object(_object(c).get('command')).get('op') for c in _list(data.get('commands'))]
    checks['one_prepare_one_ballast_no_hidden_retune'] = (operations.count('pressure_prepare') == 1 and operations.count('pressure_allocate') == 1
        and operations.count('pressure_release') == 2 and all(op in ('pressure_prepare', 'pressure_allocate', 'pressure_release', 'pressure_observe') for op in operations)
        and all(_object(c).get('completed') is True and not _object(c).get('error')
            and _ordered(_object(c).get('began_ns'), _object(c).get('ended_ns')) for c in _list(data.get('commands'))))
    checks['actual_final_ballast_and_session_release'] = snap['ballast_released'].get('sessions') == {} and snap['ballast_released'].get('host_mappings') == {} and snap['ballast_released'].get('ballast_bytes') == 0
    if public.get('stage') == 'pressure_resume':
        tail_tags = [target_sid + ':closed']
        for index in range(4):
            tail_tags += [f'restored_blocker{index}', f'continued_blocker{index}', blockers[index] + ':closed']
        tail = {tag: _object(snapshots.get(tag)) for tag in tail_tags}
        checks['tail_same_ballast_and_physical_caps'] = all(
            s.get('ballast_bytes') == ballast and _int(ballast, 1)
            and all(_int(s.get(k)) for k in ('allocated', 'reserved', 'peak_allocated', 'peak_reserved', 'free', 'total'))
            and s['allocated'] <= s['reserved'] <= s['peak_reserved']
            and s['allocated'] <= s['peak_allocated'] <= 41 * GIB
            and 0 <= s['free'] <= s['total'] == prepared.get('total')
            and _int(s.get('host_available_bytes')) and s['host_available_bytes'] >= 8 * GIB
            for s in tail.values())
        checks['tail_observations_bound_and_ordered_before_ballast_release'] = (
            all(_plain_equal(_object(observations.get(tag)).get('pressure_observation'), tail[tag]) for tag in tail_tags)
            and _ordered(snap['continued'].get('monotonic_ns'), *[tail[tag].get('monotonic_ns') for tag in tail_tags],
                         snap['ballast_released'].get('monotonic_ns')))
        checks['tail_same_admission_policy_no_retry'] = all(
            _object(s.get('controller')).get('safety_margin_bytes') == int(2.5 * GIB)
            and all(_object(s.get('controller')).get(k) == 0 for k in ('retry_count', 'telemetry_errors', 'cache_reclaim_errors', 'active'))
            and _int(_object(_object(s.get('controller')).get('workspace_highwater_bytes')).get('prefill'), 1)
            and _int(highwater, 1)
            and _object(_object(s.get('controller')).get('workspace_highwater_bytes'))['prefill'] >= highwater
            for s in tail.values())
        for index in range(4):
            for prefix, count in [('restored', 8 + index), ('continued', 9 + index)]:
                tag = f'{prefix}_blocker{index}'
                checks[tag + '.actual_executor_boundary'] = tail[tag].get('executor_begins') == count
    return dict(valid=all(checks.values()), checks=checks, pressure_plan=plan,
        aggregate_live_release_bytes=a - b if _int(a) and _int(b) else None,
        observed_target_kv_address_overlap_bytes=overlap, overlap_is_not_a_driver_or_allocator_reuse_gate=True)


def reduce_stage(report, tensor_loader, native_reference, native_tensor_loader, fp32_scores, *, input_record,
                 worker_final, shutdown, pressure=None, execution_receipts=None, monitor_status=None,
                 monitor_events=None, child_events=None, exit_record=None, protocol=None):
    stage = _object(report).get('stage')
    output = numerical_facts(report, tensor_loader, native_reference, native_tensor_loader, fp32_scores, input_record)
    lifecycle = public_lifecycle_facts(report, worker_final)
    teardown = shutdown_facts(shutdown, report)
    executions = execution_facts(report, execution_receipts, worker_final)
    pressure_gate = pressure_facts(pressure, report, output['decoded']) if stage in ('pressure', 'pressure_resume') else None
    monitor = monitor_facts(monitor_status, monitor_events)
    exits, selected = _object(exit_record), _object(protocol)
    checks = {'actual_client_worker_exits_and_no_cleanup_failure': all(type(exits.get(k)) is int and exits[k] == 0 for k in ('client', 'worker'))
        and exits.get('failure') is None and exits.get('cleanup_errors') == [],
        'fixed_selected_protocol': selected.get('schema') == 'r9w-public-resource-protocol/1'
        and selected.get('stage') == stage and selected.get('offered_calls') == [s['label'] for s in call_inventory(stage)]}
    for role in ('client', 'worker'):
        receipts = [e for e in _list(child_events) if _object(e).get('event') == f'public_{role}_exit']
        checks[role + '.actual_waitpid_receipt'] = len(receipts) == 1 and _object(receipts[0]).get('returncode') == 0 and _int(_object(receipts[0]).get(role + '_pid'), 1)
    body = all(g['valid'] for g in (output, lifecycle, teardown, executions)) and (pressure_gate is None or pressure_gate['valid'])
    valid = body and all(checks.values()) and monitor['monitor_valid']
    return dict(schema='r9w-public-resource-audit/1', stage=stage, qualified=valid, body_valid=body,
        output_contract_valid=output['valid'], lifecycle_valid=lifecycle['valid'], shutdown_valid=teardown['valid'],
        execution_valid=executions['valid'], pressure_valid=None if pressure_gate is None else pressure_gate['valid'],
        process_exit_valid=all(v for k, v in checks.items() if k != 'fixed_selected_protocol'), monitor_valid=monitor['monitor_valid'],
        checks=checks, output=output, lifecycle=lifecycle, shutdown=teardown, executions=executions, pressure=pressure_gate, monitor=monitor,
        source_manifests_verified=False, selected_next_stage_flags={'allow_fleet': valid and stage == 'small', 'allow_pressure': valid and stage == 'fleet'}, scope=SCOPE)


def _read(path):
    return json.loads(Path(path).read_text())


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def auditor_cpu_gate(path, out):
    """Bind an optional later auditor freeze without rewriting acquisition lineage."""
    path, out = Path(path).resolve(), Path(out).resolve()
    verify(path)
    manifest_sha256 = digest(path / 'manifest.json')
    raw = _object(_read(path / 'result.json'))
    current = {str(HERE / name): digest(HERE / name) for name in ('audit.py', 'test_audit.py')}

    def actual_source_copies(root):
        entries = _list(_object(_read(root / 'source_manifest.json')).get('files'))
        for original, sha in current.items():
            rows = [r for r in entries if _object(r).get('original') == original]
            if len(rows) != 1:
                return False
            entry = rows[0]
            expected = Path('executed_source') / Path(original).relative_to(REPO)
            target = root / expected
            if (entry.get('file') != str(expected) or entry.get('sha256') != sha
                    or not target.resolve().is_relative_to(root) or not target.is_file()
                    or digest(target) != sha or entry.get('bytes') != target.stat().st_size):
                return False
        return True

    frozen = _object(raw.get('frozen_sources'))
    checks = dict(executed_passing_cpu=raw.get('stage') == 'cpu' and type(raw.get('returncode')) is int
            and raw['returncode'] == 0 and raw.get('passed') is True,
        no_recorded_failure=not (path / 'failure.json').exists() and not raw.get('failure'),
        unchanged_cpu_sources=_plain_equal(_read(path / 'source_check.json'), {'unchanged': True, 'changed': []}),
        current_auditor_in_passed_freeze=all(frozen.get(name) == sha for name, sha in current.items()),
        passed_freeze_bound_to_cpu_sources=_freeze_bound(frozen, _read(path / 'source_manifest.json')),
        actual_cpu_auditor_copies_match=actual_source_copies(path),
        actual_output_auditor_copies_match=actual_source_copies(out))
    verify(path)
    checks['cpu_capture_still_sealed'] = digest(path / 'manifest.json') == manifest_sha256
    return dict(valid=all(checks.values()), checks=checks, path=str(path),
        manifest_sha256=manifest_sha256, frozen_auditor_sources=current,
        scope='Later CPU-qualified auditor only; the original acquisition CPU gate and frozen_sources are unchanged.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--auditor-cpu-gate', type=Path,
                        help='optional separate CPU/source qualification for a changed auditor')
    parser.add_argument('--reference', type=Path, help='explicit relocated sealed native reference for pressure_resume')
    parser.add_argument('--oracle', type=Path, help='explicit relocated sealed FP32 reference for pressure_resume')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    outer = args.capture.resolve()
    extra = [*HERE.glob('*.py'), *HERE.glob('*.md')]
    for name in ('service_projection', 'resource_lifecycle'):
        extra += list((HERE.parent / name).glob('*.py'))
    out = capture(args.out.resolve(), extra=extra)
    status, events, result = None, [], None
    try:
        verify(outer)
        selected = _read(outer / 'result.json')
        native = args.reference.resolve() if args.reference else NATIVE
        oracle = args.oracle.resolve() if args.oracle else ORACLE
        if selected.get('stage') != 'pressure_resume' and (native != NATIVE or oracle != ORACLE):
            raise ValueError('relocated references require the pressure_resume stage')
        acquisition = outer / 'acquisition'
        status, events = _read(outer / 'worker.status.json'), _lines(outer / 'worker.events.jsonl')
        roots = (outer, acquisition, native, oracle)
        for root in roots:
            verify(root)
        manifests = {str(root): digest(root / 'manifest.json') for root in roots}
        inputs, public = _read(acquisition / 'input.json'), _read(acquisition / 'client_report.json')
        def loader(root):
            return lambda name: torch.load(root / name, map_location='cpu', weights_only=True)
        shutdown = _read(acquisition / 'shutdown/result.json')
        result = reduce_stage(public, loader(acquisition), _read(native / 'reference.json'), loader(native), _read(oracle / 'scores.json'),
            input_record=inputs, worker_final=_read(acquisition / 'worker_final.json'), shutdown=shutdown,
            pressure=_read(acquisition / 'pressure_worker.json') if selected['stage'] in ('pressure', 'pressure_resume') else None,
            execution_receipts=_read(acquisition / 'execution_receipts.json'), monitor_status=status, monitor_events=events,
            child_events=_lines(outer / 'worker.child_events.jsonl'), exit_record=_read(acquisition / 'exit.json'), protocol=_read(acquisition / 'protocol.json'))
        cpu = Path(selected['cpu_gate']).resolve()
        verify(cpu)
        cpu_result = _read(cpu / 'result.json')
        checks = dict(outer_monitor_matches_raw=_plain_equal(selected.get('monitor'), status),
            selected_stage_matches_public=selected.get('stage') == public.get('stage'),
            actual_source_freeze_bound=_freeze_bound(selected.get('frozen_sources'), _read(outer / 'source_manifest.json')),
            source_inventory_unchanged=_plain_equal(_read(outer / 'source_check.json'), {'unchanged': True, 'changed': []}),
            matching_executed_cpu_gate=digest(cpu / 'manifest.json') == selected.get('cpu_gate_manifest')
                and cpu_result.get('stage') == 'cpu' and cpu_result.get('returncode') == 0 and cpu_result.get('passed') is True
                and not (cpu / 'failure.json').exists() and _plain_equal(_read(cpu / 'source_check.json'), {'unchanged': True, 'changed': []})
                and _plain_equal(cpu_result.get('frozen_sources'), selected.get('frozen_sources')),
            qualification_not_inferred_from_driver=selected.get('qualification_inferred') is False,
            native_reference_bound=inputs.get('reference') == str(native) and inputs.get('reference_manifest_sha256') == manifests[str(native)]
                and selected.get('reference_manifest_sha256') == manifests[str(native)],
            fp32_reference_bound=inputs.get('oracle') == str(oracle) and inputs.get('oracle_manifest_sha256') == manifests[str(oracle)]
                and selected.get('oracle_manifest_sha256') == manifests[str(oracle)])
        if selected.get('stage') == 'pressure_resume':
            from dataclasses import asdict
            contract = _read(outer / 'prospective_contract.json')
            lineage = _object(selected.get('selected_prerequisite'))
            if lineage.get('role') == 'historical_pressure_lineage_only':
                lineage_root = Path(lineage['audit']).resolve()
                verify(lineage_root)
                historical = _read(lineage_root / 'reduction.json')
                checks['selected_pressure_lineage_accounted'] = (
                    lineage.get('current_source_qualification') is False
                    and digest(lineage_root / 'manifest.json') == lineage.get('audit_manifest_sha256')
                    and historical.get('qualified') is True and historical.get('stage') == 'pressure')
            else:
                checks['selected_pressure_lineage_accounted'] = _plain_equal(lineage,
                    dict(role='fresh_selected_cell_no_historical_lineage', current_source_qualification=False))
            checks['fixed_prospective_resume_contract'] = (
                selected.get('prospective_contract_sha256') == digest(outer / 'prospective_contract.json')
                and contract.get('schema') == 'r9w-pressure-resume-contract/1' and contract.get('stage') == 'pressure_resume'
                and _plain_equal(contract.get('monitor'), asdict(MonitorConfig(timeout=900)))
                and _plain_equal(status.get('bounds'), contract.get('monitor'))
                and _plain_equal(contract.get('pressure'), asdict(PressureConfig()))
                and contract.get('offered_calls') == [s['label'] for s in call_inventory('pressure_resume')]
                and contract.get('participating_host_payload_limit_bytes') == 32 * GIB
                and _object(contract.get('environment')).get('DJINN_HOST_PAYLOAD_LIMIT_BYTES') == str(32 * GIB)
                and contract.get('host_load_buffer_allowance_bytes') == 16 * MIB
                and contract.get('retain_immutable_sources') is False and contract.get('ring_turnover_enabled') is False
                and _object(contract.get('environment')).get('DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES') == str(16 * MIB)
                and _object(contract.get('environment')).get('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES') == '0'
                and _object(contract.get('environment')).get('DJINN_ENABLE_RING_TURNOVER') == '0'
                and _object(contract.get('environment')).get('DJINN_RING_TURNOVER_ALLOWED_MODELS') == ''
                and contract.get('response_observer') == 'merged-fleet-owned-decoded/1'
                and contract.get('response_receive_hashing') is True
                and contract.get('comparison') is False and contract.get('timing_qualified') is False)
        owners = {}
        for record in _list(shutdown.get('owner_observations')):
            name = _object(record).get('file')
            if type(name) is not str or not re.fullmatch(r'owners/[0-9]{4}\.json', name):
                raise ValueError('unsafe/missing raw owner snapshot')
            observed = _read(acquisition / 'shutdown' / name)
            stamp = record.get('monotonic_ns')
            if stamp in owners or observed.get('monotonic_ns') != stamp:
                raise ValueError('duplicate/mismatched owner snapshot')
            owners[stamp] = observed
        public_owners = [_object(_object(o).get('resource_gate')).get('shutdown') for o in _object(public.get('observations')).values()]
        public_owners += [shutdown.get(k) for k in ('owners_before_stop', 'owners_after_stop', 'owners_after_loop')]
        checks['actual_owner_snapshot_files_bound'] = bool(owners) and all(_plain_equal(o, owners.get(o.get('monotonic_ns')))
            for o in public_owners if type(o) is dict)
        for root in roots:
            verify(root)
        checks['sources_still_sealed'] = all(digest(Path(root) / 'manifest.json') == sha for root, sha in manifests.items())
        if args.auditor_cpu_gate is not None:
            result['auditor_cpu_gate'] = auditor_cpu_gate(args.auditor_cpu_gate, out)
            checks['matching_auditor_cpu_gate'] = result['auditor_cpu_gate']['valid']
        result.update(source_checks=checks, source_manifests_verified=all(checks.values()), source_manifests=manifests,
            source_capture=str(outer), source_manifest_sha256=manifests[str(outer)], frozen_sources=selected.get('frozen_sources'))
        result['qualified'] &= result['source_manifests_verified']
        if not result['qualified']:
            result['selected_next_stage_flags'] = {'allow_fleet': False, 'allow_pressure': False}
        write_json(out / 'reduction.json', result)
        return 0 if result['qualified'] else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        failure = dict(schema='r9w-public-resource-audit/1', qualified=False, source_manifests_verified=False,
            error=repr(exc), source_capture=str(outer), monitor=monitor_facts(status, events),
            partial_reduction=result, selected_next_stage_flags={'allow_fleet': False, 'allow_pressure': False}, scope=SCOPE)
        write_json(out / 'reduction.json', failure)
        return 2
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
