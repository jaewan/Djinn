"""Independent CPU reduction for one complete R9-X three-arm block.

These functions inspect raw receipts; source seals, installed-source compatibility,
and acquisition scheduling remain the outer runner's obligations. No worker is
launched here. A pure-function PASS is explicitly not source custody. Historical
FP32 scores are reusable only at the exact delivered causal prefix and token.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import torch

FLEET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLEET))
from fleet_common import MODEL, REVISION, KV_BYTES_PER_TOKEN, identity
from r9s_histories import extract_reference, extract_incumbent
from r9s_oracle import prepare_histories, reduce_scores
from r9s_incumbent import counter_delta, CACHE_METRICS, engine_config, sampling_kwargs
from public_resource_gate import audit as prior
from resource_lifecycle.audit import monitor_facts
from service_projection.reduce_smoke import (MODE, VOCAB, _object, _tokens,
    _number, _ordered, _plain_equal, _tensor, _shape, _kv_paths, _projection)

ARMS = ('djinn_park', 'incumbent_lmcache', 'incumbent_none')
KV_BYTES = 8193 * KV_BYTES_PER_TOKEN
SCOPE = ('One complete synthetic 80-session, two-G2-visit observation per arm; '
         'descriptive complete-work costs, not significance, SLO, task quality, '
         'maximum capacity, C2/C3 attribution or a new paper-core claim.')


def _list(value):
    return value if type(value) is list else []


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _done(checks, **values):
    return dict(valid=bool(checks) and all(checks.values()), checks=checks,
                errors=[k for k, v in checks.items() if not v],
                source_manifests_verified=False, **values)


def fixture_facts(fixture):
    data = _object(fixture)
    rows = _list(data.get('rows'))
    return (data.get('n') == 80 and data.get('context') == 8192
        and data.get('generated_tokens') == 2 and data.get('visits') == 2
        and data.get('model') == MODEL and data.get('revision') == REVISION
        and [_object(r).get('id') for r in rows] == [f'r9r-s{i:03d}' for i in range(80)]
        and all(_tokens(r.get('prompt_ids'), 8192) and _tokens(r.get('tool_ids'), 8) for r in rows))


def score_book(sources, expected_lineage=None):
    """Revalidate every source; preserve all duplicate witnesses (take worst).

    Each source is {histories, scores, [oracle_lineage_sha256]}. The caller binds
    those original objects to actual sealed FP32 acquisition sources. No score
    can be inferred from a nearby token, another history, or a producer PASS.
    """
    checks, book = {}, defaultdict(list)
    checks['nonempty_score_sources'] = bool(_list(sources))
    for index, source in enumerate(_list(sources)):
        row = _object(source)
        scores = _object(row.get('scores'))
        try:
            reduced = reduce_scores(row.get('histories'), scores)
            valid = reduced['qualified'] and _object(scores.get('reference')).get('projection') == 'full'
        except (ValueError, TypeError, KeyError):
            valid = False
        checks[f'source{index}.full_projection_independently_reduced'] = bool(valid)
        if expected_lineage is not None:
            checks[f'source{index}.oracle_lineage'] = row.get('oracle_lineage_sha256') == expected_lineage
        if valid:
            for item in scores['rows']:
                book[(item['prefix_sha256'], item['target_id'])].append(
                    dict(source_index=index, regret_nats=item['max_logit'] - item['selected_logit']))
    return _done(checks), book


def _score_delivery(book, prefix, token):
    witnesses = book.get((identity(prefix), token), [])
    regrets = [w['regret_nats'] for w in witnesses]
    good = bool(witnesses) and all(_number(v) and 0 <= v <= .05 for v in regrets)
    return good, dict(prefix_sha256=identity(prefix), chosen=token,
        reused_witness_count=len(witnesses), max_regret_nats=max(regrets) if regrets else None)


def public_output_facts(report, tensor_loader, native_reference, native_loader,
                        fp32_sources, input_record, *, oracle_lineage=None):
    """All 160 real decoded replies/full tensors and 320 actual-prefix tokens.

    Safe loaders accept a capture-local filename and return actual CPU tensors
    or decoded response tuples. Source/manifest validation is done by the caller.
    An invalid early row does not hide later delivered rows from this audit.
    """
    data, source, inputs = _object(report), _object(native_reference), _object(input_record)
    fixture = _object(source.get('fixture'))
    cases = {_object(c).get('id'): c for c in _list(fixture.get('rows'))}
    references = {(_object(r).get('id'), _object(r).get('visit')): r for r in _list(source.get('rows'))}
    run_id = data.get('run_id')
    specs = [(f's{i:03d}_v{v}', f'r9r-s{i:03d}', v) for v in (0, 1) for i in range(80)]
    rows = _list(data.get('rows'))
    checks = {
        'schema_and_run': data.get('schema') == 'r9x-public-cohort/1'
            and data.get('arm') == 'djinn_park' and type(run_id) is str
            and re.fullmatch('[a-f0-9]{12}', run_id) is not None and inputs.get('run_id') == run_id,
        'original_full_fixture': fixture_facts(fixture)
            and _plain_equal(inputs.get('cases'), fixture.get('rows'))
            and inputs.get('reference_fixture_sha256') == identity(fixture)
            and inputs.get('model') == MODEL and inputs.get('revision') == REVISION,
        'all160_unique_offered_rows': [_object(r).get('label') for r in rows] == [s[0] for s in specs],
        'cpu_only_client': type(data.get('client_visible_gpus')) is int and data['client_visible_gpus'] == 0
            and data.get('client_cuda_initialized') is False,
        'no_recorded_failure': not any(data.get(k) for k in ('failure', 'cleanup_errors', 'journal_errors')),
    }
    try:
        native_histories = extract_reference(fixture, source)
        checks['independent_native_source_history'] = len(native_histories['rows']) == 80
    except (ValueError, TypeError, KeyError):
        checks['independent_native_source_history'] = False
    source_gate, book = score_book(fp32_sources, oracle_lineage)
    checks['independent_fp32_sources'] = source_gate['valid']
    indexed = {_object(r).get('label'): _object(r) for r in rows}
    first_ids, numerical, files = {}, [], []
    actual_received = 0
    for label, case_id, visit in specs:
        row, case = indexed.get(label, {}), _object(cases.get(case_id))
        owner = f'r9x-{run_id}-s{case_id[-3:]}'
        prompt, tool = _list(case.get('prompt_ids')), _list(case.get('tool_ids'))
        first = first_ids.get(case_id, [])
        full = prompt + (first + tool if visit else [])
        sent = first[-1:] + tool if visit else prompt
        hints, generation = _object(row.get('hints')), _object(row.get('generation'))
        base = label + '.'
        checks[base + 'identity_and_actual_history'] = (row.get('id') == owner and row.get('case_id') == case_id
            and type(row.get('visit')) is int and row['visit'] == visit and row.get('arm') == 'optin'
            and row.get('kind') == 'long' and row.get('sent_ids') == sent and row.get('full_prompt_ids') == full
            and _tokens(sent) and (not visit or _tokens(first, 2)))
        checks[base + 'requested_contract'] = (hints.get('session_id') == owner and hints.get('execution_phase') == 'llm_prefill'
            and hints.get('use_generate') is True and hints.get('generation_response') is True
            and hints.get('do_sample') is False and hints.get('stop_on_eos') is False
            and type(hints.get('max_new_tokens')) is int and hints['max_new_tokens'] == 2
            and hints.get('generation_projection') == MODE)
        receipts = _list(row.get('decoded_responses'))
        receipt = _object(receipts[0]) if len(receipts) == 1 else {}
        files.append(receipt.get('file'))
        try:
            decoded = prior._safe_load(tensor_loader, receipt.get('file'))
            returned = prior._safe_load(tensor_loader, row.get('returned_tensor'))
            native = prior._safe_load(native_loader, f'{case_id}-v{visit}-cached-logits.pt')
        except (OSError, ValueError, TypeError, RuntimeError, KeyError):
            decoded, returned, native = None, None, None
        decoded_ok = type(decoded) in (tuple, list) and len(decoded) == 4 and type(decoded[1]) is dict
        metrics = decoded[1] if decoded_ok else {}
        checks[base + 'actual_decoded_success'] = (len(receipts) == 1 and receipt.get('label') == label and decoded_ok
            and decoded[2] == receipt.get('status') == 'success' and decoded[3] == receipt.get('message')
            and row.get('response_received') is True and row.get('attempted') is True
            and _ordered(row.get('submitted_at'), row.get('response_at'), row.get('ended_at'))
            and not any(row.get(k) for k in ('error', 'failure', 'evidence_error', 'lifecycle_errors')))
        actual_received += int(row.get('response_received') is True)
        try:
            checks[base + 'original_wire_binding'] = decoded_ok and prior._wire_matches(decoded, receipt)
        except (ValueError, TypeError, RuntimeError, OverflowError):
            checks[base + 'original_wire_binding'] = False
        checks[base + 'no_kv_in_actual_response'] = decoded_ok and not _kv_paths(decoded) and not _kv_paths(row.get('metrics'))
        shape = [1, 1, VOCAB]
        payload_ok = _tensor(returned, shape)
        checks[base + 'complete_finite_returned_payload'] = (payload_ok and decoded_ok and _tensor(decoded[0], shape)
            and torch.equal(returned, decoded[0]) and _shape(row.get('result_shape'), shape)
            and row.get('result_dtype') == 'torch.float32' and row.get('returned_tensor') == label + '-returned.pt')
        ids = generation.get('generated_ids')
        ids_ok = _tokens(ids, 2)
        checks[base + 'actual_generation_boundary'] = (ids_ok and generation.get('contract') == 'generation/1'
            and all(type(generation.get(k)) is int and generation[k] == v for k, v in
                {'generated_token_count': 2, 'requested_new_tokens': 2, 'cached_generated_tokens': 1}.items())
            and generation.get('pending_suffix') == ids[-1:] and generation.get('stop_on_eos') is False
            and generation.get('stop_reason') == 'max_new_tokens' and _plain_equal(generation, metrics.get('generation'))
            and _plain_equal(generation, _object(row.get('metrics')).get('generation')) and row.get('generated_ids') == ids)
        checks[base + 'actual_projection'] = _projection(generation, 'long', True, len(sent))
        expected = _object(references.get((case_id, visit)))
        checks[base + 'native_full_vector_and_ids'] = (ids_ok and ids == expected.get('generated_ids')
            and full == expected.get('prompt_ids') and payload_ok and _tensor(native, [VOCAB])
            and torch.equal(returned.reshape(VOCAB), native) and int(returned[0, 0].argmax()) == ids[-1])
        if not visit:
            first_ids[case_id] = list(ids) if ids_ok else []
        for step in range(2):
            good, item = _score_delivery(book, full + ids[:step], ids[step]) if ids_ok else (False, {})
            checks[base + f'fp32_actual_prefix_{step}'] = good
            numerical.append(dict(label=label, step=step, **item))
    checks['unique_actual_decoded_files'] = len(files) == 160 and all(type(x) is str for x in files) and len(set(files)) == 160
    return _done(checks, offered_responses=160, observed_responses=len(rows), delivered_responses=actual_received,
        numerical=numerical, scored_tokens=sum('chosen' in r for r in numerical), source_gate=source_gate)


def incumbent_facts(fixture, report, score_sources, *, oracle_lineage=None):
    """Actual compiled engine outputs, own trajectories, counters and all320 scores."""
    data = _object(report)
    checks = {'original_fixture': fixture_facts(fixture), 'timed_mode': data.get('mode') == 'timed',
              'no_prefix_reset': data.get('reset_attempts') == []}
    bound, numerical = None, []
    try:
        bound = extract_incumbent(fixture, data)
        checks['actual_engine_history_and_outputs'] = len(bound['rows']) == 80
    except (ValueError, TypeError, KeyError) as exc:
        checks['actual_engine_history_and_outputs'] = False
        checks['history_error:' + str(exc)] = False
    rows = _list(data.get('rows'))
    wanted = [(f'r9r-s{i:03d}', v) for v in (0, 1) for i in range(80)]
    checks['all160_unique_ordered_rows'] = [(_object(r).get('id'), _object(r).get('visit')) for r in rows] == wanted
    checks['no_timed_logprobs'] = all('selected_token_logprobs' not in _object(r) for r in rows)
    info = _object(data.get('server_info'))
    config = _object(info.get('config'))
    checks['capable_engine_config'] = all(type(config.get(k)) is type(v) and config[k] == v
        for k, v in engine_config().items())
    resolved = _object(info.get('resolved'))
    connector = data.get('connector')
    checks['resolved_capable_policy'] = (connector in ('lmcache', 'none') and info.get('dtype') == 'float16'
        and resolved.get('kv_connector') == ('LMCacheMPConnector' if connector == 'lmcache' else None)
        and resolved.get('enforce_eager') is False and resolved.get('kv_cache_dtype') == 'auto'
        and resolved.get('max_num_seqs') == 80 and resolved.get('max_num_batched_tokens') == 8192
        and 'VLLM_COMPILE' in str(resolved.get('compilation_config'))
        and 'FULL_AND_PIECEWISE' in str(resolved.get('compilation_config')))
    source_gate, book = score_book(score_sources, oracle_lineage)
    checks['independent_fp32_sources'] = source_gate['valid']
    if bound is not None:
        for history in prepare_histories(bound):
            for position, (prefix, token) in enumerate(zip(history['prefix_sha256s'], history['target_ids'], strict=True)):
                witnesses = book.get((prefix, token), [])
                regrets = [w['regret_nats'] for w in witnesses]
                good = bool(witnesses) and all(_number(v) and 0 <= v <= .05 for v in regrets)
                checks[f"{history['id']}.fp32_{position}"] = good
                numerical.append(dict(id=history['id'], visit=position // 2, step=position % 2,
                    prefix_sha256=prefix, chosen=token, reused_witness_count=len(witnesses),
                    max_regret_nats=max(regrets) if regrets else None))
    observations, deltas = _object(data.get('phase_observations')), {}
    for phase, visit in [('visit0', 0), ('visit1', 1)]:
        obs = _object(observations.get(phase))
        selected = [_object(r) for r in rows if _object(r).get('visit') == visit]
        checks[phase + '.whole_ready_batch'] = bool(selected) and len({r.get('batch_submitted_at') for r in selected}) == 1 and len({r.get('batch_response_at') for r in selected}) == 1
        checks[phase + '.batch_time_observed'] = bool(selected) and all(_ordered(r.get('batch_submitted_at'), r.get('batch_response_at')) for r in selected)
        try:
            delta = counter_delta(_object(obs.get('before')).get('metrics'), _object(obs.get('after')).get('metrics'))
            checks[phase + '.actual_counter_bracket'] = _plain_equal(delta, obs.get('counter_delta'))
            checks[phase + '.connector_absent_means_no_external_hits'] = connector != 'none' or delta[CACHE_METRICS[3]] == 0
            deltas[phase] = delta
        except (ValueError, TypeError, KeyError):
            checks[phase + '.actual_counter_bracket'] = False
    return _done(checks, complete_sessions=len(bound['rows']) if bound is not None else 0,
        offered_responses=160, observed_responses=len(rows), scored_tokens=len(numerical),
        numerical=numerical, histories=bound, counter_deltas=deltas,
        cache_hits_are_tokens_not_physical_bytes=True, source_gate=source_gate)


def incumbent_resource_facts(report, cleanup, *, complete_receipt, lmcache_log=''):
    """Actual engine/backing observations and known process completion.

    ``complete_receipt`` is the original complete_receipt.json byte string, not
    reserialized producer state. Native LMCache slab occupancy is not promoted
    to whole-process physical pinning; missing physical pinned peaks stay unknown.
    Its declared graceful SIGTERM is not relabelled exit0. Transient compiler
    children remain outer-monitor ownership observations, not invented waitpids.
    """
    data, final = _object(report), _object(cleanup)
    connector = data.get('connector')
    cohort = _object(data.get('complete_cohort'))
    checks = {'selected_connector': connector in ('lmcache', 'none'),
        'original_complete_receipt_hash': type(complete_receipt) is bytes
            and cohort.get('receipt_file') == 'complete_receipt.json'
            and hashlib.sha256(complete_receipt).hexdigest() == cohort.get('receipt_sha256'),
        'observed_complete_cohort_bracket': _ordered(cohort.get('started_monotonic_ns'), cohort.get('ended_monotonic_ns'))
            and _number(cohort.get('duration_s')) and cohort['duration_s'] > 0
            and math.isclose(cohort['duration_s'], (cohort['ended_monotonic_ns'] - cohort['started_monotonic_ns']) / 1e9,
                             rel_tol=0, abs_tol=1e-8)}
    try:
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('duplicate receipt key')
                result[key] = value
            return result
        receipt = json.loads(complete_receipt, object_pairs_hook=unique)
        checks['durable_receipt_matches_original_cohort_fields'] = (type(receipt) is dict
            and {'rows', 'phase_observations', 'fixture_sha256', 'acquisition_valid'} <= set(receipt)
            and all(_plain_equal(value, data.get(key)) for key, value in receipt.items()))
    except (ValueError, TypeError):
        checks['durable_receipt_matches_original_cohort_fields'] = False
    observations, resource_rows = _object(data.get('phase_observations')), []
    worker_pids = set()
    for phase in ('visit0', 'visit1'):
        for side in ('before', 'after'):
            observed = _object(_object(_object(observations.get(phase)).get(side)).get('resource_observation'))
            key = phase + '.' + side
            workers = _list(observed.get('workers'))
            checks[key + '.actual_worker_and_finished_requests'] = (len(workers) == 1
                and _ordered(observed.get('started_monotonic_ns'), observed.get('ended_monotonic_ns'))
                and type(observed.get('unfinished_requests')) is int and observed['unfinished_requests'] == 0
                and _ordered(cohort.get('started_monotonic_ns'), observed.get('started_monotonic_ns'),
                    observed.get('ended_monotonic_ns'), cohort.get('ended_monotonic_ns')))
            for worker in workers:
                row = _object(worker)
                pid = row.get('pid')
                if _int(pid, 1):
                    worker_pids.add(pid)
                fields = ('allocated_bytes', 'reserved_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes')
                good = all(_int(row.get(k)) for k in fields)
                checks[key + '.real_worker_allocator_counters'] = (good and _int(pid, 1)
                    and row.get('cuda_initialized') is True and row.get('cuda_device') == 0
                    and _ordered(observed.get('started_monotonic_ns'), row.get('monotonic_ns'), observed.get('ended_monotonic_ns'))
                    and row['allocated_bytes'] <= row['reserved_bytes']
                    and row['allocated_bytes'] <= row['peak_allocated_bytes']
                    and row['reserved_bytes'] <= row['peak_reserved_bytes'])
            lmc = _object(observed.get('lmcache'))
            checks[key + '.no_invented_physical_pinning'] = observed.get('physical_pinned_bytes', 'missing') is None
            if connector == 'lmcache':
                raw = _object(lmc.get('raw_status'))
                l1 = _object(_object(raw.get('storage_manager')).get('l1_manager'))
                used, total = l1.get('memory_used_bytes'), l1.get('memory_total_bytes')
                checks[key + '.actual_l1_allocator_not_config_substitution'] = (lmc.get('status') == 'observed'
                    and _int(used) and _int(total, 1) and used <= total
                    and lmc.get('physical_pinned_bytes', 'missing') is None)
            else:
                checks[key + '.connector_absent'] = lmc.get('status') == 'not_applicable'
            resource_rows.append(dict(phase=phase, side=side, raw=observed))
    checks['same_actual_gpu_worker_through_cohort'] = len(worker_pids) == 1
    before, after = _list(final.get('engine_pre_shutdown')), _list(final.get('engine_after'))
    checks['held_managed_engine_process_exit_not_disappearance'] = (len(before) == len(after) == 1
        and _int(_object(before[0]).get('pid'), 1) and _object(before[0]).get('pid') == _object(after[0]).get('pid')
        and _object(before[0]).get('alive') is True and _object(before[0]).get('exitcode') is None
        and _object(after[0]).get('alive') is False and type(_object(after[0]).get('exitcode')) is int
        and after[0]['exitcode'] == 0 and _object(before[0]).get('pid') in worker_pids)
    checks['real_ordered_engine_shutdown'] = (type(final.get('unfinished_before_shutdown')) is int
        and final['unfinished_before_shutdown'] == 0 and not final.get('engine_shutdown_error')
        and _ordered(cohort.get('ended_monotonic_ns'), final.get('stop_received_monotonic_ns'),
            final.get('started_monotonic_ns'), final.get('ended_monotonic_ns')))
    if connector == 'lmcache':
        backing = _object(final.get('backing'))
        checks['declared_graceful_backing_exit_not_fake_zero'] = (backing.get('signal') == 15
            and type(backing.get('returncode')) is int and backing['returncode'] in (0, -15)
            and backing.get('escalated') is False
            and _ordered(final.get('started_monotonic_ns'), backing.get('started_monotonic_ns'),
                backing.get('ended_monotonic_ns'), final.get('ended_monotonic_ns'))
            and type(lmcache_log) is str and 'LMCache HTTP server stopped' in lmcache_log
            and 'Application shutdown complete.' in lmcache_log and 'Application shutdown failed' not in lmcache_log)
    return _done(checks, resources=resource_rows,
        physical_pinned_peak_bytes=None, physical_pinned_peak_scope='not established by native L1 heap/PyTorch allocator samples',
        host_cost_scope='L1 native allocator occupancy/reservation plus separately sampled owned-process RSS; no RSS+pinning sum')


def public_shutdown_facts(raw, report):
    """Reuse stage-neutral R9-W quiescence checks, not its 81-call inventory.

    Passing ``stage=fleet`` selects only the already-qualified 80-image allocator
    envelope. Three old owner/copy-inventory checks are explicitly discarded and
    recomputed below from the new 160-transfer contract; the old aggregate PASS
    and all old stage/count output metadata are never used.
    """
    data, public = _object(raw), _object(report)
    inherited = prior.shutdown_facts(data, dict(public, stage='fleet'))
    replaced = {'exact_actual_dma_call_inventory', 'copy_events_bound_to_actual_receipts',
                'simultaneous_real_host_image_ownership'}
    checks = {key: value for key, value in inherited['checks'].items() if key not in replaced}
    run_id = public.get('run_id')
    owners = [f'r9x-{run_id}-s{i:03d}' for i in range(80)]
    expected = [(direction, sid) for direction in ('allocate_and_swap', 'restore_and_copy') for sid in owners]
    copies = _list(data.get('copies'))
    checks['exact160_actual_dma_inventory'] = (len(copies) == 160
        and [(_object(c).get('direction'), _object(c).get('session_id')) for c in copies] == expected
        and [_object(c).get('index') for c in copies] == list(range(160)))
    events = _list(data.get('events'))
    begins = [e for e in events if _object(e).get('event') == 'copy_begin']
    returns = [e for e in events if _object(e).get('event') == 'copy_return']
    checks['all160_copy_events_bound_to_receipts'] = (len(begins) == len(returns) == 160
        and all((_object(e).get('index'), _object(e).get('direction'), _object(e).get('session_id')) == (i, direction, sid)
            for i, ((direction, sid), e) in enumerate(zip(expected, begins))))
    barrier = _object(_object(public.get('observations')).get('barrier_parked'))
    owned = _object(_object(barrier.get('resource_gate')).get('shutdown'))
    tensors = _object(owned.get('host_tensors'))
    all_leaves = [leaf for leaves in tensors.values() for leaf in _list(leaves)]
    checks['actual80_distinct_pinned_host_images'] = (owned.get('host_mappings') == {sid: KV_BYTES for sid in owners}
        and owned.get('host_tensor_inventory_complete') is True and owned.get('host_tensor_inventory_scope') == 'complete_current'
        and set(tensors) == set(owners) and all(prior._host_leaves(leaves, 56) for leaves in tensors.values())
        and prior._host_leaves(all_leaves, 4480))
    return _done(checks, actual_copy_count=len(copies), actual_host_image_count=len(tensors),
        logical_kv_bytes=80 * KV_BYTES, rounded_kv_leaf_reservation_bytes=70 * 2**30,
        observed_barrier_host=inherited['observed_barrier_host'],
        observed_after_drain_host=inherited['observed_after_drain_host'],
        active_bytes_counter_informational_only=inherited['active_bytes_counter_informational_only'],
        actual_drain_duration_s=inherited['actual_drain_duration_s'])


def public_execution_facts(report, receipts, worker_final):
    """One warm G2 call plus 160 cohort calls; two actual forwards per call."""
    data, actual, final = _object(report), _object(receipts), _object(worker_final)
    rows = [_object(data.get('warmup'))] + _list(data.get('rows'))
    executions, forwards = _list(actual.get('executor_calls')), _list(actual.get('forward_calls'))
    checks = {'warm_plus160_calls': len(rows) == 161 and len(executions) == 161 and len(forwards) == 322,
              'no_worker_failure': actual.get('worker_error') is None}
    for index, row in enumerate(rows):
        e = _object(executions[index]) if index < len(executions) else {}
        fs = forwards[2 * index:2 * index + 2]
        checks[f'call{index}.actual_executor_and_two_forwards'] = (e.get('session_id') == row.get('id')
            and e.get('success') is True and e.get('error') is None
            and _ordered(e.get('started_ns'), *[_object(f).get('monotonic_ns') for f in fs], e.get('ended_ns'))
            and len(fs) == 2 and all(_object(f).get('session_id') == row.get('id') and _object(f).get('device') == 'cuda:0' for f in fs)
            and _shape(_object(fs[0]).get('shape'), [1, len(_list(row.get('sent_ids')))])
            and _shape(_object(fs[-1]).get('shape'), [1, 1]))
    observed = _object(final.get('resource_gate'))
    checks['post_loop_receipts_match_worker_final'] = (_plain_equal(actual.get('executor_calls'), observed.get('executor_calls'))
        and _plain_equal(actual.get('forward_calls'), observed.get('forward_calls')))
    return _done(checks, actual_executor_calls=len(executions), actual_model_forwards=len(forwards))


def _cache_state(state, length):
    data = _object(state)
    leaves = _list(data.get('leaves'))
    return (data.get('resident') is True and data.get('swapped') is False
        and data.get('had_authoritative_kv') is True and type(data.get('cache_len')) is int
        and data['cache_len'] == length and data.get('bytes_used') == length * KV_BYTES_PER_TOKEN
        and len(leaves) == 56 and all(_shape(_object(t).get('shape'), [1, 4, length, 128])
            and _object(t).get('device') == 'cuda:0' and _object(t).get('dtype') == 'torch.float16'
            and _object(t).get('logical_bytes') == length * 4 * 128 * 2
            and _int(_object(t).get('storage_cdata'), 1) for t in leaves))


def public_lifecycle_facts(report, worker_final, cohort_worker, execution_receipts, *, terminal_shutdown=None):
    """Real publications/cache lengths and ownership, no per-owner full dumps.

    The manager publishes after executor return but before the wire response.
    Host presence, zero device KV at the common barrier, physical DMA completion
    and terminal weak-storage expiry are separate shutdown-facts obligations.
    A public close releases the authoritative cache before its ACK, then the
    lease-manager callback may enqueue an idempotent empty close. Account for
    every observed invocation; never equate invocation count with owner count.
    """
    data, final, worker = _object(report), _object(worker_final), _object(cohort_worker)
    run_id = data.get('run_id')
    sids = [f'r9x-{run_id}-s{i:03d}' for i in range(80)]
    warm = _object(data.get('warmup'))
    rows = [warm] + _list(data.get('rows'))
    publications = _list(worker.get('cache_publications'))
    closes = _list(worker.get('owner_closes'))
    admissions = _list(worker.get('admission_receipts'))
    executions = _list(_object(execution_receipts).get('executor_calls'))
    checks = {'actual_worker_schema_no_error': worker.get('schema') == 'r9x-public-worker/1'
        and worker.get('worker_error') is None,
        'warmup_then160_publications_and_admissions': len(rows) == len(publications) == len(admissions) == len(executions) == 161}
    expected_closes = [f'r9x-{run_id}-warm'] + sids
    owner_closes = {sid: [] for sid in expected_closes}
    for closed in closes:
        sid = _object(closed).get('session_id')
        if type(sid) is str and sid in owner_closes:
            owner_closes[sid].append(_object(closed))
    quiescence = [_object(e).get('monotonic_ns') for e in
        _list(_object(terminal_shutdown).get('events')) if _object(e).get('event') == 'quiescent']
    quiescent_ns = quiescence[0] if len(quiescence) == 1 else None
    checks['terminal_quiescence_boundary_present'] = _int(quiescent_ns, 1)
    checks['all81_owners_all_raw_close_invocations_accounted'] = (
        type(worker.get('owner_closes')) is list and all(owner_closes.values())
        and sum(len(group) for group in owner_closes.values()) == len(closes)
        and _ordered(*[_object(c).get('started_ns') for c in closes]))
    checks['all_raw_closes_completed_before_quiescence'] = (_int(quiescent_ns, 1)
        and all(_int(_object(c).get('started_ns'), 1) and _int(_object(c).get('ended_ns'), 1)
            and _ordered(c['started_ns'], c['ended_ns'], quiescent_ns) for c in closes))
    close_map, close_calls = _object(data.get('close')), _list(data.get('close_calls'))
    checks['all81_actual_public_close_acks'] = (set(close_map) == set(expected_closes)
        and all(_object(close_map[sid]).get('status') == 'success' and _object(close_map[sid]).get('session_id') == sid for sid in expected_closes))
    checks['all81_close_call_receipts'] = ([_object(c).get('id') for c in close_calls] == expected_closes
        and all(_object(c).get('error') is None and _ordered(_object(c).get('started_at'), _object(c).get('ended_at'))
            and _plain_equal(_object(c).get('reply'), close_map.get(_object(c).get('id'))) for c in close_calls))
    phases = _list(data.get('phases'))
    expected_phases = [(sid, phase) for phase in ('IO_WAIT', 'COMPUTE') for sid in sids]
    checks['all80_parks_and80_restores'] = (len(phases) == 160
        and [(_object(p).get('id'), _object(p).get('phase')) for p in phases] == expected_phases
        and all(_object(p).get('ack') is True and not _object(p).get('error')
            and _ordered(_object(p).get('started_at'), _object(p).get('ended_at')) for p in phases))
    observations = _object(data.get('observations'))
    for tag, observed in [('before_cohort', observations.get('before_cohort')),
                          ('final', observations.get('final')), ('worker_final', final)]:
        checks[tag + '.actual_owners_absent'] = _object(observed).get('sessions') == {} and _object(observed).get('host_mappings') == {}
    barrier = _object(observations.get('barrier_parked'))
    states = _object(barrier.get('sessions'))
    checks['barrier80_actual_parked_no_device_KV'] = (set(states) == set(sids)
        and barrier.get('host_mappings') == {sid: KV_BYTES for sid in sids}
        and all(_object(state).get('kv_resident') is False and _object(state).get('is_swapped') is True
            and type(_object(state).get('device_bytes')) is int and state['device_bytes'] == 0
            and _object(state).get('cache_len') is None for state in states.values()))
    hwm, previous_peak = None, None
    for index, row in enumerate(rows):
        publication = _object(publications[index]) if index < len(publications) else {}
        execution = _object(executions[index]) if index < len(executions) else {}
        admission = _object(admissions[index]) if index < len(admissions) else {}
        length = 33 if index == 0 else 8193 if index <= 80 else 8203
        sid = row.get('id')
        response = row.get('response_at')
        checks[f'call{index}.actual_publication_after_executor_before_response'] = (
            publication.get('session_id') == sid and publication.get('success') is True
            and publication.get('published_in_manager') is True and not publication.get('error')
            and _cache_state(publication.get('state'), length)
            and _number(response) and _ordered(execution.get('ended_ns'), publication.get('started_ns'),
                publication.get('ended_ns'), response * 1e9))
        controller = _object(admission.get('controller_before'))
        sample = _object(controller.get('last_sample'))
        current = _object(controller.get('workspace_highwater_bytes')).get('prefill')
        peak, floor = admission.get('memory_peak_bytes'), admission.get('known_logits_floor_bytes')
        params = _object(admission.get('generation_params'))
        checks[f'call{index}.actual_admission_policy'] = (
            admission.get('session_id') == sid and admission.get('phase') == 'llm_prefill'
            and admission.get('success') is True and not admission.get('error') and not admission.get('observation_error')
            and _ordered(admission.get('started_ns'), admission.get('ended_ns'))
            and _shape(admission.get('input_shape'), [1, 32 if index == 0 else 8192 if index <= 80 else 9])
            and admission.get('cache_supplied') is (index > 80)
            and params.get('generation_projection') == MODE and params.get('max_new_tokens') == 2
            and params.get('stop_on_eos') is False
            and params.get('do_sample') is False and floor == 6 * VOCAB
            and _int(peak) and _int(current) and controller.get('safety_margin_bytes') == int(2.5 * 2**30)
            and controller.get('active') == 1 and controller.get('rejected') == 0
            and controller.get('retry_count') == 0 and controller.get('telemetry_errors') == 0
            and sample.get('phase') == 'llm_prefill' and sample.get('safety_margin_bytes') == int(2.5 * 2**30)
            and _int(sample.get('free_bytes')) and _int(sample.get('required_bytes'))
            and _int(current) and sample['required_bytes'] == max(current, floor or 0)
            and sample['free_bytes'] >= sample['required_bytes'] + sample['safety_margin_bytes'])
        checks[f'call{index}.monotone_measured_highwater_not_fixed_case0'] = (
            _int(current) and (hwm is None or (_int(previous_peak) and current == max(hwm, previous_peak))))
        hwm, previous_peak = current, peak
    authoritative_closes, idempotent_closes = 0, 0
    for index, sid in enumerate(expected_closes):
        history = owner_closes[sid]
        closed = history[0] if history else {}
        length = 33 if index == 0 else 8203
        public_close = _object(close_calls[index]) if index < len(close_calls) else {}
        primary_valid = (closed.get('success') is True and closed.get('error') is None
            and closed.get('session_absent') is True and _int(closed.get('released_bytes'), 1)
            and closed['released_bytes'] == length * KV_BYTES_PER_TOKEN
            and _cache_state(closed.get('before'), length)
            and _number(public_close.get('started_at')) and _number(public_close.get('ended_at'))
            and _ordered(public_close['started_at'] * 1e9, closed.get('started_ns'), closed.get('ended_ns'), public_close['ended_at'] * 1e9))
        checks[f'{sid}.actual_close_and_absence'] = primary_valid
        authoritative_closes += int(primary_valid)
        previous_end = closed.get('ended_ns')
        for repeat_index, repeated in enumerate(history[1:], 1):
            # The cleanup queue is drained independently of the public ACK.
            # Zero or multiple repeats are legal, but none may conceal another
            # cache release, missing before-state, overlap, failure or owner.
            repeat_valid = (primary_valid and 'before' in repeated and repeated['before'] is None
                and repeated.get('success') is True and repeated.get('error') is None
                and repeated.get('session_absent') is True
                and _int(repeated.get('released_bytes')) and repeated['released_bytes'] == 0
                and _ordered(previous_end, repeated.get('started_ns'), repeated.get('ended_ns')))
            checks[f'{sid}.idempotent_cleanup{repeat_index}'] = repeat_valid
            idempotent_closes += int(repeat_valid)
            previous_end = repeated.get('ended_ns')
    indexed = {_object(row).get('label'): _object(row) for row in _list(data.get('rows'))}
    for index, sid in enumerate(sids):
        first, second = indexed.get(f's{index:03d}_v0', {}), indexed.get(f's{index:03d}_v1', {})
        park = _object(phases[index]) if index < len(phases) else {}
        restore = _object(phases[index + 80]) if index + 80 < len(phases) else {}
        checks[f'{sid}.first_then_park_barrier_restore_continue_close'] = _ordered(
            first.get('response_at'), first.get('park_started_at'), park.get('started_at'), park.get('ended_at'),
            first.get('park_ended_at'), barrier.get('t'), second.get('restore_started_at'), restore.get('started_at'),
            restore.get('ended_at'), second.get('restore_ended_at'), second.get('submitted_at'), second.get('response_at'),
            second.get('close_started_at'), second.get('close_ended_at'))
        if index < 79:
            nxt = indexed.get(f's{index + 1:03d}_v1', {})
            checks[f'{sid}.close_before_next_restore'] = _ordered(second.get('close_ended_at'), nxt.get('restore_started_at'))
    final_controller = _object(worker.get('controller_final'))
    final_hwm = _object(final_controller.get('workspace_highwater_bytes')).get('prefill')
    checks['final_controller_no_reservation_or_error'] = (final_controller.get('active') == 0
        and final_controller.get('rejected') == 0 and final_controller.get('retry_count') == 0
        and final_controller.get('telemetry_errors') == 0 and final_controller.get('safety_margin_bytes') == int(2.5 * 2**30)
        and _int(hwm) and _int(previous_peak) and final_hwm == max(hwm, previous_peak))
    return _done(checks, actual_publications=len(publications), actual_owner_closes=len(closes),
        authoritative_owner_closes=authoritative_closes, idempotent_cleanup_closes=idempotent_closes,
        actual_admission_receipts=len(admissions), actual_phase_calls=len(phases),
        final_workspace_highwater_bytes=final_hwm, workspace_is_observed_not_universal_safety=True)


def endpoint_facts(timing):
    """An actual same-host monotonic bracket, not summed unrelated durations.

    Required keys are recorded by the outer launcher/adapter. Raw event binding
    remains caller-owned; this function enforces their mathematical contract.
    No synthetic per-request arrival times are inferred from a baseline batch.
    """
    data = _object(timing)
    names = ('process_started_ns', 'cohort_started_ns', 'round0_started_ns', 'round0_ended_ns',
             'round1_started_ns', 'round1_ended_ns', 'cohort_ended_ns',
             'exit_observed_ns')
    values = [data.get(k) for k in names]
    good = all(_int(v) for v in values) and _ordered(*values)
    checks = {'ordered_monotonic_observations': good,
              'no_imported_timing': data.get('timings_reused_from', 'missing') is None,
              'same_host_clock_identity': type(data.get('clock_host')) is str and bool(data['clock_host'])
                  and type(data.get('clock_boot_id')) is str and bool(data['clock_boot_id'])}
    elapsed = {}
    if good:
        pairs = {'setup_and_pre_cohort_s': ('process_started_ns', 'cohort_started_ns'),
                 'cohort_s': ('cohort_started_ns', 'cohort_ended_ns'),
                 'cleanup_s': ('cohort_ended_ns', 'exit_observed_ns'),
                 'episode_s': ('process_started_ns', 'exit_observed_ns')}
        elapsed = {name: (data[b] - data[a]) / 1e9 for name, (a, b) in pairs.items()}
        checks['nonempty_cohort_and_episode'] = elapsed['cohort_s'] > 0 and elapsed['episode_s'] > 0
        checks['reported_complete_cohort_matches_bracket'] = (_number(data.get('cohort_s'))
            and math.isclose(data['cohort_s'], elapsed['cohort_s'], rel_tol=0, abs_tol=1e-8))
        checks['reported_episode_matches_actual_worker_wait'] = (_number(data.get('episode_s'))
            and math.isclose(data['episode_s'], elapsed['episode_s'], rel_tol=0, abs_tol=1e-8))
        optional = ('ready_ns', 'warmup_started_ns', 'warmup_ended_ns')
        if any(key in data for key in optional):
            ordered = _ordered(data['process_started_ns'], *[data.get(key) for key in optional], data['cohort_started_ns'])
            checks['optional_ready_and_warmup_observed_not_fabricated'] = ordered
            if ordered:
                elapsed.update(setup_s=(data['ready_ns'] - data['process_started_ns']) / 1e9,
                    pre_cohort_s=(data['cohort_started_ns'] - data['ready_ns']) / 1e9,
                    warmup_s=(data['warmup_ended_ns'] - data['warmup_started_ns']) / 1e9)
    return _done(checks, elapsed=elapsed, warmup_is_nested_not_additive=True,
                 episode_ends_at='actual final worker wait; outer monitoring/sealing separately observed')


def complete_block(cells, attempts):
    """Compare only all three independently qualified complete cells.

    Cells are outer-audit products carrying immutable capture/source identities;
    this is the final composition step, not a substitute for their raw audits.
    Every arm must have 80 complete sessions, 160 delivered outputs/320 scores.
    A failed cell or absent qualification produces no partial pairwise ratio.
    """
    rows, offered = _list(cells), _list(attempts)
    checks = {'fixed_three_arm_order': [_object(r).get('arm') for r in rows] == list(ARMS),
              'fixed_three_attempts': [_object(r).get('arm') for r in offered] == list(ARMS)}
    identities, durations, previous_end, common = set(), {}, None, None
    for index, row in enumerate(rows):
        data = _object(row)
        arm = data.get('arm')
        before = _object(offered[index]) if index < len(offered) else {}
        capture = data.get('capture_id')
        valid_id = type(capture) is str and bool(capture) and capture not in identities
        if type(capture) is str:
            identities.add(capture)
        checks[f'{index}.fresh_unique_capture_attempt'] = (valid_id and before.get('capture_id') == capture
            and before.get('run_id') == data.get('run_id') and _int(before.get('started_ns')))
        checks[f'{index}.qualified_full_complete_work'] = (data.get('qualified') is True
            and data.get('source_manifests_verified') is True and type(data.get('complete_sessions')) is int and data['complete_sessions'] == 80
            and type(data.get('delivered_responses')) is int and data['delivered_responses'] == 160
            and type(data.get('scored_tokens')) is int and data['scored_tokens'] == 320
            and data.get('failures') == [])
        checks[f'{index}.sealed_audit_identity'] = all(type(data.get(k)) is str and re.fullmatch('[0-9a-f]{64}', data[k])
            for k in ('capture_manifest_sha256', 'audit_manifest_sha256', 'source_lock_sha256', 'fixture_sha256', 'oracle_lineage_sha256'))
        selected = (data.get('device_identity'), data.get('fixture_sha256'), data.get('oracle_lineage_sha256'),
                    data.get('source_lock_sha256'), data.get('numerical_policy'),
                    _object(data.get('timing')).get('clock_host'), _object(data.get('timing')).get('clock_boot_id'))
        if common is None:
            common = selected
        device = _object(data.get('device_identity'))
        checks[f'{index}.common_physical_device_fixture_and_lineage'] = (_plain_equal(selected, common)
            and device.get('name') == 'NVIDIA A40' and type(device.get('uuid')) is str and bool(device['uuid'])
            and _int(device.get('total_bytes'), 1) and data.get('numerical_policy') == 'r9s-full-projection-fp32-0.05nat')
        timing = _object(data.get('timing'))
        endpoint = endpoint_facts(timing)
        checks[f'{index}.qualified_timing_endpoint'] = endpoint['valid']
        checks[f'{index}.sequential_attempts_no_overlap'] = (_ordered(before.get('started_ns'), timing.get('process_started_ns'))
            and (previous_end is None or _ordered(previous_end, before.get('started_ns'))))
        previous_end = timing.get('exit_observed_ns')
        durations[arm] = endpoint.get('elapsed', {})
    result = _done(checks, schema='r9x-small-comparison/1', scientific_verdict='NARROW',
                   ratios=None, cells=rows, attempts=offered, scope=SCOPE)
    if result['valid']:
        result['ratios'] = {arm: {metric: durations['djinn_park'][metric] / durations[arm][metric]
                                  for metric in ('cohort_s', 'episode_s')}
                            for arm in ARMS[1:]}
    return result
