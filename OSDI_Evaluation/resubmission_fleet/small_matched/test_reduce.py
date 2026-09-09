"""CPU-only adversarial controls; all generated observations are synthetic."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json

import pytest
import torch

from OSDI_Evaluation.resubmission_fleet.small_matched import reduce as audit
from OSDI_Evaluation.resubmission_fleet.public_resource_gate.test_audit import (
    fixture as old_fixture, _receipt, shutdown_fixture, add_staging)
from service_projection.test_reduce_smoke import case as smoke_fixture
from r9s_histories import extract_reference
from r9s_incumbent import engine_config, CACHE_METRICS


@lru_cache(maxsize=1)
def _base():
    prior = old_fixture('fleet')
    native, scores, reference = prior['native'], prior['fp32_scores'], prior['native_reference']
    reference['fixture'].update(model=audit.MODEL, revision=audit.REVISION)
    reference['fixture_sha256'] = audit.identity(reference['fixture'])
    smoke = smoke_fixture()
    report = dict(schema='r9x-public-cohort/1', arm='djinn_park', run_id='012345abcdef',
                  rows=[], client_visible_gpus=0, client_cuda_initialized=False)
    tensors = {}
    for visit in (0, 1):
        for index, case in enumerate(reference['fixture']['rows']):
            label = f's{index:03d}_v{visit}'
            sid = f"r9x-{report['run_id']}-s{index:03d}"
            row = deepcopy(next(r for r in smoke['report']['rows'] if r['label'] == f'optin_v{visit}'))
            ref = next(r for r in reference['rows'] if r['id'] == case['id'] and r['visit'] == visit)
            value = native[f"{case['id']}-v{visit}-cached-logits.pt"].reshape(1, 1, -1)
            row.update(label=label, id=sid, case_id=case['id'], returned_tensor=label + '-returned.pt',
                       full_prompt_ids=ref['prompt_ids'], sent_ids=[7] + case['tool_ids'] if visit else case['prompt_ids'])
            row['hints']['session_id'] = sid
            decoded = (value, row['metrics'], 'success', None)
            row['decoded_responses'] = [_receipt(label, decoded)]
            tensors[row['returned_tensor']] = value
            tensors[row['decoded_responses'][0]['file']] = decoded
            report['rows'].append(row)
    sources = [dict(histories=extract_reference(reference['fixture'], reference), scores=scores,
                    oracle_lineage_sha256='a' * 64)]
    inputs = dict(run_id=report['run_id'], cases=reference['fixture']['rows'],
                  reference_fixture_sha256=audit.identity(reference['fixture']),
                  model=audit.MODEL, revision=audit.REVISION)
    return dict(report=report, tensors=tensors, reference=reference, native=native,
                sources=sources, inputs=inputs)


def fresh():
    """No GPU allocation; immutable reference/vector tensors reused across tests."""
    data = _base()
    return dict(data, report=deepcopy(data['report']), tensors=dict(data['tensors']))


def public(data):
    return audit.public_output_facts(data['report'], data['tensors'].__getitem__, data['reference'],
        data['native'].__getitem__, data['sources'], data['inputs'], oracle_lineage='a' * 64)


def test_complete80_two_visits_is_not_old81_stage():
    result = public(fresh())
    assert result['valid'], result['errors']
    assert result['offered_responses'] == result['delivered_responses'] == 160
    assert result['scored_tokens'] == len(result['numerical']) == 320
    assert result['source_manifests_verified'] is False


@pytest.mark.parametrize('mutation', [
    lambda d: d['report']['rows'].pop(),
    lambda d: d['report']['rows'].pop(158),  # The original near-tie case78 remains mandatory.
    lambda d: d['report']['rows'].__setitem__(2, deepcopy(d['report']['rows'][1])),
    lambda d: d['report']['rows'][80]['sent_ids'].pop(0),
    lambda d: d['report']['rows'][80]['sent_ids'].insert(0, 7),
    lambda d: d['report']['rows'][1]['hints'].pop('generation_projection'),
    lambda d: d['report']['rows'][1]['generation']['projection'].update(projected_positions=8193),
    lambda d: d['report']['rows'][1]['generation'].update(pending_suffix=[]),
    lambda d: d['report']['rows'][1]['decoded_responses'][0].update(wire_sha256='f' * 64),
    lambda d: d['report']['rows'][159].update(response_received=False),
    lambda d: d['report'].update(failure='cleanup failed'),
])
def test_complete_output_mutations_cannot_qualify(mutation):
    data = fresh()
    mutation(data)
    assert not public(data)['valid']


def test_actual_payload_not_abridged_summary_is_checked():
    data = fresh()
    row = data['report']['rows'][159]
    name = row['decoded_responses'][0]['file']
    value, metrics, status, message = data['tensors'][name]
    changed = deepcopy(metrics)
    changed['past_key_values'] = [0.0]
    decoded = (value, changed, status, message)
    data['tensors'][name] = decoded
    row['decoded_responses'] = [_receipt(row['label'], decoded)]
    assert not public(data)['valid']


def test_nonwinning_vocabulary_entry_is_also_compared():
    data = fresh()
    row = data['report']['rows'][159]
    changed = data['tensors'][row['returned_tensor']].clone()
    changed[0, 0, 100] += 0.03125
    data['tensors'][row['returned_tensor']] = changed
    assert not public(data)['valid']


def test_early_failure_does_not_hide_later_delivered_scores():
    data = fresh()
    data['report']['rows'][0]['hints'].pop('generation_projection')
    result = public(data)
    assert not result['valid'] and result['scored_tokens'] == 320
    assert any(r['label'] == 's079_v1' for r in result['numerical'])


def test_source_lineage_and_uncovered_prefix_refuse():
    data = fresh()
    sources = deepcopy(data['sources'])
    sources[0]['oracle_lineage_sha256'] = 'b' * 64
    data['sources'] = sources
    assert not public(data)['valid']
    gate, book = audit.score_book(_base()['sources'], 'a' * 64)
    assert gate['valid']
    assert not audit._score_delivery(book, [12345], 7)[0]


def test_duplicate_score_sources_preserve_all_witnesses():
    sources = _base()['sources'] * 2
    gate, book = audit.score_book(sources, 'a' * 64)
    assert gate['valid']
    assert min(map(len, book.values())) == 2
    first = next(iter(book.values()))
    assert {row['source_index'] for row in first} == {0, 1}


def timing(offset=0):
    values = [1, 2, 3, 4, 5, 6, 10, 11, 19, 20, 22, 23]
    names = ('process_started_ns', 'ready_ns', 'warmup_started_ns', 'warmup_ended_ns',
             'cohort_started_ns', 'round0_started_ns', 'round0_ended_ns',
             'round1_started_ns', 'round1_ended_ns', 'cohort_ended_ns',
             'exit_observed_ns', 'final_observed_ns')
    return dict(zip(names, [offset + n * 10**9 for n in values]),
                cohort_s=15., episode_s=21., timings_reused_from=None, clock_host='synthetic', clock_boot_id='synthetic-boot')


def block():
    cells, attempts = [], []
    for index, arm in enumerate(audit.ARMS):
        offset = index * 30 * 10**9
        row = dict(arm=arm, capture_id=f'cell{index}', run_id='synthetic', qualified=True,
                   source_manifests_verified=True, complete_sessions=80, delivered_responses=160,
                   scored_tokens=320, failures=[], timing=timing(offset),
                   device_identity=dict(name='NVIDIA A40', uuid='synthetic-gpu', total_bytes=44 * 2**30),
                   numerical_policy='r9s-full-projection-fp32-0.05nat')
        for key in ('capture_manifest_sha256', 'audit_manifest_sha256', 'source_lock_sha256', 'fixture_sha256', 'oracle_lineage_sha256'):
            row[key] = 'a' * 64
        cells.append(row)
        attempts.append(dict(arm=arm, capture_id=f'cell{index}', run_id='synthetic', started_ns=offset))
    return cells, attempts


def test_only_complete_three_arm_block_yields_ratios():
    result = audit.complete_block(*block())
    assert result['valid'], result['errors']
    assert result['ratios']['incumbent_lmcache']['cohort_s'] == 1
    assert result['scientific_verdict'] == 'NARROW'
    assert audit.endpoint_facts(timing())['elapsed']['episode_s'] == 21
    assert audit.endpoint_facts(timing())['elapsed']['pre_cohort_s'] == 3
    assert audit.endpoint_facts(timing())['elapsed']['warmup_s'] == 1


def test_distinct_per_arm_run_ids_preserve_each_actual_attempt_binding():
    cells, attempts = block()
    for index, (cell, attempt) in enumerate(zip(cells, attempts)):
        cell['run_id'] = attempt['run_id'] = f'actual-unique-capture-{index}'
    assert audit.complete_block(cells, attempts)['valid']
    attempts[1]['run_id'] = attempts[0]['run_id']
    assert not audit.complete_block(cells, attempts)['valid']


@pytest.mark.parametrize('mutation', [
    lambda c, a: c.pop(),
    lambda c, a: a.pop(),
    lambda c, a: c.reverse(),
    lambda c, a: c[0].update(delivered_responses=81),
    lambda c, a: c[0].update(complete_sessions=79),
    lambda c, a: c[0].update(complete_sessions=80.0),
    lambda c, a: c[1].update(qualified=False),
    lambda c, a: c[1].update(source_manifests_verified=False),
    lambda c, a: c[1].update(fixture_sha256='b' * 64),
    lambda c, a: c[2].update(capture_id='cell0'),
    lambda c, a: c[0]['timing'].update(timings_reused_from='old'),
    lambda c, a: c[0]['timing'].update(cohort_s=1),
    lambda c, a: c[1]['timing'].update(clock_boot_id='another-boot'),
    lambda c, a: a[1].update(started_ns=0),
])
def test_incomplete_or_inconsistent_block_suppresses_all_ratios(mutation):
    cells, attempts = block()
    mutation(cells, attempts)
    result = audit.complete_block(cells, attempts)
    assert not result['valid'] and result['ratios'] is None


def test_cpu_reduction_does_not_initialize_cuda():
    assert not torch.cuda.is_initialized()


def test_episode_does_not_require_unobserved_ready_or_warm_clocks():
    data = timing()
    for key in ('ready_ns', 'warmup_started_ns', 'warmup_ended_ns', 'final_observed_ns'):
        data.pop(key)
    result = audit.endpoint_facts(data)
    assert result['valid'], result['errors']
    assert result['elapsed']['episode_s'] == 21
    assert 'warmup_s' not in result['elapsed']


def shutdown_data():
    raw, report = shutdown_fixture('fleet')
    # Metadata-only replacement of the synthetic owner namespace, not an actual
    # record repair; these generated objects have never been GPU evidence.
    prefix = f"r9w-{report['run_id']}-"
    raw, report = json.loads(json.dumps([raw, report]).replace(prefix, prefix.replace('r9w-', 'r9x-')))
    run = report['run_id']
    raw['copies'] = []
    raw['events'] = [e for e in raw['events'] if e['event'] not in ('copy_begin', 'copy_return')]
    for index, (direction, owner) in enumerate((direction, owner) for direction in
            ('allocate_and_swap', 'restore_and_copy') for owner in range(80)):
        sid = f'r9x-{run}-s{owner:03d}'
        start = 20 + index
        raw['copies'].append(dict(index=index, direction=direction, session_id=sid,
            started_ns=start, returned_ns=start, success=True, logical_bytes=audit.KV_BYTES,
            event_recorded=True, event_ready_after_fence=True))
        raw['events'] += [dict(event='copy_begin', index=index, direction=direction, session_id=sid, monotonic_ns=start),
                          dict(event='copy_return', index=index, monotonic_ns=start)]
    raw['events'].sort(key=lambda e: e['monotonic_ns'])
    return raw, report


def test_160_transfer_shutdown_replaces_not_relabels_old81_inventory():
    raw, report = shutdown_data()
    result = audit.public_shutdown_facts(raw, report)
    assert result['valid'], result['errors']
    assert result['actual_copy_count'] == 160 and result['actual_host_image_count'] == 80
    assert result['rounded_kv_leaf_reservation_bytes'] == 70 * 2**30
    assert result['active_bytes_counter_informational_only'] > 0


@pytest.mark.parametrize('change', ['missing_restore', 'duplicate_owner', 'live_alias', 'fake_drain', 'overlapping_host'])
def test_160_transfer_shutdown_mutations_refuse(change):
    raw, report = shutdown_data()
    if change == 'missing_restore':
        raw['copies'].pop()
    elif change == 'duplicate_owner':
        raw['copies'][-1]['session_id'] = raw['copies'][-2]['session_id']
    elif change == 'live_alias':
        raw['tracked_storages'][0]['storage_expired'] = False
    elif change == 'fake_drain':
        raw['host_snapshots']['after_drain']['host']['reserved_bytes.current'] = 32 * 2**20
    else:
        tensors = report['observations']['barrier_parked']['resource_gate']['shutdown']['host_tensors']
        owners = list(tensors)
        tensors[owners[1]][0] = deepcopy(tensors[owners[0]][0])
    assert not audit.public_shutdown_facts(raw, report)['valid']


def lifecycle_data():
    run = '012345abcdef'
    warm = dict(id=f'r9x-{run}-warm', label='warm', sent_ids=[1] * 32,
                submitted_at=0., response_at=3., ended_at=3.5)
    report = dict(run_id=run, warmup=warm, rows=[], close={}, close_calls=[], phases=[], observations={})
    publications, closes, admissions, executions = [], [], [], []
    hwm = 768 * 2**20

    def state(length, index):
        return dict(resident=True, swapped=False, had_authoritative_kv=True,
            cache_len=length, bytes_used=length * audit.KV_BYTES_PER_TOKEN, leaves=[dict(
                shape=[1, 4, length, 128], device='cuda:0', dtype='torch.float16',
                logical_bytes=length * 4 * 128 * 2, storage_cdata=index * 56 + leaf + 1) for leaf in range(56)])

    def add_call(row, index, length):
        nonlocal hwm
        start = row['submitted_at']
        executions.append(dict(session_id=row['id'], started_ns=int((start + 1) * 1e9),
                               ended_ns=int((start + 2) * 1e9), success=True, error=None))
        publications.append(dict(session_id=row['id'], started_ns=int((start + 2.1) * 1e9),
            ended_ns=int((start + 2.2) * 1e9), success=True, published_in_manager=True, state=state(length, index)))
        # Exactly the inner keys in sealed R9-W: generation_response is consumed
        # by the server and is required on the wire, not at executor entry.
        params = dict(generation_projection=audit.MODE, max_new_tokens=2,
                      stop_on_eos=False, do_sample=False)
        peak = 2 * 2**30 + index * 1024
        controller = dict(workspace_highwater_bytes={'prefill': hwm}, safety_margin_bytes=int(2.5 * 2**30),
            active=1, rejected=0, retry_count=0, telemetry_errors=0, last_sample=dict(phase='llm_prefill',
                required_bytes=hwm, free_bytes=10 * 2**30, safety_margin_bytes=int(2.5 * 2**30)))
        admissions.append(dict(session_id=row['id'], phase='llm_prefill', success=True,
            started_ns=int((start + 1) * 1e9), ended_ns=int((start + 2) * 1e9),
            input_shape=[1, len(row['sent_ids'])], cache_supplied=index > 80,
            generation_params=params, known_logits_floor_bytes=6 * audit.VOCAB,
            controller_before=controller, memory_peak_bytes=peak))
        hwm = max(hwm, peak)

    def close(row, index, length, start):
        reply = dict(status='success', session_id=row['id'])
        report['close'][row['id']] = reply
        report['close_calls'].append(dict(id=row['id'], started_at=start, ended_at=start + 1, reply=reply, error=None))
        closes.append(dict(session_id=row['id'], started_ns=int((start + .1) * 1e9), ended_ns=int((start + .9) * 1e9),
            success=True, released_bytes=length * audit.KV_BYTES_PER_TOKEN, session_absent=True, before=state(length, index)))
    add_call(warm, 0, 33)
    close(warm, 0, 33, 4.)
    for visit in (0, 1):
        for index in range(80):
            start = float(20 + index * 10 if visit == 0 else 2000 + index * 10)
            sid = f'r9x-{run}-s{index:03d}'
            row = dict(id=sid, label=f's{index:03d}_v{visit}', visit=visit,
                submitted_at=start + (2 if visit else 0), response_at=start + (5 if visit else 3),
                sent_ids=[1] * (9 if visit else 8192))
            if visit:
                row.update(restore_started_at=start, restore_ended_at=start + 1,
                           close_started_at=start + 6, close_ended_at=start + 7)
                phase = dict(id=sid, phase='COMPUTE', ack=True, started_at=start + .1, ended_at=start + .9)
            else:
                row.update(park_started_at=start + 4, park_ended_at=start + 5)
                phase = dict(id=sid, phase='IO_WAIT', ack=True, started_at=start + 4.1, ended_at=start + 4.9)
            report['rows'].append(row)
            report['phases'].append(phase)
            call_index = 1 + visit * 80 + index
            add_call(row, call_index, 8203 if visit else 8193)
            if visit:
                close(row, call_index, 8203, start + 6)
    sids = [f'r9x-{run}-s{i:03d}' for i in range(80)]
    empty = dict(sessions={}, host_mappings={})
    report['observations'] = dict(before_cohort=deepcopy(empty), final=deepcopy(empty),
        barrier_parked=dict(t=1000., sessions={sid: dict(kv_resident=False, is_swapped=True,
            device_bytes=0, cache_len=None) for sid in sids}, host_mappings={sid: audit.KV_BYTES for sid in sids}))
    worker = dict(schema='r9x-public-worker/1', worker_error=None, cache_publications=publications,
        owner_closes=closes, admission_receipts=admissions, controller_final=dict(active=0, rejected=0,
            retry_count=0, telemetry_errors=0, safety_margin_bytes=int(2.5 * 2**30), workspace_highwater_bytes={'prefill': hwm}))
    return report, empty, worker, dict(executor_calls=executions)


def test_actual_all80_lifetimes_and_growing_highwater_positive():
    result = lifecycle(*lifecycle_data())
    assert result['valid'], result['errors']
    assert result['actual_publications'] == result['actual_admission_receipts'] == 161
    assert result['actual_owner_closes'] == 81 and result['actual_phase_calls'] == 160
    assert result['authoritative_owner_closes'] == 81 and result['idempotent_cleanup_closes'] == 0
    assert result['final_workspace_highwater_bytes'] > 2 * 2**30


def lifecycle(*data):
    return audit.public_lifecycle_facts(*data,
        terminal_shutdown={'events': [{'event': 'quiescent', 'monotonic_ns': 10**14}]})


def repeated_cleanup_data(repeats=1):
    """Queue callbacks run after the public ACK; their count is not an API promise."""
    data = lifecycle_data()
    raw = data[2]['owner_closes']
    with_repeats = []
    for original in raw:
        with_repeats.append(original)
        for index in range(repeats):
            start = original['ended_ns'] + (index + 1) * 300_000_000
            with_repeats.append(dict(session_id=original['session_id'], started_ns=start,
                ended_ns=start + 100_000_000, before=None, success=True,
                released_bytes=0, session_absent=True))
    raw[:] = with_repeats
    return data


@pytest.mark.parametrize('repeats', [1, 2])
def test_all_idempotent_queue_closes_accounted_after_ack_not_owner_count(repeats):
    data = repeated_cleanup_data(repeats)
    result = lifecycle(*data)
    assert result['valid'], result['errors']
    assert result['actual_owner_closes'] == 81 * (1 + repeats)
    assert result['authoritative_owner_closes'] == 81
    assert result['idempotent_cleanup_closes'] == 81 * repeats
    assert data[2]['owner_closes'][1]['started_ns'] > data[0]['close_calls'][0]['ended_at'] * 1e9


@pytest.mark.parametrize('change', ['unknown_owner', 'unhashable_owner', 'double_release',
    'repeat_before_primary', 'earlier_empty_before_primary', 'overlap', 'failed', 'error',
    'present_before', 'missing_before', 'bool_zero', 'float_zero', 'not_absent',
    'after_quiescence', 'drop_owner', 'malformed_record', 'reverse_raw'])
def test_no_duplicate_or_zero_row_can_hide_invalid_cleanup(change):
    data = repeated_cleanup_data()
    raw = data[2]['owner_closes']
    primary, repeat = raw[:2]
    if change == 'unknown_owner':
        repeat['session_id'] = 'unoffered-owner'
    elif change == 'unhashable_owner':
        repeat['session_id'] = []
    elif change == 'double_release':
        repeat.update(before=deepcopy(primary['before']), released_bytes=primary['released_bytes'])
    elif change == 'repeat_before_primary':
        raw[0], raw[1] = raw[1], raw[0]
    elif change == 'earlier_empty_before_primary':
        repeat.update(started_ns=primary['started_ns'] - 2, ended_ns=primary['started_ns'] - 1)
        raw[0], raw[1] = raw[1], raw[0]
    elif change == 'overlap':
        repeat['started_ns'] = primary['ended_ns'] - 1
    elif change == 'failed':
        repeat['success'] = False
    elif change == 'error':
        repeat['error'] = 'observed cleanup failure'
    elif change == 'present_before':
        repeat['before'] = deepcopy(primary['before'])
    elif change == 'missing_before':
        repeat.pop('before')
    elif change == 'bool_zero':
        repeat['released_bytes'] = False
    elif change == 'float_zero':
        repeat['released_bytes'] = 0.0
    elif change == 'not_absent':
        repeat['session_absent'] = False
    elif change == 'after_quiescence':
        raw[-1].update(started_ns=10**14 + 1, ended_ns=10**14 + 2)
    elif change == 'drop_owner':
        del raw[-2:]
    elif change == 'malformed_record':
        raw.append(None)
    else:
        raw[1], raw[3] = raw[3], raw[1]
    result = lifecycle(*data)
    assert not result['valid'], change


@pytest.mark.parametrize('events', [None, [], [{'event': 'quiescent', 'monotonic_ns': False}],
    [{'event': 'quiescent', 'monotonic_ns': 10**14}] * 2])
def test_terminal_quiescence_must_be_unique_actual_integer_receipt(events):
    result = audit.public_lifecycle_facts(*repeated_cleanup_data(), terminal_shutdown={'events': events})
    assert not result['valid'] and not result['checks']['terminal_quiescence_boundary_present']


def test_real_server_close_enqueues_idempotent_kv_cleanup_on_cpu(tmp_path, monkeypatch):
    """Exercise the real close/kill/queue/KV-close seam, not a copied close loop.

    Only unrelated stores, the parent observation setup and periodic orphan
    reconciliation are stubbed. Actual CPU cache contents pass through the
    shipped CohortExtension observer and the production KV/session managers.
    This is a control-flow test, not a claim of GPU reclamation.
    """
    import asyncio
    import importlib
    import queue
    import time
    from types import SimpleNamespace
    from OSDI_Evaluation.resubmission_fleet.small_matched import public_arm as arm
    from shutdown import ShutdownGate
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, KVSession
    from djinn.server.session_manager import SessionManager, SessionState

    assert not torch.cuda.is_initialized()
    server_module = importlib.import_module('djinn.server.server')
    kv_module = importlib.import_module('djinn.server.multi_tenant.kv_session_manager')
    pool_module = importlib.import_module('djinn.server.host_swap_pool_v2')
    store_module = importlib.import_module('djinn.server.persistent_state_store')
    tracker_module = importlib.import_module('djinn.server.semantic_idle_detector')
    manager = KVSessionManager()
    leases = SessionManager(vmu=None, heartbeat_timeout_secs=3600, monitor_interval_secs=3600)
    server = object.__new__(server_module.DjinnServer)
    server._task_lock, server._pending_tasks = asyncio.Lock(), {}
    server._lease_cleanup_queue = queue.SimpleQueue()
    leases.register_cleanup_callback(server._lease_cleanup_queue.put)
    monkeypatch.setattr(server_module, 'get_session_manager', lambda: leases)
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda: manager)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: manager)
    monkeypatch.setattr(pool_module, 'get_swap_pool', lambda: SimpleNamespace(release_session=lambda sid: 0))
    monkeypatch.setattr(store_module, 'get_persistent_state_store',
        lambda: SimpleNamespace(release_session=lambda sid: 0))
    monkeypatch.setattr(tracker_module, 'get_activity_tracker', lambda: None)
    observer = object.__new__(arm.CohortExtension)
    observer.shutdown = ShutdownGate(tmp_path / 'shutdown', enabled=True, torch_module=torch)
    observer.cache_publications, observer.owner_closes = [], []
    monkeypatch.setattr(arm.GateExtension, 'bind', lambda *args: None)
    observer.bind(server, manager, {}, None)
    sid = leases.create_session(session_id='cpu-close-seam')
    cache = ((torch.ones(1, 4, 33, 128, dtype=torch.float16),
              torch.zeros(1, 4, 33, 128, dtype=torch.float16)),)
    logical_bytes = sum(t.numel() * t.element_size() for pair in cache for t in pair)
    manager._sessions[sid] = KVSession(sid, gpu_id=0, kv_cache=cache, bytes_used=logical_bytes)
    manager.stats['kv_bytes_pinned'] = logical_bytes

    async def run():
        finished_queue = asyncio.Event()
        async def reconcile_only_after_queue_drained():
            assert server._lease_cleanup_queue.empty()
            finished_queue.set()
            return 0
        monkeypatch.setattr(manager, 'cleanup_orphaned_resources', reconcile_only_after_queue_drained)
        primary_reply = await server._close_session_resources(sid)
        ack_ns = time.monotonic_ns()
        assert primary_reply['kv_bytes'] == logical_bytes
        assert len(observer.owner_closes) == 1 and not server._lease_cleanup_queue.empty()
        consumer = asyncio.create_task(server._lease_cleanup_loop())
        try:
            await asyncio.wait_for(finished_queue.wait(), timeout=2)
        finally:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        primary, repeated = observer.owner_closes
        assert primary['success'] and primary['released_bytes'] == logical_bytes
        assert primary['before']['cache_len'] == 33 and primary['session_absent']
        assert primary['ended_ns'] <= ack_ns <= repeated['started_ns']
        assert repeated['session_id'] == sid and repeated['before'] is None
        assert repeated['released_bytes'] == 0 and repeated['success'] and repeated['session_absent']
        assert manager._sessions == {}
        # The lease manager intentionally keeps a CLEANED tombstone; that is
        # not an authoritative KV entry or another live ownership claim.
        assert leases.sessions[sid].state is SessionState.CLEANED
        assert not leases.sessions[sid].cleanup_in_progress and not leases.sessions[sid].refs
        assert manager.stats['sessions_closed'] == leases.stats['sessions_killed'] == 1

    try:
        asyncio.run(run())
    finally:
        assert leases.close(timeout=2)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change', ['missing_publication', 'wrong_cache', 'alias_close', 'no_restore',
                                  'resident_barrier', 'decrease_hwm', 'wrong_floor', 'wrong_margin', 'wrong_sample'])
def test_raw_lifetime_or_admission_failure_cannot_be_ack_laundered(change):
    report, final, worker, execution = lifecycle_data()
    if change == 'missing_publication':
        worker['cache_publications'].pop()
    elif change == 'wrong_cache':
        worker['cache_publications'][-1]['state']['cache_len'] = 8202
    elif change == 'alias_close':
        worker['owner_closes'][-1]['session_absent'] = False
    elif change == 'no_restore':
        report['phases'].pop()
    elif change == 'resident_barrier':
        next(iter(report['observations']['barrier_parked']['sessions'].values()))['device_bytes'] = audit.KV_BYTES
    elif change == 'decrease_hwm':
        worker['admission_receipts'][10]['controller_before']['workspace_highwater_bytes']['prefill'] = 123
    elif change == 'wrong_floor':
        worker['admission_receipts'][10]['known_logits_floor_bytes'] = 0
    elif change == 'wrong_margin':
        worker['admission_receipts'][10]['controller_before']['safety_margin_bytes'] = 0
    else:
        worker['admission_receipts'][10]['controller_before']['last_sample']['required_bytes'] = 0
    assert not lifecycle(report, final, worker, execution)['valid']


def baseline_data(connector='none'):
    base = _base()
    reference = base['reference']
    fixture = reference['fixture']
    rows = []
    for visit in (0, 1):
        for index in range(80):
            ref = next(r for r in reference['rows'] if r['id'] == f'r9r-s{index:03d}' and r['visit'] == visit)
            rows.append(dict(id=ref['id'], visit=visit, phase=f'visit{visit}', submitted=True,
                engine_request_id=f'{visit}-{index}', submitted_prompt_ids=ref['prompt_ids'],
                prompt_ids=ref['prompt_ids'], full_prompt_ids=ref['prompt_ids'], generated_ids=ref['generated_ids'],
                finished=True, completion_index=0, finish_reason='length', num_cached_tokens=0,
                batch_submitted_at=10 + 20 * visit, batch_response_at=20 + 20 * visit))
    config = engine_config()
    report = dict(schema='r9s-incumbent/1', fixture=fixture, fixture_sha256=audit.identity(fixture),
        connector=connector, mode='timed', acquisition_valid=True, shutdown_ack=True,
        client_visible_gpus=0, client_cuda_initialized=False, rows=rows, reset_attempts=[],
        server_info=dict(fixture_sha256=audit.identity(fixture), connector=connector, mode='timed', config=config,
            dtype='float16', resolved=dict(kv_connector='LMCacheMPConnector' if connector == 'lmcache' else None,
                enforce_eager=False, kv_cache_dtype='auto', max_num_seqs=80, max_num_batched_tokens=8192,
                compilation_config='CompilationConfig(mode=VLLM_COMPILE, backend=inductor, cudagraph_mode=FULL_AND_PIECEWISE)')),
        phase_observations={})
    for visit in (0, 1):
        before = [dict(name=name, value=0) for name in CACHE_METRICS]
        after = [dict(name=name, value=80 if 'queries' in name else 0) for name in CACHE_METRICS]
        report['phase_observations'][f'visit{visit}'] = dict(before={'metrics': before}, after={'metrics': after},
            counter_delta={r['name']: r['value'] for r in after})
    return fixture, report, base['sources']


@pytest.mark.parametrize('connector', ['lmcache', 'none'])
def test_batched_baseline_all80_actual_histories_and_zero_reuse_legal(connector):
    result = audit.incumbent_facts(*baseline_data(connector), oracle_lineage='a' * 64)
    assert result['valid'], result['errors']
    assert result['complete_sessions'] == 80 and result['scored_tokens'] == 320


@pytest.mark.parametrize('change', ['missing', 'wrong_history', 'wrong_ids', 'reset', 'eager', 'logprobs', 'counter'])
def test_baseline_cannot_win_via_missing_or_changed_work(change):
    fixture, report, sources = baseline_data()
    if change == 'missing':
        report['rows'].pop()
    elif change == 'wrong_history':
        report['rows'][80]['submitted_prompt_ids'] = [1]
    elif change == 'wrong_ids':
        report['rows'][-1]['generated_ids'] = [12345, 12345]
    elif change == 'reset':
        report['reset_attempts'] = [dict(success=True)]
    elif change == 'eager':
        report['server_info']['resolved']['enforce_eager'] = True
    elif change == 'logprobs':
        report['rows'][1]['selected_token_logprobs'] = []
    else:
        report['phase_observations']['visit1']['counter_delta'][CACHE_METRICS[0]] = 12345
    assert not audit.incumbent_facts(fixture, report, sources, oracle_lineage='a' * 64)['valid']


def resource_data(connector='lmcache'):
    report = dict(connector=connector, rows=[], fixture_sha256='a' * 64,
                  phase_observations={}, acquisition_valid=True)
    for visit in (0, 1):
        phase = report['phase_observations'][f'visit{visit}'] = {}
        for side_index, side in enumerate(('before', 'after')):
            stamp = (10 + visit * 20 + side_index * 10) * 10**9
            observed = dict(started_monotonic_ns=stamp, ended_monotonic_ns=stamp + 100,
                unfinished_requests=0, physical_pinned_bytes=None, workers=[dict(pid=42,
                    cuda_initialized=True, cuda_device=0, monotonic_ns=stamp + 1,
                    allocated_bytes=100, reserved_bytes=200, peak_allocated_bytes=150, peak_reserved_bytes=250,
                    host_allocator={'status': 'unavailable', 'reason': 'synthetic unsupported API'})])
            if connector == 'lmcache':
                observed['lmcache'] = dict(status='observed', physical_pinned_bytes=None,
                    raw_status={'storage_manager': {'l1_manager': {'memory_used_bytes': 100,
                        'memory_total_bytes': 48 * 2**30}}})
            else:
                observed['lmcache'] = dict(status='not_applicable', physical_pinned_bytes=None)
            phase[side] = dict(resource_observation=observed)
    raw = json.dumps(report).encode()
    report['complete_cohort'] = dict(started_monotonic_ns=0, ended_monotonic_ns=50 * 10**9,
        duration_s=50., receipt_file='complete_receipt.json', receipt_sha256=hashlib.sha256(raw).hexdigest())
    cleanup = dict(unfinished_before_shutdown=0, stop_received_monotonic_ns=51 * 10**9,
        started_monotonic_ns=52 * 10**9, ended_monotonic_ns=56 * 10**9,
        engine_pre_shutdown=[dict(pid=42, alive=True, exitcode=None)],
        engine_after=[dict(pid=42, alive=False, exitcode=0)],
        backing=dict(signal=15, returncode=-15, escalated=False,
            started_monotonic_ns=53 * 10**9, ended_monotonic_ns=55 * 10**9))
    return report, cleanup, raw, 'LMCache HTTP server stopped\nApplication shutdown complete.\n'


def test_real_known_process_roles_not_all_transient_pids_need_exit_zero():
    report, cleanup, raw, log = resource_data()
    result = audit.incumbent_resource_facts(report, cleanup, complete_receipt=raw, lmcache_log=log)
    assert result['valid'], result['errors']
    assert result['physical_pinned_peak_bytes'] is None


@pytest.mark.parametrize('change', ['pending', 'not_held_engine_exit', 'fake_pinning', 'config_substitution',
                                  'bad_receipt', 'kill', 'missing_lifespan'])
def test_actual_resource_receipts_not_producer_completion_flags(change):
    report, cleanup, raw, log = resource_data()
    if change in ('pending', 'fake_pinning', 'config_substitution'):
        observed = report['phase_observations']['visit1']['after']['resource_observation']
        if change == 'pending':
            observed['unfinished_requests'] = 1
        elif change == 'fake_pinning':
            observed['physical_pinned_bytes'] = 0
        else:
            observed['lmcache']['raw_status'] = {'configured_l1_size_gb': 48}
        # Bind the changed real-observation analogue consistently; independent
        # semantic checks must fail even when the receipt hash also matches.
        raw = json.dumps({k: v for k, v in report.items() if k != 'complete_cohort'}).encode()
        report['complete_cohort']['receipt_sha256'] = hashlib.sha256(raw).hexdigest()
    elif change == 'not_held_engine_exit':
        cleanup['engine_after'][0]['exitcode'] = None
    elif change == 'bad_receipt':
        raw += b' '
    elif change == 'kill':
        cleanup['backing']['escalated'] = True
    else:
        log = 'worker gone, no actual normal lifespan receipt'
    assert not audit.incumbent_resource_facts(report, cleanup, complete_receipt=raw, lmcache_log=log)['valid']
