"""CPU-only adversarial gates; no torch import or CUDA initialization."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit


def monitor_fixture():
    status = {'schema': 'r9t-bounded-monitor/1', 'valid_capture': True, 'failure': None,
              'failures': [], 'returncode': 0, 'final_gpu_census': [],
              'owned_process_cleanup': {'before': [], 'after': []}, 'census_processes_remaining': [],
              'bounds': {'query_timeout': 5, 'host_rss_gib': 96, 'min_available_gib': 8},
              'queries': [{'query': index, 'phase': phase, 'status': 'ok', 'error': None,
                          'processes': [], 'started_monotonic_ns': index * 1_000_000_000,
                          'ended_monotonic_ns': index * 1_000_000_000 + 100_000_000, 'duration_s': .1}
                         for index, phase in enumerate(('preflight', 'during', 'final'), 1)]}
    events = [{'event': 'host_sample', 'rss_sum_bytes': 0, 'host_mem_available_bytes': 100 * audit.GIB,
               'processes': []}, {'event': 'census_ownership', 'foreign': [], 'unresolved': []},
              {'event': 'driver_exit', 'returncode': 0},
              {'event': 'host_sample', 'rss_sum_bytes': 0, 'host_mem_available_bytes': 100 * audit.GIB,
               'processes': []}]
    for index, event in enumerate(events):
        event['monotonic_ns'] = index * 1_000_000_000
    return status, events


def host_fixture(geometry='flat80', mode='explicit_cache_release'):
    shape = audit.host_geometry(geometry)
    count, total = shape['allocation_count'], shape['expected_reserved_bytes']
    raw = {'schema': 'r9v-host-release/1', 'mode': mode, 'geometry': shape,
           'allocations': [], 'snapshots': {}, 'events': [], 'body_complete': True,
           'interpreter_exit_observed_here': False, 'body_checks_passed': True,
           'environment': {'torch': '2.8.0+cu128', 'torch_git': 'a1cb3cc05d46d198467bebbb6e8fba50a325d4e7',
                           'cuda_build': '12.8', 'cuda_initialized_before': False,
                           'private_release_api': 'torch._C._host_emptyCache', 'private_release_callable': True,
                           'allocator_environment': {}},
           'device_allocation': {'numel': 1024 ** 2, 'nbytes': 1024 ** 2, 'dtype': 'torch.uint8',
                                 'device': 'cuda:0', 'data_ptr': 2 ** 39}}
    for index in range(count):
        elements = shape['elements_per_allocation']
        pointer = 2 ** 40 + index * shape['rounded_bytes_per_allocation']
        raw['allocations'].append({'index': index, 'session': index // shape['allocations_per_session'],
            'leaf': index % shape['allocations_per_session'], 'shape': list(shape['shape']),
            'dtype': shape['dtype'], 'device': 'cpu', 'numel': elements, 'element_size': shape['element_size'],
            'nbytes': shape['payload_bytes_per_allocation'], 'data_ptr': pointer, 'storage_data_ptr': pointer,
            'storage_nbytes': shape['payload_bytes_per_allocation'], 'is_pinned': True, 'fill_value': index % 127,
            'sample_offsets': [0, elements // 2, elements - 1], 'samples': [index % 127] * 3})
    explicit = mode == 'explicit_cache_release'
    for index, stage in enumerate(('baseline', 'allocated', 'after_del', 'after_release')):
        active = stage == 'allocated'
        cached = stage in ('allocated', 'after_del') or (stage == 'after_release' and not explicit)
        raw['snapshots'][stage] = {'monotonic_ns': (1_200_000_000, 3_200_000_000, 4_200_000_000, 6_200_000_000)[index],
            'host': {'allocation.current': count if active else 0, 'allocated_bytes.current': total if active else 0,
                     'segment.current': count if cached else 0, 'reserved_bytes.current': total if cached else 0,
                     'num_host_alloc': count if index else 0, 'num_host_free': count if index == 3 and explicit else 0},
            'device': {'allocated': 1024 ** 2 if index < 2 else 0, 'reserved': 2 * 1024 ** 2,
                       'peak_allocated': 1024 ** 2, 'peak_reserved': 2 * 1024 ** 2,
                       'free': 44 * audit.GIB, 'total': 45 * audit.GIB}}
    raw['flush'] = {'requested': explicit, 'called': explicit, 'returned': explicit,
                    'api': 'torch._C._host_emptyCache', 'start_ns': 5_000_000_000 if explicit else None,
                    'end_ns': 6_000_000_000 if explicit else None}
    names = ['cuda_context_begin', 'allocation_begin', 'allocation_complete',
             'references_release_begin', 'references_release_complete']
    names += ['host_cache_release_begin', 'host_cache_release_end'] if explicit else ['host_cache_release_skipped']
    names += ['worker_body_complete']
    stamps = [0, 2_000_000_000, 3_000_000_000, 4_000_000_000, 4_400_000_000, 5_000_000_000]
    stamps += [6_000_000_000] if explicit else []
    stamps += [7_000_000_000]
    raw['events'] = [{'event': name, 'monotonic_ns': stamp} for name, stamp in zip(names, stamps, strict=True)]
    status, events = monitor_fixture()
    return raw, status, events


def reduce_host(raw, status, events, *, mode=None, geometry=None):
    return audit.reduce_host(raw, status, mode or raw['mode'], geometry or raw['geometry']['name'], monitor_events=events)


@pytest.mark.parametrize('geometry', ['flat80', 'kv80_leaves'])
@pytest.mark.parametrize('mode', ['baseline_cached_exit', 'explicit_cache_release'])
def test_full_raw_host_fixture_qualifies_only_its_selected_component(geometry, mode):
    raw, status, events = host_fixture(geometry, mode)
    before = deepcopy(raw)
    result = reduce_host(raw, status, events)
    assert result['qualified'], result['failed_checks']
    assert result['body_valid'] and result['monitor_valid']
    assert result['explicit_host_drain_valid'] is (mode == 'explicit_cache_release')
    assert result['selected_next_stage_flags']['allow_flat_explicit_release'] is (geometry == 'flat80' and mode == 'baseline_cached_exit')
    assert result['selected_next_stage_flags']['allow_leaf_explicit_release'] is (geometry == 'flat80' and mode == 'explicit_cache_release')
    assert result['source_manifests_verified'] is False
    assert raw == before


@pytest.mark.parametrize('mutate', [
    lambda r: r['allocations'].pop(),
    lambda r: r['allocations'].__setitem__(1, deepcopy(r['allocations'][0])),
    lambda r: r['geometry'].update(expected_reserved_bytes=35 * audit.GIB),
    lambda r: r['allocations'][0].update(is_pinned=False),
    lambda r: r['allocations'][0].update(samples=[1, 0, 0]),
    lambda r: r['allocations'][0].update(fill_value=12, samples=[12] * 3),
    lambda r: r['allocations'][0].update(samples=[0, float('nan'), 0]),
    lambda r: r['allocations'][0].update(shape=[audit.KV_BYTES - 1]),
    lambda r: r['allocations'][0].update(storage_nbytes=1),
    lambda r: r['allocations'][1].update(data_ptr=r['allocations'][0]['data_ptr'], storage_data_ptr=r['allocations'][0]['data_ptr']),
    lambda r: r['snapshots']['after_del']['host'].update({'allocation.current': 1}),
    lambda r: r['snapshots']['after_del']['host'].update({'allocated_bytes.current': 1}),
    lambda r: r['snapshots']['allocated']['host'].update({'allocated_bytes.current': 80 * audit.KV_BYTES}),
    lambda r: r['snapshots']['after_release']['host'].update({'reserved_bytes.current': 40 * audit.GIB}),
    lambda r: r['snapshots']['after_release']['host'].update({'num_host_free': 0}),
    lambda r: r['snapshots']['after_release']['host'].pop('reserved_bytes.current'),
    lambda r: r['snapshots']['after_release']['host'].update({'reserved_bytes.current': False}),
    lambda r: r['snapshots']['after_release']['device'].update(allocated=1024 ** 2),
    lambda r: r['snapshots']['after_del'].update(monotonic_ns=9_000_000_000),
    lambda r: r['flush'].update(api='torch.cuda.empty_cache'),
    lambda r: r['flush'].update(called=False),
    lambda r: r['flush'].update(returned=False),
    lambda r: r['events'].pop(),
    lambda r: r.update(body_complete=False),
    lambda r: r.update(failure='failure after body'),
], ids=['missing-allocation', 'duplicate-allocation', 'logical-not-reserved-geometry', 'unpinned',
        'wrong-actual-sample', 'wrong-self-consistent-fill', 'nonfinite-sample', 'wrong-shape', 'wrong-storage',
        'alias-inventory', 'still-active-count', 'still-active-bytes', 'active-logical-not-rounded',
        'no-op-host-drain', 'no-driver-host-free', 'missing-host-stat', 'boolean-host-stat', 'device-not-released',
        'reordered-release', 'device-cache-is-not-host-cache', 'flush-not-called', 'flush-did-not-return',
        'missing-body-phase', 'incomplete-body', 'post-body-failure'])
def test_host_observation_mutations_fail_even_when_producer_checks_pass(mutate):
    raw, status, events = host_fixture()
    mutate(raw)
    result = reduce_host(raw, status, events)
    assert not result['qualified'] and not result['body_valid']
    assert not any(result['selected_next_stage_flags'].values())


def timeout_fixture(status, events):
    reason = 'during census unknown: declared census query timeout'
    status.update(valid_capture=False, failure=reason, failures=[reason])
    status['queries'][1].update(status='unknown', processes=None, error='declared census query timeout',
                                duration_s=5.1, ended_monotonic_ns=7_100_000_000)
    events.insert(-1, {'event': 'safety_failure', 'reason': reason, 'monotonic_ns': 2_500_000_000})


def test_baseline_timeout_exception_is_not_a_monitor_pass_or_unrestricted_retry():
    raw, status, events = host_fixture(mode='baseline_cached_exit')
    timeout_fixture(status, events)
    result = reduce_host(raw, status, events)
    assert result['body_valid'] and not result['monitor_valid'] and not result['qualified']
    assert result['selected_next_stage_flags'] == {'allow_flat_explicit_release': True, 'allow_leaf_explicit_release': False}
    raw['mode'] = 'explicit_cache_release'
    assert not any(reduce_host(raw, status, events)['selected_next_stage_flags'].values())


@pytest.mark.parametrize('mutation', ['host-floor', 'rss-ceiling', 'unknown-exit', 'live-final', 'foreign',
                                     'missing-events', 'extra-failure', 'relaxed-deadline'])
def test_no_baseline_exception_for_other_safety_or_cleanup_failures(mutation):
    raw, status, events = host_fixture(mode='baseline_cached_exit')
    timeout_fixture(status, events)
    if mutation == 'host-floor':
        events[0]['host_mem_available_bytes'] = 8 * audit.GIB - 1
    elif mutation == 'rss-ceiling':
        events[0]['rss_sum_bytes'] = 96 * audit.GIB + 1
    elif mutation == 'unknown-exit':
        status['returncode'] = None
    elif mutation == 'live-final':
        status['final_gpu_census'] = [{'pid': 99}]
    elif mutation == 'foreign':
        events[1]['foreign'] = [{'pid': 99}]
    elif mutation == 'missing-events':
        events.clear()
    elif mutation == 'relaxed-deadline':
        status['bounds']['query_timeout'] = 10
    else:
        reason = 'host observation unknown'
        status['failures'].append(reason)
        events.insert(-1, {'event': 'safety_failure', 'reason': reason, 'monotonic_ns': 2_600_000_000})
    result = reduce_host(raw, status, events)
    assert result['body_valid'] and not result['monitor_valid'] and not result['qualified']
    assert not any(result['selected_next_stage_flags'].values())


def test_wrong_prospective_geometry_cannot_pass_from_matching_logical_bytes():
    raw, status, events = host_fixture('flat80')
    result = reduce_host(raw, status, events, geometry='kv80_leaves')
    assert not result['qualified']
    assert not result['checks']['schema_and_selected_arm']
    assert not result['checks']['allocation_inventory']


def test_module_import_stays_gpu_free():
    import subprocess
    subprocess.run([sys.executable, '-B', '-c',
        'import sys; import audit; assert "torch" not in sys.modules; assert "transformers" not in sys.modules'],
        cwd=Path(__file__).resolve().parent, check=True)


def pressure_fixture():
    gib, mib = audit.GIB, 1024 ** 2
    kv, blocks, demand, margin = audit.KV_BYTES, 4 * audit.KV_BYTES, 8 * audit.KV_BYTES, 5 * gib // 2
    target = demand + margin - 128 * mib
    ballast = (42 * gib - target) // (2 * mib) * 2 * mib
    free = 42 * gib - ballast
    highwater = dict(prefill=768 * mib, decode=768 * mib, unknown=768 * mib)

    def policy(admitted=0, rejected=0, reclaim=0, last=None):
        return dict(admitted=admitted, rejected=rejected, active=0, max_active=int(admitted > 0),
                    safety_margin_bytes=margin, workspace_highwater_bytes=highwater.copy(),
                    retry_count=0, telemetry_errors=0, cache_reclaim_errors=0,
                    cache_reclaim_attempts=reclaim, last_sample=last)

    rejected_sample = dict(phase='restore', required_bytes=demand, free_bytes=free, safety_margin_bytes=margin)
    admitted_sample = dict(rejected_sample, free_bytes=free + 2 * gib)
    initial, refused, admitted, final_policy = policy(), policy(0, 1, 1, rejected_sample), policy(1, 1, 2, admitted_sample), policy(5, 1, 2, admitted_sample)
    blockers = [f'r9v-blocker-{i}' for i in range(4)]
    stages = ('startup_clean', 'blockers_resident', 'pressure_ready', 'before_release_before',
        'before_release_after', 'blockers_parked', 'allocator_reuse_before', 'allocator_reuse_during',
        'allocator_reuse_after', 'after_release_before', 'after_release_after', 'copy_closed',
        'sessions_closed', 'ballast_released', 'final_cache_released')
    snapshots = {}
    for index, stage in enumerate(stages):
        p = initial if index < 4 else refused if index < 10 else admitted if index < 12 else final_policy
        empty = stage in ('startup_clean', 'sessions_closed', 'ballast_released', 'final_cache_released')
        names = [] if empty else blockers if stage == 'copy_closed' else ['r9v-copy', *blockers]
        sessions, host = {}, {}
        for sid in names:
            resident = (sid != 'r9v-copy' and 1 <= index <= 4) or (sid == 'r9v-copy' and index == 10)
            size = demand if sid == 'r9v-copy' else kv
            sessions[sid] = dict(cache_len=8193 if resident else None, resident=resident, is_swapped=not resident,
                                 logical_bytes=size, resident_bytes=size if resident else 0)
            if not resident:
                host[sid] = size
        held = ballast if 2 <= index <= 12 else 0
        allocated = held + sum(s['resident_bytes'] for s in sessions.values()) + (kv if index == 7 else 0)
        reserved = 0 if index in (0, 14) else 2 * gib if index == 1 else ballast + (2 * gib if index < 10 else 4 * gib)
        free_at = 44 * gib if index in (0, 14) else 42 * gib if index == 1 else free if index < 10 else free - 2 * gib
        snapshots[stage] = dict(allocated=allocated, reserved=reserved, free=free_at, total=45 * gib,
            peak_allocated=max(allocated, 1), peak_reserved=reserved, num_device_alloc=100 if index < 10 else 156,
            num_device_free=10 if index < 10 else 11, held_ballast_bytes=held, host_available_bytes=100 * gib,
            host={'reserved_bytes.current': 0 if index == 0 else 7 * gib if index < 5 else 10 * gib + gib // 2},
            sessions=sessions, host_mappings=host, controller=deepcopy(p), pool={})
    raw = dict(schema='r9v-pressure-probe/1', configuration=deepcopy(audit.PRESSURE_CONFIG),
        geometry=dict(layers=28, kv_heads=4, tokens=8193, head_dim=128, dtype='torch.float16', bytes_per_image=kv,
                      blocker_images=4, blocker_shape=[1, 4, 8193, 128], copy_batch_size=8,
                      copy_shape=[8, 4, 8193, 128], copy_bytes=demand, blocker_bytes=blocks),
        environment=dict(torch='2.8.0+cu128', allocator='native'), policy_before=initial, policy_after=final_policy,
        snapshots=snapshots, qualified=True, failure=None, cleanup_errors=[], live_release_bytes=blocks,
        setup_plan=dict(host_logical_payload_bytes=demand + blocks, host_pinned_reserved_bound=10 * gib + gib // 2,
            host_cpu_scratch_bound=4 * (demand // 56) + 256 * mib,
            host_peak_bound=10 * gib + gib // 2 + 4 * (demand // 56) + 256 * mib,
            fresh_device_bound=4 * 56 * 20 * mib, safety_margin_bytes=margin, host_available=100 * gib),
        pressure_plan=dict(ballast_bytes=ballast, target_free_bytes=target, expected_free_bytes=42 * gib - ballast,
            before_live_bound=blocks + ballast, after_live_bound=ballast + demand, required_bytes=demand,
            safety_margin_bytes=margin, threshold_bytes=demand + margin, ballast_chunk_bytes=gib),
        attempts=[], content_checks=[], copy_calls=[])
    for index, label in enumerate(('before_release', 'after_release')):
        attempt = dict(label=label, phase='restore', required_bytes=demand, safety_margin_bytes=margin,
                       before_snapshot=label + '_before', after_snapshot=label + '_after',
                       status='rejected' if not index else 'admitted', copy_calls_delta=index, reclaim_attempts_delta=1)
        if index:
            attempt['restored_bytes'] = demand
        else:
            attempt['rejection'] = dict(status='error', code='RESOURCE_EXHAUSTED', reason='physical_hbm_reservation',
                                        metrics=deepcopy(rejected_sample))
        raw['attempts'].append(attempt)
    contents = [('r9v-copy', 8, 100, 'host')] * 2
    contents += [(sid, 1, index, 'host') for index, sid in enumerate(blockers)]
    contents += [('r9v-copy', 8, 100, 'device')]
    contents += [(sid, 1, index, 'device') for index, sid in enumerate(blockers)]
    for sid, batch, seed, location in contents:
        record = dict(session_id=sid, batch=batch, seed=seed, location=location, pattern=audit.PATTERN,
                      bytes=batch * kv, exact=True, leaves=[])
        for leaf in range(56):
            sha = audit.expected_pattern_sha256(batch, leaf, seed)
            record['leaves'].append(dict(leaf=leaf, shape=[batch, 4, 8193, 128], dtype='torch.float16',
                device='cpu' if location == 'host' else 'cuda:0', pinned=location == 'host', numel=batch * kv // 112,
                bytes=batch * kv // 56, exact=True, actual_sha256=sha, expected_sha256=sha))
        raw['content_checks'].append(record)
    raw['copy_calls'] = [dict(session_id=sid, completed=True, began_ns=index * 100 + 1, ended_ns=index * 100 + 2)
                         for index, sid in enumerate(['r9v-copy', *blockers])]
    old = [dict(address=2 ** 40 + index * (kv // 56), bytes=kv // 56, shape=[1, 4, 8193, 128], dtype='torch.float16')
           for index in range(224)]
    raw['allocator_reuse'] = dict(requested_images=1, requested_bytes=kv, old_ranges=old,
        new_ranges=deepcopy(old[:56]), overlap_bytes=kv, observed=True,
        before_snapshot='allocator_reuse_before', during_snapshot='allocator_reuse_during', after_snapshot='allocator_reuse_after')
    events = [{'event': 'worker_body_begin'}, {'event': 'restore_attempt_begin', 'label': 'before_release', 'required_bytes': demand},
              {'event': 'restore_attempt_end', 'label': 'before_release', 'status': 'rejected', 'copy_calls_delta': 0},
              {'event': 'restore_attempt_begin', 'label': 'after_release', 'required_bytes': demand},
              {'event': 'restore_attempt_end', 'label': 'after_release', 'status': 'admitted', 'copy_calls_delta': 1},
              {'event': 'cleanup_complete'}, {'event': 'worker_body_complete'}]
    for index, event in enumerate(events):
        event['monotonic_ns'] = index * 1_000_000_000
    status, monitor_events = monitor_fixture()
    return raw, status, monitor_events, events


def reduce_pressure(case):
    raw, status, monitor_events, events = case
    return audit.reduce_pressure(raw, status, monitor_events=monitor_events, body_events=events)


def test_independent_full_pattern_hash_matches_cpu_tensor_source():
    import hashlib
    import torch
    from pressure_probe import pattern_tensor
    assert not torch.cuda.is_initialized()
    actual = pattern_tensor(torch, [1, 4, 8193, 128], 23, 3)
    assert audit.expected_pattern_sha256(1, 23, 3) == hashlib.sha256(memoryview(actual.numpy())).hexdigest()
    assert not torch.cuda.is_initialized()


def test_selected_pressure_witness_passes_but_is_not_service_qualification():
    case = pressure_fixture()
    before = deepcopy(case[0])
    result = reduce_pressure(case)
    assert result['qualified'], result['failed_checks']
    assert result['allocator_address_reuse_valid'] and result['exact_copy_admission_crossing_valid']
    assert result['pointer_overlap_bytes'] == audit.KV_BYTES
    assert result['pointer_sample_bytes'] == audit.KV_BYTES
    assert not any(result['selected_next_stage_flags'].values())
    assert result['source_manifests_verified'] is False
    assert case[0] == before


@pytest.mark.parametrize('mutate', [
    lambda r: r['attempts'].pop(0),
    lambda r: r['attempts'][0].update(status='admitted'),
    lambda r: r['attempts'][0].update(copy_calls_delta=1),
    lambda r: r['attempts'][1].update(required_bytes=audit.KV_BYTES),
    lambda r: r['attempts'][1].update(restored_bytes=0),
    lambda r: r['attempts'][1].update(copy_calls_delta=0),
    lambda r: r['attempts'][1].update(safety_margin_bytes=0),
    lambda r: r['attempts'][1].update(reclaim_attempts_delta=0),
    lambda r: r['snapshots']['after_release_after']['controller']['last_sample'].update(free_bytes=1),
    lambda r: r['snapshots']['before_release_after']['controller']['last_sample'].update(free_bytes=44 * audit.GIB),
    lambda r: r['snapshots']['after_release_before'].update(held_ballast_bytes=0),
    lambda r: r['snapshots']['blockers_parked'].update(allocated=r['snapshots']['before_release_after']['allocated']),
    lambda r: r['snapshots']['blockers_parked']['sessions']['r9v-blocker-0'].update(resident=True),
    lambda r: r['snapshots']['after_release_after']['sessions']['r9v-copy'].update(resident_bytes=0),
    lambda r: r['snapshots']['final_cache_released'].update(sessions={'hidden': {}}),
    lambda r: r['snapshots']['final_cache_released'].update(allocated=1),
    lambda r: r['policy_after']['workspace_highwater_bytes'].update(prefill=1),
    lambda r: r['content_checks'].pop(),
    lambda r: r['content_checks'][0]['leaves'].pop(),
    lambda r: r['content_checks'][0]['leaves'][0].update(actual_sha256='b' * 64),
    lambda r: r['content_checks'][0]['leaves'][0].update(actual_sha256='b' * 64, expected_sha256='b' * 64),
    lambda r: r['content_checks'][0]['leaves'][0].update(shape=[1, 4, 8193, 128]),
    lambda r: r['copy_calls'].pop(),
    lambda r: r['copy_calls'][0].update(completed=False),
    lambda r: r['setup_plan'].update(host_pinned_reserved_bound=12 * audit.KV_BYTES),
    lambda r: r.update(failure='failure after all copies'),
], ids=['missing-refusal', 'no-refusal', 'copy-before-admission', 'changed-demand', 'no-real-copy',
        'no-copy-call', 'lower-margin', 'no-reclaim-call', 'still-insufficient-admission', 'not-actually-pressured',
        'ballast-released-instead', 'no-live-release', 'no-op-park', 'no-resident-copy', 'missing-close',
        'live-leak', 'lower-highwater', 'missing-integrity-group', 'missing-integrity-leaf', 'wrong-content',
        'self-consistent-fake-hash', 'wrong-copy-shape', 'missing-copy-call', 'incomplete-copy',
        'logical-host-budget', 'post-copy-failure'])
def test_pressure_negative_controls_do_not_accept_producer_qualified(mutate):
    case = pressure_fixture()
    mutate(case[0])
    result = reduce_pressure(case)
    assert not result['qualified'] and not result['exact_copy_admission_crossing_valid']


@pytest.mark.parametrize('mutation', ['disjoint-addresses', 'fake-overlap', 'new-driver-allocation',
                                     'driver-free-change', 'not-released', 'skipped', 'all-four-images'])
def test_address_reuse_is_distinct_from_successful_copy_admission(mutation):
    case = pressure_fixture()
    raw = case[0]
    if mutation == 'disjoint-addresses':
        for item in raw['allocator_reuse']['new_ranges']:
            item['address'] += 2 ** 40
    elif mutation == 'fake-overlap':
        raw['allocator_reuse']['overlap_bytes'] -= 1
    elif mutation == 'new-driver-allocation':
        raw['snapshots']['allocator_reuse_during']['num_device_alloc'] += 1
    elif mutation == 'driver-free-change':
        raw['snapshots']['allocator_reuse_during']['free'] += 1
    elif mutation == 'not-released':
        raw['snapshots']['allocator_reuse_after']['allocated'] += audit.KV_BYTES
        raw['snapshots']['allocator_reuse_after']['peak_allocated'] += audit.KV_BYTES
    elif mutation == 'all-four-images':
        raw['allocator_reuse']['requested_images'] = 4
    else:
        raw['allocator_reuse']['skipped'] = 'fresh fallback exceeds safety reserve'
    result = reduce_pressure(case)
    assert not result['qualified'] and not result['allocator_address_reuse_valid']
    assert result['exact_copy_admission_crossing_valid']


def test_pressure_monitor_failure_preserves_valid_component_observations():
    case = pressure_fixture()
    timeout_fixture(case[1], case[2])
    result = reduce_pressure(case)
    assert result['body_valid'] and result['exact_copy_admission_crossing_valid'] and result['allocator_address_reuse_valid']
    assert not result['monitor_valid'] and not result['qualified']
    assert not any(result['selected_next_stage_flags'].values())


def test_source_freeze_requires_each_actual_captured_source_hash():
    frozen = {'/a.py': 'a' * 64, '/b.py': 'b' * 64}
    manifest = {'files': [{'original': name, 'sha256': sha} for name, sha in frozen.items()]}
    assert audit._freeze_bound(frozen, manifest)
    manifest['files'].pop()
    assert not audit._freeze_bound(frozen, manifest)
    assert not audit._freeze_bound({}, manifest)


def test_cli_help_is_gpu_free_and_exposes_runner_arguments():
    import subprocess
    done = subprocess.run([sys.executable, '-B', str(Path(audit.__file__)), '--help'], capture_output=True, text=True)
    assert done.returncode == 0
    assert '--capture' in done.stdout and '--out' in done.stdout
