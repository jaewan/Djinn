"""Independent CPU gates for selected, model-free R9-V resource diagnostics.

Logical release, host unpinning, allocator-address reuse, admission and monitor
validity are different predicates. No historical acquisition is upgraded here.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fleet_common import capture, digest, seal, verify, write_json

GIB = 1024 ** 3
KV_BYTES = 469_819_392
HOST_MODES = ("baseline_cached_exit", "explicit_cache_release")
SCOPE = ("Model-free component diagnostic only. Host samples are endpoint/middle checks, "
         "not full-image integrity. Address reuse and pressure admission are separate. "
         "No service/fleet timing, sustainable capacity, historical-monitor repair, or C2/C3 qualification.")


def _obj(value):
    return value if type(value) is dict else {}


def _list(value):
    return value if type(value) is list else []


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _sha(value):
    return type(value) is str and bool(re.fullmatch('[a-f0-9]{64}', value))


def _ordered(values):
    return bool(values) and all(_int(v) for v in values) and all(a <= b for a, b in zip(values, values[1:]))


def _same(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def monitor_facts(status, events):
    """Re-read raw query/host/exit observations; producer validity is not enough."""
    data, trace = _obj(status), _list(events)
    queries = _list(data.get('queries'))
    host = [e for e in trace if type(e) is dict and e.get('event') == 'host_sample']
    exits = [e for e in trace if type(e) is dict and e.get('event') == 'driver_exit']
    ownership = [e for e in trace if type(e) is dict and e.get('event') == 'census_ownership']
    failures = _list(data.get('failures'))
    safety_events = [e.get('reason') for e in trace if type(e) is dict and e.get('event') == 'safety_failure']
    bounds = _obj(data.get('bounds'))
    host_valid = (len(host) >= 2 and all(_int(e.get('rss_sum_bytes')) and e['rss_sum_bytes'] <= 96 * GIB
                  and _int(e.get('host_mem_available_bytes')) and e['host_mem_available_bytes'] >= 8 * GIB
                  and type(e.get('processes')) is list for e in host))
    query_shapes = len(queries) >= 2 and all(type(q) is dict for q in queries)
    query_timing = query_shapes and all(
        _ordered([q.get('started_monotonic_ns'), q.get('ended_monotonic_ns')])
        and _finite(q.get('duration_s')) and q['duration_s'] >= 0
        and math.isclose(q['duration_s'], (q['ended_monotonic_ns'] - q['started_monotonic_ns']) / 1e9,
                         rel_tol=0, abs_tol=1e-8) for q in queries)
    query_valid = query_timing and all(q.get('status') == 'ok' and q.get('error') is None
                                    and type(q.get('processes')) is list and q['duration_s'] <= 5 for q in queries)
    exit_valid = (type(data.get('returncode')) is int and data['returncode'] == 0 and len(exits) == 1
                  and type(exits[0].get('returncode')) is int and exits[0]['returncode'] == 0)
    clean_final = (data.get('final_gpu_census') == []
                   and _obj(data.get('owned_process_cleanup')).get('after') == []
                   and data.get('census_processes_remaining') == [] and bool(host) and host[-1].get('processes') == [])
    checks = {
        'monitor_schema': data.get('schema') == 'r9t-bounded-monitor/1',
        'declared_bounds_unchanged': bounds.get('query_timeout') == 5 and bounds.get('host_rss_gib') == 96
                                     and bounds.get('min_available_gib') == 8,
        'raw_host_safety_observations': host_valid,
        'raw_trace_time_order': _ordered([e.get('monotonic_ns') if type(e) is dict else None for e in trace]),
        'raw_query_timings': bool(query_timing),
        'all_queries_known_and_within_bound': bool(query_valid),
        'query_endpoints_empty': bool(query_shapes and queries[0].get('phase') == 'preflight'
                                     and queries[-1].get('phase') == 'final'
                                     and queries[0].get('processes') == queries[-1].get('processes') == []),
        'no_foreign_or_unresolved_observations': bool(ownership) and all(
            e.get('foreign') == [] and e.get('unresolved') == [] for e in ownership),
        'actual_driver_exit_zero': exit_valid,
        'final_owned_and_gpu_absent': clean_final,
        'recorded_valid_without_failures': data.get('valid_capture') is True
                                           and data.get('failure') is None and data.get('failures') == []
                                           and safety_events == [],
        'failure_inventory_consistent': type(data.get('failures')) is list
                                         and all(type(f) is str for f in failures + safety_events)
                                         and set(failures) == set(safety_events),
    }
    unknown = [q for q in queries if type(q) is dict and q.get('status') != 'ok']
    timeout_only = (bool(failures) and bool(unknown) and checks['failure_inventory_consistent']
                    and all(type(f) is str and 'census unknown: declared census query timeout' in f for f in failures)
                    and all(q.get('status') == 'unknown' and q.get('error') == 'declared census query timeout'
                            and q.get('processes') is None for q in unknown)
                    and all(q.get('status') != 'ok' or q.get('duration_s', 6) <= 5 for q in queries)
                    and host_valid and checks['raw_query_timings'] and checks['declared_bounds_unchanged']
                    and checks['no_foreign_or_unresolved_observations'] and checks['query_endpoints_empty'])
    return dict(checks=checks, monitor_valid=all(checks.values()), exit_valid=exit_valid,
                clean_final=clean_final, selected_census_timeout_only=bool(timeout_only), raw_status=status)


def host_geometry(name):
    if name not in ('flat80', 'kv80_leaves'):
        raise ValueError('unselected host geometry')
    flat = name == 'flat80'
    leaves, shape, elements = (1, [KV_BYTES], KV_BYTES) if flat else (56, [1, 4, 8193, 128], 4 * 8193 * 128)
    size = elements * (1 if flat else 2)
    rounded = 1 << (size - 1).bit_length()
    return dict(name=name, sessions=80, allocations_per_session=leaves, allocation_count=80 * leaves,
                shape=shape, dtype='torch.uint8' if flat else 'torch.float16', element_size=1 if flat else 2,
                elements_per_allocation=elements, payload_bytes_per_allocation=size,
                rounded_bytes_per_allocation=rounded, total_payload_bytes=80 * KV_BYTES,
                expected_reserved_bytes=80 * leaves * rounded)


def _disjoint(ranges):
    ordered = sorted(ranges)
    return all(a + size <= b for (a, size), (b, _) in zip(ordered, ordered[1:]))


def reduce_host(raw, monitor_status, expected_mode, expected_geometry, *, monitor_events=None):
    """Audit the fixed host body separately from exit/census qualification."""
    data, checks = _obj(raw), {}
    geometry = host_geometry(expected_geometry)
    if expected_mode not in HOST_MODES:
        raise ValueError('unselected host mode')
    count, total = geometry['allocation_count'], geometry['expected_reserved_bytes']
    checks['schema_and_selected_arm'] = (data.get('schema') == 'r9v-host-release/1'
        and data.get('mode') == expected_mode and _same(data.get('geometry'), geometry))
    environment = _obj(data.get('environment'))
    checks['pinned_private_api_environment'] = (environment.get('torch') == '2.8.0+cu128'
        and environment.get('torch_git') == 'a1cb3cc05d46d198467bebbb6e8fba50a325d4e7'
        and environment.get('cuda_build') == '12.8' and environment.get('cuda_initialized_before') is False
        and environment.get('private_release_api') == 'torch._C._host_emptyCache'
        and environment.get('private_release_callable') is True and type(environment.get('allocator_environment')) is dict)
    context = _obj(data.get('device_allocation'))
    checks['actual_context_allocation'] = (type(context.get('numel')) is int and context['numel'] == 1024 ** 2
        and type(context.get('nbytes')) is int and context['nbytes'] == 1024 ** 2
        and context.get('dtype') == 'torch.uint8' and context.get('device') == 'cuda:0' and _int(context.get('data_ptr'), 1))
    records = _list(data.get('allocations'))
    checks['allocation_inventory'] = len(records) == count and [r.get('index') if type(r) is dict else None for r in records] == list(range(count))
    records_valid, samples_valid, ranges = True, True, []
    for index, item in enumerate(records):
        row = _obj(item)
        records_valid &= (type(row.get('index')) is int and row['index'] == index
            and type(row.get('session')) is int and row['session'] == index // geometry['allocations_per_session']
            and type(row.get('leaf')) is int and row['leaf'] == index % geometry['allocations_per_session']
            and _same(row.get('shape'), geometry['shape']) and row.get('dtype') == geometry['dtype']
            and row.get('device') == 'cpu' and row.get('is_pinned') is True
            and all(type(row.get(k)) is int and row[k] == v for k, v in {
                'numel': geometry['elements_per_allocation'], 'element_size': geometry['element_size'],
                'nbytes': geometry['payload_bytes_per_allocation'], 'storage_nbytes': geometry['payload_bytes_per_allocation']}.items())
            and _int(row.get('data_ptr'), 1) and row.get('storage_data_ptr') == row.get('data_ptr'))
        samples_valid &= (_finite(row.get('fill_value')) and row['fill_value'] == index % 127
            and _same(row.get('sample_offsets'), [0, geometry['elements_per_allocation'] // 2, geometry['elements_per_allocation'] - 1])
            and type(row.get('samples')) is list and len(row['samples']) == 3
            and all(_finite(v) and v == index % 127 for v in row['samples']))
        if _int(row.get('data_ptr'), 1) and _int(row.get('storage_nbytes'), 1):
            ranges.append((row['data_ptr'], row['storage_nbytes']))
    checks['actual_geometry_pinning_and_storage'] = bool(records_valid and len(records) == count)
    checks['actual_pattern_samples'] = bool(samples_valid and len(records) == count)
    checks['distinct_live_allocations'] = len(ranges) == count and _disjoint(ranges)
    snapshots = _obj(data.get('snapshots'))
    stages = ('baseline', 'allocated', 'after_del', 'after_release')
    counters = ('allocation.current', 'allocated_bytes.current', 'segment.current', 'reserved_bytes.current',
                'num_host_alloc', 'num_host_free')
    hosts = {stage: _obj(_obj(snapshots.get(stage)).get('host')) for stage in stages}
    counter_valid = all(all(_int(host.get(k)) for k in counters) for host in hosts.values())
    checks['complete_raw_host_counters'] = counter_valid
    checks['snapshot_time_order'] = _ordered([_obj(snapshots.get(s)).get('monotonic_ns') for s in stages])
    if counter_valid:
        base = hosts['baseline']
        checks['fresh_host_baseline'] = all(base[k] == 0 for k in counters[:4])
        checks['host_allocation_minus_free_is_reserved_segments'] = all(
            h['num_host_alloc'] - h['num_host_free'] == h['segment.current'] for h in hosts.values())
        for stage in stages:
            host = hosts[stage]
            active = stage == 'allocated'
            cached = stage in ('allocated', 'after_del') or (stage == 'after_release' and expected_mode == 'baseline_cached_exit')
            checks['host.' + stage + '.active_count'] = host['allocation.current'] == (count if active else 0)
            checks['host.' + stage + '.active_rounded_bytes'] = host['allocated_bytes.current'] == (total if active else 0)
            checks['host.' + stage + '.reserved_segments'] = host['segment.current'] == (count if cached else 0)
            checks['host.' + stage + '.reserved_rounded_bytes'] = host['reserved_bytes.current'] == (total if cached else 0)
            checks['host.' + stage + '.allocation_calls'] = host['num_host_alloc'] - base['num_host_alloc'] == (0 if stage == 'baseline' else count)
            checks['host.' + stage + '.free_calls'] = host['num_host_free'] - base['num_host_free'] == (count if stage == 'after_release' and expected_mode == 'explicit_cache_release' else 0)
    device_valid, totals = True, []
    for stage in stages:
        device = _obj(_obj(snapshots.get(stage)).get('device'))
        good = (all(_int(device.get(k)) for k in ('allocated', 'reserved', 'peak_allocated', 'peak_reserved', 'free', 'total'))
                and device['total'] > 0 and device['free'] <= device['total']
                and device['reserved'] >= device['allocated'] and device['peak_allocated'] >= device['allocated']
                and device['peak_reserved'] >= device['reserved']
                and device['allocated'] == (1024 ** 2 if stage in ('baseline', 'allocated') else 0))
        device_valid &= good
        totals.append(device.get('total'))
    checks['one_mib_device_context_then_zero_live_bytes'] = bool(device_valid and len(set(totals)) == 1)
    flush = _obj(data.get('flush'))
    explicit = expected_mode == 'explicit_cache_release'
    checks['selected_drain_invocation'] = (flush.get('requested') is explicit and flush.get('called') is explicit
        and flush.get('returned') is explicit and flush.get('api') == 'torch._C._host_emptyCache'
        and (_ordered([_obj(snapshots.get('after_del')).get('monotonic_ns'), flush.get('start_ns'),
                       flush.get('end_ns'), _obj(snapshots.get('after_release')).get('monotonic_ns')]) if explicit
             else flush.get('start_ns') is None and flush.get('end_ns') is None))
    events = _list(data.get('events'))
    names = [e.get('event') if type(e) is dict else None for e in events]
    required = ['cuda_context_begin', 'allocation_begin', 'allocation_complete',
                'references_release_begin', 'references_release_complete']
    required += ['host_cache_release_begin', 'host_cache_release_end'] if explicit else ['host_cache_release_skipped']
    required += ['worker_body_complete']
    selected = [n for n in names if n in required]
    checks['body_phase_inventory_and_order'] = selected == required and _ordered(
        [e.get('monotonic_ns') if type(e) is dict else None for e in events])
    stage_events = {name: next((_obj(e) for e in events if _obj(e).get('event') == name), {}) for name in required}
    checks['observations_bound_to_phase_markers'] = _ordered([
        stage_events['cuda_context_begin'].get('monotonic_ns'),
        _obj(snapshots.get('baseline')).get('monotonic_ns'),
        stage_events['allocation_begin'].get('monotonic_ns'),
        stage_events['allocation_complete'].get('monotonic_ns'),
        _obj(snapshots.get('allocated')).get('monotonic_ns'),
        stage_events['references_release_begin'].get('monotonic_ns'),
        _obj(snapshots.get('after_del')).get('monotonic_ns'),
        stage_events['references_release_complete'].get('monotonic_ns'),
        stage_events['host_cache_release_begin' if explicit else 'host_cache_release_skipped'].get('monotonic_ns'),
        _obj(snapshots.get('after_release')).get('monotonic_ns'),
        stage_events['worker_body_complete'].get('monotonic_ns')])
    if explicit:
        checks['flush_timestamps_match_actual_markers'] = (flush.get('start_ns') == stage_events['host_cache_release_begin'].get('monotonic_ns')
            and flush.get('end_ns') == stage_events['host_cache_release_end'].get('monotonic_ns'))
    checks['body_returned_without_recorded_error'] = (data.get('body_complete') is True
        and data.get('interpreter_exit_observed_here') is False and not data.get('failure') and not data.get('error'))
    monitor = monitor_facts(monitor_status, monitor_events)
    body_valid = all(checks.values())
    eligible = (body_valid and monitor['exit_valid'] and monitor['clean_final']
                and (monitor['monitor_valid'] or monitor['selected_census_timeout_only']))
    return dict(schema='r9v-host-release-audit/1', qualified=body_valid and monitor['monitor_valid'],
        body_valid=body_valid, explicit_host_drain_valid=explicit and body_valid,
        monitor_valid=monitor['monitor_valid'], checks=checks,
        failed_checks=[k for k, v in checks.items() if not v], monitor=monitor,
        selected_next_stage_flags={
            'allow_flat_explicit_release': expected_geometry == 'flat80' and not explicit and eligible,
            'allow_leaf_explicit_release': expected_geometry == 'flat80' and explicit and body_valid and monitor['monitor_valid']},
        source_manifests_verified=False, scope=SCOPE)


def _read(path):
    return json.loads(Path(path).read_text())


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _freeze_bound(frozen, manifest):
    rows = _list(_obj(manifest).get('files'))
    stored = {_obj(row).get('original'): _obj(row).get('sha256') for row in rows
              if type(_obj(row).get('original')) is str}
    return (type(frozen) is dict and bool(frozen)
            and all(type(path) is str and _sha(sha) and stored.get(path) == sha for path, sha in frozen.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    outer = args.capture.resolve()
    out = capture(args.out.resolve(), extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
    result, status, monitor_events = None, None, []
    try:
        verify(outer)
        outer_sha = digest(outer / 'manifest.json')
        selected = _read(outer / 'result.json')
        acquisition = outer / 'acquisition'
        status = _read(outer / 'worker.status.json')
        monitor_events = _lines(outer / 'worker.events.jsonl')
        body_events = _lines(acquisition / 'events.jsonl') if (acquisition / 'events.jsonl').exists() else []
        raw_present = (acquisition / 'result.json').is_file()
        raw = _read(acquisition / 'result.json') if raw_present else {'failure': 'raw body result absent'}
        host_stages = {'flat_cached_exit': ('baseline_cached_exit', 'flat80'),
                       'flat_explicit_release': ('explicit_cache_release', 'flat80'),
                       'leaf_explicit_release': ('explicit_cache_release', 'kv80_leaves')}
        stage = selected.get('stage')
        if stage in host_stages:
            mode, geometry = host_stages[stage]
            result = reduce_host(raw, status, mode, geometry, monitor_events=monitor_events)
        elif stage == 'pressure':
            result = reduce_pressure(raw, status, monitor_events=monitor_events, body_events=body_events)
        else:
            raise ValueError('capture is not a selected R9-V GPU diagnostic stage')
        checks = {'raw_body_result_present': raw_present,
                  'outer_monitor_matches_raw': _same(selected.get('monitor'), status),
                  'raw_source_freeze_bound_to_actual_copies': _freeze_bound(selected.get('frozen_sources'), _read(outer / 'source_manifest.json')),
                  'source_inventory_unchanged': _same(_read(outer / 'source_check.json'), {'unchanged': True, 'changed': []}),
                  'qualification_not_inferred_from_acquisition': selected.get('qualification_inferred') is False}
        if (acquisition / 'manifest.json').exists():
            verify(acquisition)
            checks['inner_capture_sealed'] = True
        else:
            checks['inner_capture_sealed'] = False
        cpu = Path(selected['cpu_gate']).resolve()
        verify(cpu)
        cpu_result = _read(cpu / 'result.json')
        checks['matching_executed_cpu_gate'] = (digest(cpu / 'manifest.json') == selected.get('cpu_gate_manifest')
            and cpu_result.get('passed') is True and _same(cpu_result.get('frozen_sources'), selected.get('frozen_sources')))
        if stage in host_stages:
            input_data = _read(acquisition / 'input.json')
            checks['declared_host_input_bound'] = (input_data.get('mode') == mode
                and _same(input_data.get('geometry'), host_geometry(geometry))
                and input_data.get('device_bytes') == 1024 ** 2 and input_data.get('release_api') == 'torch._C._host_emptyCache'
                and input_data.get('source_sha256') == _obj(selected.get('frozen_sources')).get(str(HERE / 'host_release_probe.py')))
            checks['full_allocation_journal_matches_result'] = ((acquisition / 'allocations.jsonl').exists()
                and _same(_lines(acquisition / 'allocations.jsonl'), raw.get('allocations')))
            checks['body_journal_matches_result'] = _same(body_events, raw.get('events'))
            checks['environment_and_device_receipts_match'] = (raw_present
                and _same(_read(acquisition / 'environment.json'), raw.get('environment'))
                and _same(_read(acquisition / 'device_allocation.json'), raw.get('device_allocation')))
            checks['all_saved_snapshots_match_result'] = all(
                (acquisition / 'snapshots' / (tag + '.json')).exists()
                and _same(_read(acquisition / 'snapshots' / (tag + '.json')), _obj(raw.get('snapshots')).get(tag))
                for tag in ('baseline', 'allocated', 'after_del', 'after_release'))
            if stage != 'flat_cached_exit':
                prior = _obj(selected.get('selected_prerequisite'))
                prior_root = Path(prior['source_capture']).resolve()
                verify(prior_root)
                previous = _read(prior_root / 'acquisition/result.json')
                prior_mode = 'baseline_cached_exit' if stage == 'flat_explicit_release' else 'explicit_cache_release'
                reaudited = reduce_host(previous, _read(prior_root / 'worker.status.json'), prior_mode, 'flat80',
                    monitor_events=_lines(prior_root / 'worker.events.jsonl'))
                needed = 'allow_flat_explicit_release' if stage == 'flat_explicit_release' else 'allow_leaf_explicit_release'
                checks['prerequisite_recomputed_and_environment_matches'] = (
                    digest(prior_root / 'manifest.json') == prior.get('source_manifest')
                    and reaudited['selected_next_stage_flags'][needed]
                    and _same(previous.get('environment'), raw.get('environment')))
        verify(outer)
        verify(cpu)
        checks['source_capture_still_sealed'] = digest(outer / 'manifest.json') == outer_sha
        verified = all(checks.values())
        result.update(source_capture=str(outer), source_manifest_sha256=outer_sha,
            source_manifests_verified=verified, source_checks=checks,
            frozen_sources=selected.get('frozen_sources'), stage=stage, raw_body_present=raw_present)
        result['qualified'] = result['qualified'] and verified
        if not verified:
            result['selected_next_stage_flags'] = {key: False for key in result['selected_next_stage_flags']}
        write_json(out / 'reduction.json', result)
        return 0 if result['qualified'] else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        failed = dict(result) if type(result) is dict else dict(schema='r9v-audit-failure/1',
            body_valid=False, monitor_valid=False, monitor=monitor_facts(status, monitor_events), scope=SCOPE)
        failed.update(qualified=False, error=repr(exc), source_capture=str(outer), source_manifests_verified=False,
            selected_next_stage_flags={'allow_flat_explicit_release': False, 'allow_leaf_explicit_release': False})
        write_json(out / 'reduction.json', failed)
        return 2
    finally:
        seal(out)


PATTERN = '((flat_index % 251 + (seed * 31 + leaf * 17) % 251) % 251) - 125; fp16'
PRESSURE_CONFIG = dict(blocker_images=4, copy_batch_size=8, max_live_device_bytes=40 * GIB,
    max_ballast_bytes=40 * GIB, max_host_bytes=16 * GIB, min_host_available_bytes=8 * GIB,
    target_shortfall_bytes=128 * 1024 ** 2, tolerance_bytes=32 * 1024 ** 2,
    ballast_chunk_bytes=GIB, device=0)


@lru_cache(maxsize=512)
def expected_pattern_sha256(batch, leaf, seed):
    """Hash the entire specified FP16 pattern, independently and without torch.

The 251-value periodic sequence lets CPU audit stream at most ~1 MiB scratch;
it does not need to load another multi-GiB tensor or trust a producer hash.
"""
    if not (type(batch) is int and batch in (1, 8) and type(leaf) is int and 0 <= leaf < 56
            and type(seed) is int and seed in (0, 1, 2, 3, 100)):
        raise ValueError('unselected pattern')
    offset = (seed * 31 + leaf * 17) % 251
    period = b''.join(struct.pack('<e', (index + offset) % 251 - 125) for index in range(251))
    chunk, remaining = period * 2048, batch * KV_BYTES // 56
    hasher = hashlib.sha256()
    while remaining:
        size = min(remaining, len(chunk))
        hasher.update(chunk[:size])
        remaining -= size
    return hasher.hexdigest()


def _range_rows(rows, count):
    if type(rows) is not list or len(rows) != count:
        return None
    result = []
    for row in rows:
        item = _obj(row)
        if not (_int(item.get('address'), 1) and type(item.get('bytes')) is int and item['bytes'] == KV_BYTES // 56
                and _same(item.get('shape'), [1, 4, 8193, 128]) and item.get('dtype') == 'torch.float16'):
            return None
        result.append((item['address'], item['bytes']))
    return sorted(result) if _disjoint(result) else None


def _intersection(left, right):
    # Inputs are independently checked disjoint ranges, so no alias double count.
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        total += max(0, min(a[0] + a[1], b[0] + b[1]) - max(a[0], b[0]))
        if a[0] + a[1] <= b[0] + b[1]:
            i += 1
        else:
            j += 1
    return total


def reduce_pressure(raw, monitor_status, *, monitor_events=None, body_events=None):
    """Recompute the selected exact-copy and distinct address-reuse witnesses."""
    data, checks = _obj(raw), {}
    config, snapshots = _obj(data.get('configuration')), _obj(data.get('snapshots'))
    blocks, demand, margin = 4 * KV_BYTES, 8 * KV_BYTES, 5 * GIB // 2
    threshold, tolerance = demand + margin, PRESSURE_CONFIG['tolerance_bytes']
    checks['selected_configuration'] = _same(config, PRESSURE_CONFIG)
    geometry = _obj(data.get('geometry'))
    checks['selected_exact_copy_geometry'] = data.get('schema') == 'r9v-pressure-probe/1' and all(
        _same(geometry.get(k), v) for k, v in dict(layers=28, kv_heads=4, tokens=8193, head_dim=128,
            dtype='torch.float16', bytes_per_image=KV_BYTES, blocker_images=4, blocker_shape=[1, 4, 8193, 128],
            copy_batch_size=8, copy_shape=[8, 4, 8193, 128], copy_bytes=demand, blocker_bytes=blocks).items())
    environment = _obj(data.get('environment'))
    checks['native_allocator_pinned_torch'] = environment.get('torch') == '2.8.0+cu128' and environment.get('allocator') == 'native'
    required_tags = ('startup_clean', 'blockers_resident', 'pressure_ready', 'before_release_before',
        'before_release_after', 'blockers_parked', 'allocator_reuse_before', 'allocator_reuse_during',
        'allocator_reuse_after', 'after_release_before', 'after_release_after', 'copy_closed',
        'sessions_closed', 'ballast_released', 'final_cache_released')
    checks['required_snapshot_inventory'] = set(snapshots) == set(required_tags)
    snap = {tag: _obj(snapshots.get(tag)) for tag in required_tags}
    numeric_keys = ('allocated', 'reserved', 'free', 'total', 'peak_allocated', 'peak_reserved',
                    'num_device_alloc', 'num_device_free', 'held_ballast_bytes', 'host_available_bytes')
    checks['raw_device_and_host_observations'] = all(
        all(_int(s.get(k)) for k in numeric_keys) and s['total'] > 0 and s['free'] <= s['total']
        and s['reserved'] >= s['allocated'] and s['peak_allocated'] >= s['allocated'] and s['peak_reserved'] >= s['reserved']
        and s['allocated'] <= 40 * GIB and s['host_available_bytes'] >= 8 * GIB
        and _int(_obj(s.get('host')).get('reserved_bytes.current'))
        and s['host']['reserved_bytes.current'] <= 16 * GIB for s in snap.values())
    highwater = {'prefill': 768 * 1024 ** 2, 'decode': 768 * 1024 ** 2, 'unknown': 768 * 1024 ** 2}
    policies = [_obj(data.get('policy_before')), _obj(data.get('policy_after'))]
    policies += [_obj(s.get('controller')) for s in snap.values()]
    checks['policy_never_lowered_or_active_at_observation'] = all(
        _same(p.get('workspace_highwater_bytes'), highwater) and type(p.get('safety_margin_bytes')) is int
        and p['safety_margin_bytes'] == margin and p.get('active') == 0 and p.get('retry_count') == 0
        and p.get('cache_reclaim_errors') == 0 and p.get('telemetry_errors') == 0 for p in policies)
    checks['actual_total_restore_admissions'] = (policies[0].get('admitted') == policies[0].get('rejected') == 0
        and policies[1].get('admitted') == 5 and policies[1].get('rejected') == 1 and policies[1].get('max_active') == 1)
    setup = _obj(data.get('setup_plan'))
    rounded, scratch = 56 * 128 * 1024 ** 2 + 4 * 56 * 16 * 1024 ** 2, 4 * (demand // 56) + 256 * 1024 ** 2
    fresh = max(56 * 66 * 1024 ** 2, 4 * 56 * 20 * 1024 ** 2)
    checks['setup_counts_rounded_pinned_bytes_and_scratch'] = all(_same(setup.get(k), v) for k, v in {
        'host_logical_payload_bytes': demand + blocks, 'host_pinned_reserved_bound': rounded,
        'host_cpu_scratch_bound': scratch, 'host_peak_bound': rounded + scratch,
        'fresh_device_bound': fresh, 'safety_margin_bytes': margin}.items()) and (
        _int(setup.get('host_available')) and setup['host_available'] >= rounded + scratch + 8 * GIB)
    plan = _obj(data.get('pressure_plan'))
    resident, parked = snap['blockers_resident'], snap['blockers_parked']
    target = threshold - PRESSURE_CONFIG['target_shortfall_bytes']
    ballast = plan.get('ballast_bytes')
    scalar_ready = checks['raw_device_and_host_observations'] and _int(ballast, 1)
    checks['pressure_planned_once_from_observed_headroom'] = bool(scalar_ready and ballast <= 40 * GIB
        and ballast == ((resident['free'] - target) // (2 * 1024 ** 2)) * (2 * 1024 ** 2)
        and all(_same(plan.get(k), v) for k, v in dict(target_free_bytes=target,
            expected_free_bytes=resident['free'] - ballast, before_live_bound=resident['allocated'] + ballast,
            after_live_bound=resident['allocated'] + ballast - blocks + demand, required_bytes=demand,
            safety_margin_bytes=margin, threshold_bytes=threshold, ballast_chunk_bytes=GIB).items())
        and max(resident['allocated'] + ballast, resident['allocated'] + ballast - blocks + demand) <= 40 * GIB)
    pressure_tags = required_tags[2:13]
    checks['ballast_held_through_both_attempts_and_cleanup'] = bool(_int(ballast, 1)
        and all(snap[t].get('held_ballast_bytes') == ballast for t in pressure_tags)
        and all(snap[t].get('held_ballast_bytes') == 0 for t in ('startup_clean', 'blockers_resident', 'ballast_released', 'final_cache_released')))
    checks['actual_pre_release_pressure_straddles_declared_target'] = all(
        _int(snap[t].get('free')) and margin < snap[t]['free'] < threshold and abs(snap[t]['free'] - target) <= tolerance
        for t in ('pressure_ready', 'before_release_before', 'before_release_after', 'blockers_parked',
                  'allocator_reuse_after', 'after_release_before'))
    checks['actual_blocker_live_release_exact'] = bool(scalar_ready
        and resident['allocated'] + ballast - parked['allocated'] == blocks
        and snap['before_release_after']['allocated'] - parked['allocated'] == blocks
        and data.get('live_release_bytes') == blocks)

    # Recompute each named session's geometry and ownership, not only pool totals.
    blockers = [f'r9v-blocker-{i}' for i in range(4)]
    for tag in required_tags:
        sessions, host = _obj(snap[tag].get('sessions')), _obj(snap[tag].get('host_mappings'))
        empty = tag in ('startup_clean', 'sessions_closed', 'ballast_released', 'final_cache_released')
        names = [] if empty else blockers if tag == 'copy_closed' else ['r9v-copy', *blockers]
        placed = type(snap[tag].get('sessions')) is dict and type(snap[tag].get('host_mappings')) is dict and set(sessions) == set(names)
        expected_host = {}
        for sid in names:
            state, size = _obj(sessions.get(sid)), demand if sid == 'r9v-copy' else KV_BYTES
            is_resident = (sid != 'r9v-copy' and tag in ('blockers_resident', 'pressure_ready', 'before_release_before', 'before_release_after')) or (sid == 'r9v-copy' and tag == 'after_release_after')
            placed &= (state.get('resident') is is_resident and state.get('is_swapped') is (not is_resident)
                and type(state.get('logical_bytes')) is int and state['logical_bytes'] == size
                and type(state.get('resident_bytes')) is int and state['resident_bytes'] == (size if is_resident else 0)
                and (type(state.get('cache_len')) is int and state['cache_len'] == 8193 if is_resident else state.get('cache_len') is None))
            if not is_resident:
                expected_host[sid] = size
        checks['placement.' + tag] = bool(placed and _same(host, expected_host))

    attempts = _list(data.get('attempts'))
    checks['two_unique_exact_copy_attempts'] = len(attempts) == 2 and [_obj(r).get('label') for r in attempts] == ['before_release', 'after_release']
    for index, label in enumerate(('before_release', 'after_release')):
        row = _obj(attempts[index]) if len(attempts) > index else {}
        before, after = snap[label + '_before'], snap[label + '_after']
        first = index == 0
        check = (row.get('label') == label and row.get('phase') == 'restore'
            and type(row.get('required_bytes')) is int and row['required_bytes'] == demand
            and type(row.get('safety_margin_bytes')) is int and row['safety_margin_bytes'] == margin
            and row.get('before_snapshot') == label + '_before' and row.get('after_snapshot') == label + '_after'
            and type(row.get('copy_calls_delta')) is int and row['copy_calls_delta'] == index
            and type(row.get('reclaim_attempts_delta')) is int and row['reclaim_attempts_delta'] == 1)
        pc, qc = _obj(before.get('controller')), _obj(after.get('controller'))
        check &= (all(_int(p.get(k)) for p in (pc, qc) for k in ('cache_reclaim_attempts', 'admitted', 'rejected'))
            and qc['cache_reclaim_attempts'] - pc['cache_reclaim_attempts'] == 1
            and qc['admitted'] - pc['admitted'] == index and qc['rejected'] - pc['rejected'] == int(first))
        sample = _obj(qc.get('last_sample'))
        check &= (sample.get('phase') == 'restore' and sample.get('required_bytes') == demand
                  and sample.get('safety_margin_bytes') == margin and _int(sample.get('free_bytes')))
        if first:
            rejection = _obj(row.get('rejection'))
            metrics = _obj(rejection.get('metrics'))
            check &= (row.get('status') == 'rejected' and 'restored_bytes' not in row
                and rejection.get('status') == 'error' and rejection.get('code') == 'RESOURCE_EXHAUSTED'
                and rejection.get('reason') == 'physical_hbm_reservation'
                and _same(metrics, sample) and _int(sample.get('free_bytes')) and sample['free_bytes'] < threshold
                and sample['free_bytes'] == after.get('free'))
        else:
            check &= (row.get('status') == 'admitted' and type(row.get('restored_bytes')) is int and row['restored_bytes'] == demand
                and not row.get('rejection') and _int(sample.get('free_bytes')) and sample['free_bytes'] >= threshold
                and _int(before.get('free')) and before['free'] < threshold
                and _int(before.get('allocated')) and _int(after.get('allocated')) and after['allocated'] - before['allocated'] == demand
                and _int(before.get('num_device_free')) and _int(after.get('num_device_free'))
                and after['num_device_free'] > before['num_device_free'])
        checks['admission.' + label] = bool(check)

    content_rows = _list(data.get('content_checks'))
    expected_content = [('r9v-copy', 8, 100, 'host')] * 2
    expected_content += [(sid, 1, index, 'host') for index, sid in enumerate(blockers)]
    expected_content += [('r9v-copy', 8, 100, 'device')]
    expected_content += [(sid, 1, index, 'device') for index, sid in enumerate(blockers)]
    checks['full_content_inventory'] = len(content_rows) == len(expected_content)
    for index, (sid, batch, seed, location) in enumerate(expected_content):
        row = _obj(content_rows[index]) if len(content_rows) > index else {}
        leaves = _list(row.get('leaves'))
        valid = (row.get('session_id') == sid and type(row.get('batch')) is int and row['batch'] == batch
            and type(row.get('seed')) is int and row['seed'] == seed and row.get('location') == location
            and row.get('pattern') == PATTERN and row.get('bytes') == batch * KV_BYTES and len(leaves) == 56)
        for leaf, item in enumerate(leaves):
            entry = _obj(item)
            if leaf >= 56:
                valid = False
                continue
            sha = expected_pattern_sha256(batch, leaf, seed)
            valid &= (type(entry.get('leaf')) is int and entry['leaf'] == leaf
                and _same(entry.get('shape'), [batch, 4, 8193, 128]) and entry.get('dtype') == 'torch.float16'
                and entry.get('device') == ('cpu' if location == 'host' else 'cuda:0')
                and entry.get('pinned') is (location == 'host') and entry.get('numel') == batch * KV_BYTES // 112
                and entry.get('bytes') == batch * KV_BYTES // 56 and entry.get('exact') is True
                and entry.get('actual_sha256') == entry.get('expected_sha256') == sha)
        checks[f'contents.{index}.{sid}.{location}'] = bool(valid)
    copy_calls = _list(data.get('copy_calls'))
    checks['actual_copy_call_inventory'] = len(copy_calls) == 5 and [_obj(c).get('session_id') for c in copy_calls] == ['r9v-copy', *blockers]
    checks['all_actual_copies_completed'] = len(copy_calls) == 5 and all(_obj(c).get('completed') is True
        and _ordered([_obj(c).get('began_ns'), _obj(c).get('ended_ns')]) for c in copy_calls)
    reuse = _obj(data.get('allocator_reuse'))
    old, new = _range_rows(reuse.get('old_ranges'), 224), _range_rows(reuse.get('new_ranges'), 56)
    overlap = _intersection(old, new) if old is not None and new is not None else None
    before, during, after = (snap['allocator_reuse_' + tag] for tag in ('before', 'during', 'after'))
    reuse_checks = {
        'one_selected_image_requested': reuse.get('requested_images') == 1 and reuse.get('requested_bytes') == KV_BYTES and not reuse.get('skipped'),
        'exact_pointer_range_inventory': old is not None and new is not None,
        'independent_nonzero_overlap': overlap is not None and 0 < overlap <= KV_BYTES and reuse.get('overlap_bytes') == overlap,
        'actual_live_allocation_and_release': all(_int(s.get('allocated')) for s in (before, during, after))
            and during['allocated'] - before['allocated'] == KV_BYTES and after['allocated'] == before['allocated'],
        'no_new_driver_allocation_or_free': all(_int(s.get(k)) for s in (before, during, after) for k in ('num_device_alloc', 'num_device_free'))
            and all(before[k] == during[k] == after[k] for k in ('num_device_alloc', 'num_device_free')),
        'actual_reserved_and_free_unchanged': all(_int(s.get(k)) for s in (before, during, after) for k in ('reserved', 'free'))
            and all(before[k] == during[k] == after[k] for k in ('reserved', 'free')),
    }
    checks.update({'allocator_reuse.' + key: bool(value) for key, value in reuse_checks.items()})
    checks['final_actual_cleanup'] = (snap['final_cache_released'].get('allocated') == snap['startup_clean'].get('allocated') == 0
        and snap['final_cache_released'].get('reserved') == snap['startup_clean'].get('reserved') == 0
        and snap['final_cache_released'].get('held_ballast_bytes') == 0 and not data.get('failure') and data.get('cleanup_errors') == [])
    events = _list(body_events)
    checks['actual_body_event_order'] = _ordered([_obj(e).get('monotonic_ns') for e in events])
    begins = [e for e in events if _obj(e).get('event') == 'restore_attempt_begin']
    ends = [e for e in events if _obj(e).get('event') == 'restore_attempt_end']
    checks['actual_two_attempt_events'] = ([_obj(e).get('label') for e in begins] == ['before_release', 'after_release']
        and [_obj(e).get('label') for e in ends] == ['before_release', 'after_release']
        and all(_obj(e).get('required_bytes') == demand for e in begins)
        and [_obj(e).get('status') for e in ends] == ['rejected', 'admitted']
        and [_obj(e).get('copy_calls_delta') for e in ends] == [0, 1])
    checks['body_completed_after_cleanup_without_error_event'] = (len(events) >= 2
        and _obj(events[0]).get('event') == 'worker_body_begin' and _obj(events[-1]).get('event') == 'worker_body_complete'
        and sum(_obj(e).get('event') == 'cleanup_complete' for e in events) == 1
        and not any(_obj(e).get('event') in ('probe_failed', 'worker_body_failed') for e in events))
    monitor = monitor_facts(monitor_status, monitor_events)
    reusable = all(reuse_checks.values())
    non_reuse = all(v for k, v in checks.items() if not k.startswith('allocator_reuse.'))
    return dict(schema='r9v-pressure-audit/1', qualified=all(checks.values()) and monitor['monitor_valid'],
        body_valid=all(checks.values()), allocator_address_reuse_valid=reusable,
        exact_copy_admission_crossing_valid=non_reuse, monitor_valid=monitor['monitor_valid'],
        pointer_overlap_bytes=overlap, pointer_sample_bytes=KV_BYTES,
        checks=checks, failed_checks=[k for k, v in checks.items() if not v], monitor=monitor,
        selected_next_stage_flags={'allow_flat_explicit_release': False, 'allow_leaf_explicit_release': False},
        source_manifests_verified=False, scope=SCOPE)


if __name__ == '__main__':
    raise SystemExit(main())
