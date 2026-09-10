"""Independent bounded reduction of the prospective B/S/M/P CPU screen.

This module imports neither the acquisition harness nor its fixture helpers.
Full-output checks reconstruct every FP32 bit using NumPy int64 chunks. The
screen is separate from capture acceptance and never authorizes adoption.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import sysconfig
import time
import traceback


MODULE_PATH = 'OSDI_Evaluation/resubmission_replay/h100_delivery_followup/audit.py'
REPO = Path(__file__).resolve().parents[3]
SCHEMA = 'h100-delivery-followup-cpu-probe/1'
SHAPE = (1, 2048, 32000)
TENSOR_BYTES = math.prod(SHAPE) * 4
CHUNK_ELEMENTS = 1024**2
VARIANTS = ('B', 'S', 'M', 'P')
TIE_PRIORITY = ('M', 'S', 'P')
POLICIES = {
    'B': (1024**2, 1024**2, 256 * 1024),
    'S': (64 * 1024, 64 * 1024, 16 * 1024),
    'M': (256 * 1024, 256 * 1024, 64 * 1024),
    'P': (1024**2, 1024**2, 256 * 1024),
}
EPISODES = tuple(
    [{'name': f'warmup_{variant}', 'variant': variant, 'warmup': True} for variant in VARIANTS]
    + [{'name': f'observed_{index}_{variant}', 'variant': variant, 'warmup': False}
       for index, variant in enumerate(('B', 'S', 'M', 'P', 'P', 'M', 'S', 'B'), 1)]
)
HEX40 = re.compile(r'[0-9a-f]{40}')
HEX64 = re.compile(r'[0-9a-f]{64}')


class Refusal(ValueError):
    """Saved evidence does not meet a prospectively fixed requirement."""


def require(value, message):
    if not value:
        raise Refusal(message)


def pairs(rows):
    result = {}
    for key, value in rows:
        require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def invalid_constant(value):
    raise Refusal('nonfinite JSON constant: ' + value)


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid_constant)


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            result.update(chunk)
    return result.hexdigest()


def contained(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and '..' not in relative.parts and relative.parts,
            'capture-relative contained path required')
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()), 'capture path escapes root')
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        require(not cursor.is_symlink(), 'symlink in sealed path')
    return path


def finite(value, label, *, nonnegative=False):
    require(type(value) in (int, float) and math.isfinite(value), label + ': finite number required')
    require(not nonnegative or value >= 0, label + ': nonnegative value required')
    return value


def equal_time(actual, expected, label, tolerance=1e-6):
    finite(actual, label)
    require(abs(actual - expected) <= tolerance, f'{label}: timing/counter differs ({actual}, {expected})')


def summarize(values):
    values = list(values)
    require(bool(values), 'nonempty observations required')
    for value in values:
        finite(value, 'observation')
    return {'count': len(values), 'mean': statistics.mean(values),
            'min': min(values), 'max': max(values), 'sum': sum(values)}


def verify_manifest(root):
    manifest = read_json(root / 'manifest.json')
    require(manifest.get('schema') == 'r9-capture-manifest/1', 'capture seal schema differs')
    entries = manifest['files']
    require(type(entries) is list and entries, 'nonempty capture seal required')
    names = []
    for entry in entries:
        require(set(entry) == {'file', 'bytes', 'sha256'} and HEX64.fullmatch(entry['sha256']),
                'capture seal entry differs')
        path = contained(root, entry['file'])
        require(path.is_file() and type(entry['bytes']) is int and entry['bytes'] >= 0,
                'regular sealed file and size required')
        require(path.stat().st_size == entry['bytes'], 'sealed size differs: ' + entry['file'])
        require(digest(path) == entry['sha256'], 'sealed contents differ: ' + entry['file'])
        names.append(entry['file'])
    require(len(set(names)) == len(names), 'duplicate manifest file')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    require(actual == set(names) | {'manifest.json'}, 'capture file inventory differs from seal')
    return {'manifest_sha256': digest(root / 'manifest.json'), 'files': entries,
            'file_count': len(entries), 'bytes': sum(entry['bytes'] for entry in entries)}


def verify_source(root, config, report, expected_head):
    require(HEX40.fullmatch(expected_head), 'full expected Git commit required')
    identity = config['source']
    require(set(identity) == {'head', 'clean', 'status', 'asyncio_implementation'}
            and identity['head'] == expected_head and identity['clean'] is True and identity['status'] == [],
            'explicit clean source identity differs')
    require(config['source'] == report['source'] == report['final_source'] == identity,
            'clean initial/final source identity differs from expected commit')
    require(report['source_unchanged'] is True, 'capture reports source change')
    implementations = identity['asyncio_implementation']
    require(type(implementations) is list and len(implementations) == 2
            and {row['module'] for row in implementations} == {'asyncio.selector_events', 'asyncio.streams'},
            'recorded asyncio implementation inventory differs')
    for row in implementations:
        expected = Path(sysconfig.get_paths()['stdlib']) / 'asyncio' / (row['module'].split('.')[-1] + '.py')
        require(Path(row['file']).resolve() == expected.resolve() and HEX64.fullmatch(row['sha256'])
                and digest(expected) == row['sha256'], 'recorded asyncio implementation changed')
    packet = read_json(root / 'source_manifest.json')
    require(packet['source'] == identity and type(packet['files']) is list and packet['files'],
            'captured source manifest identity/inventory differs')
    files, originals, repos = set(), set(), set()
    verified = []
    for entry in packet['files']:
        name, original = Path(entry['file']), Path(entry['original'])
        require(not name.is_absolute() and '..' not in name.parts and original.is_absolute(),
                'source manifest paths invalid')
        require(name.as_posix() not in files and str(original) not in originals, 'duplicate source identity')
        require(tuple(original.parts[-len(name.parts):]) == name.parts, 'source original/copy path differs')
        repo = original.parents[len(name.parts) - 1]
        repos.add(repo)
        copied = contained(root, Path('executed_source') / name)
        actual = digest(copied)
        require(actual == entry['sha256'], 'source snapshot hash differs: ' + str(name))
        committed = subprocess.run(['git', '-C', str(repo), 'show', expected_head + ':' + name.as_posix()],
                                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        require(hashlib.sha256(committed).hexdigest() == actual, 'snapshot differs from Git object: ' + str(name))
        files.add(name.as_posix())
        originals.add(str(original))
        verified.append({'file': name.as_posix(), 'sha256': actual, 'matches_git_object': True})
    require(len(repos) == 1, 'source manifest uses differing repositories')
    require(MODULE_PATH in files, 'independent reader missing from prospective snapshot')
    our = next(entry for entry in verified if entry['file'] == MODULE_PATH)
    require(digest(Path(__file__)) == our['sha256'], 'executing reader differs from captured expected commit')
    return {'expected_head': expected_head, 'files': verified, 'repository': str(next(iter(repos))),
            'asyncio_implementation': implementations,
            'basis': 'Declared source names matched to explicit Git objects; no mutable live source roster.'}


def check_resources(row, pid, label):
    before, after, delta = row['resources_before'], row['resources_after'], row['resource_delta']
    require(before['pid'] == after['pid'] == pid, label + ': process identity changed')
    keys = ('minor_faults', 'major_faults', 'user_seconds', 'system_seconds', 'rss_bytes')
    for key in keys:
        equal_time(delta[key], after[key] - before[key], label + ': ' + key, 1e-8)
    optional = ('voluntary_context_switches', 'involuntary_context_switches')
    for key in optional:
        if key in before or key in after or key in delta:
            equal_time(delta[key], after[key] - before[key], label + ': ' + key, 1e-8)
    for snapshot in (before, after):
        require(snapshot['rss_bytes'] <= 4 * 1024**3 and snapshot['lifetime_peak_rss_bytes'] <= 4 * 1024**3,
                label + ': RSS bound violated')


def check_census(before, after, excluded, label):
    elapsed = after['at'] - before['at']
    require(elapsed > 0, label + ': positive CPU census interval required')
    threshold = max(0.02, elapsed * 0.05)
    observed, new = [], 0
    for pid, current in after['processes'].items():
        if int(pid) in excluded:
            continue
        previous = before['processes'].get(pid)
        if previous is not None and previous['created'] == current['created']:
            delta = current['cpu_seconds'] - previous['cpu_seconds']
        else:
            # Conservatively charge the entire observed lifetime CPU for newly
            # seen/reused PIDs, instead of guessing an unrecorded wall clock.
            delta = current['cpu_seconds']
            new += 1
        if delta > 0:
            observed.append({'pid': current['pid'], 'name': current['name'],
                             'cpu_seconds': delta, 'one_cpu_fraction': delta / elapsed})
        require(delta < threshold, label + ': unexpected process exceeds declared CPU threshold')
    return {'elapsed_seconds': elapsed, 'threshold_cpu_seconds': threshold,
            'positive_deltas': observed, 'new_or_reused_conservatively_charged': new,
            'disappeared_pids_not_quantifiable': len(set(before['processes']) - set(after['processes']))}


def geometry(row, shape, label):
    require(row['shape'] == list(shape) and row['dtype'] == 'torch.float32'
            and row['device'] == 'cpu' and row['bytes'] == math.prod(shape) * 4,
            label + ': complete FP32 CPU geometry differs')
    require(type(row['storage_pointer']) is int and row['storage_pointer'] > 0,
            label + ': positive storage pointer required')


def check_lifetime(client, validation, shape=SHAPE):
    require(len(client['rows']) == len(validation['outputs']) == 5, 'five live results required')
    require(client['five_outputs_live_after_close'] is True and client['timing_finished_before_persistence'] is True,
            'complete output close/persistence boundary missing')
    pointers = []
    previous_end = client['started_ns']
    for index, (row, saved) in enumerate(zip(client['rows'], validation['outputs'], strict=True)):
        geometry(row['geometry'], shape, 'client result')
        geometry(saved, shape, 'persisted result')
        require(row['geometry'] == {key: saved[key] for key in row['geometry']},
                'result geometry/storage changed before persistence')
        require(saved['file'] == f'client_output_{index}.pt', 'output file order differs')
        require(previous_end <= row['started_ns'] < row['ended_ns'], 'client calls overlap/reorder')
        previous_end = row['ended_ns']
        pointers.append(saved['storage_pointer'])
    size = math.prod(shape) * 4
    require(len(set(pointers)) == 5 and all(abs(a - b) >= size
            for index, a in enumerate(pointers) for b in pointers[index + 1:]),
            'five retained outputs overlap storage')
    require(client['storage_pointers_before_close'] == client['storage_pointers_after_close'] == pointers,
            'explicit before/after close pointer records differ')
    close = client['close']
    require(previous_end <= close['started_ns'] < close['ended_ns'] <= client['ended_ns'],
            'separate close does not follow all five results')
    require(validation['persistence_finished_ns'] > client['ended_ns'], 'persistence completion precedes close')
    for key in ('complete_values_equal', 'complete_bitwise_values_equal', 'independent_storage', 'mutation_probe_restored'):
        require(validation[key] is True, 'capture validation refused: ' + key)
    require(validation['complete_values_compared'] == 5 * math.prod(shape), 'recorded full comparison count differs')
    return pointers


def expected_policy(variant):
    chunk, high, low = POLICIES[variant]
    return {'chunk_bytes': chunk, 'high_bytes': high, 'low_bytes': low, 'page_touch': variant == 'P',
            'max_queue_bytes': high + chunk + 9, 'max_writes': 16384, 'page_touch_stride_bytes': 4096}


def check_policy(policy, variant, role):
    require(policy['variant'] == variant and policy['role'] == role
            and policy['configured'] == expected_policy(variant)
            and policy['restored'] is True and policy['foreign_change'] is False,
            'variant policy differs or was not restored')
    if role == 'sender':
        require(policy['original'] == dict(zip(
            ('RESPONSE_CHUNK_BYTES', 'RESPONSE_WRITE_HIGH_WATER', 'RESPONSE_WRITE_LOW_WATER', 'RESPONSE_MAX_QUEUED_BYTES'),
            (1024**2, 1024**2, 256 * 1024, 2 * 1024**2 + 9))), 'sender original policy differs')


def check_interval(row, label):
    require(type(row['started_ns']) is int and type(row['ended_ns']) is int
            and row['started_ns'] <= row['ended_ns'], label + ': invalid interval')
    equal_time(row['wall_ms'], (row['ended_ns'] - row['started_ns']) / 1e6, label + ': interval timer')
    before, after, delta = row['resources_before'], row['resources_after'], row['resource_delta']
    keys = {'user_seconds', 'system_seconds', 'minor_faults', 'major_faults',
            'voluntary_context_switches', 'involuntary_context_switches'}
    require(set(before) == set(after) == set(delta) == keys, label + ': process counter fields differ')
    for key in keys:
        equal_time(delta[key], after[key] - before[key], label + ': ' + key, 1e-8)
        finite(delta[key], label + ': ' + key, nonnegative=True)


def check_phases(row, variant, *, closing=False):
    require(row['variant'] == variant, 'client variant changed')
    request = row['request_usage']
    check_interval(request, 'outer request')
    require(request['started_ns'] <= row['started_ns'] < row['ended_ns'] <= request['ended_ns'],
            'outer request does not contain production request')
    phases = row['phase_observations']
    require(set(phases) == {'allocation', 'prefault', 'payload_receive'}, 'client phase inventory differs')
    if closing:
        require(all(value is None for value in phases.values())
                and row['page_touch_ms'] == row['page_touch_writes'] == 0, 'close unexpectedly allocates/touches tensor')
        return
    allocation, touched, received = (phases[key] for key in ('allocation', 'prefault', 'payload_receive'))
    require(type(allocation) is dict and type(received) is dict, 'full allocation and payload receive observations required')
    check_interval(allocation, 'final allocation')
    check_interval(received, 'payload receive')
    require(row['started_ns'] <= allocation['started_ns'] <= allocation['ended_ns']
            <= received['started_ns'] <= received['ended_ns'] <= row['ended_ns'],
            'allocation/receive not contained and ordered within production request')
    require(allocation['payload_bytes'] == received['payload_bytes'] == TENSOR_BYTES,
            'phase payload differs from full endpoint')
    require(allocation['wall_ms'] <= row['partition_ms']['final_tensor_allocation'] + 1e-5
            and received['wall_ms'] <= row['partition_ms']['tensor_receive'] + 1e-5,
            'nested phase extends beyond owning production partition')
    address_mod = row['geometry']['storage_pointer'] % 4096
    pages = (address_mod + TENSOR_BYTES + 4095) // 4096
    require(allocation['storage_address_mod_page'] == address_mod
            and allocation['intersected_os_pages'] == pages and allocation['os_page_size_bytes'] == 4096
            and allocation['page_touch_stride_bytes'] == 4096, 'allocation page geometry differs')
    if variant == 'P':
        require(type(touched) is dict, 'P missing timed page touch')
        check_interval(touched, 'page touch')
        require(allocation['started_ns'] <= touched['started_ns'] <= touched['ended_ns'] <= allocation['ended_ns'],
                'page touch escaped timed allocation')
        writes = (TENSOR_BYTES - 1) // 4096 + 1 + int((TENSOR_BYTES - 1) % 4096 != 0)
        require(touched['payload_bytes'] == TENSOR_BYTES and touched['logical_touch_writes'] == writes
                and touched['intersected_os_pages'] == pages and touched['storage_address_mod_page'] == address_mod
                and touched['page_touch_stride_bytes'] == touched['os_page_size_bytes'] == 4096
                and touched['last_payload_byte_touched'] is True
                and row['page_touch_writes'] == allocation['logical_touch_writes'] == writes,
                'P does not record complete bounded page touching')
        equal_time(row['page_touch_ms'], touched['wall_ms'], 'page-touch nested timer')
    else:
        require(touched is None and row['page_touch_ms'] == row['page_touch_writes']
                == allocation['logical_touch_writes'] == 0, 'non-P variant touched pages')


def check_transport(row, variant):
    transport = row['transport']
    require(transport['variant'] == variant and transport['policy'] == expected_policy(variant)
            and transport['transport_class'] == 'asyncio.selector_events._SelectorSocketTransport',
            'sender variant/observed implementation differs')
    require(transport['max_writes'] == 16384 and transport['max_drains'] == 16386
            and 1 <= transport['writes'] <= transport['max_writes']
            and transport['drains'] == transport['writes'] + 2 <= transport['max_drains'],
            'bounded write/drain schedule differs')
    for key in ('logical_transport_appended_bytes', 'direct_attempt_accepted_bytes',
                'write_wall_ns', 'write_process_cpu_ns', 'drain_wall_ns', 'drain_process_cpu_ns'):
        require(type(transport[key]) is int and transport[key] >= 0, 'invalid sender aggregate counter')
    require(transport['logical_transport_appended_bytes'] + transport['direct_attempt_accepted_bytes']
            == transport['bytes'], 'logical buffer/direct byte partition differs')
    require(transport['write_wall_ns'] + transport['drain_wall_ns'] <= row['bounded_send_ms'] * 1e6 + 1,
            'disjoint write/drain aggregate exceeds send interval')


def paired_screen(episodes):
    """Exactly 5% using integer clock differences, paired prospectively."""
    require([row['name'] for row in episodes] == [row['name'] for row in EPISODES],
            'screen requires the complete prospective episode order')
    measured = [row for row in episodes if not row['warmup']]
    require([row['variant'] for row in measured] == ['B', 'S', 'M', 'P', 'P', 'M', 'S', 'B'],
            'screen variant order differs')
    baselines = (measured[0], measured[-1])
    candidates = []
    for variant in ('S', 'M', 'P'):
        cases = [row for row in measured if row['variant'] == variant]
        require(len(cases) == 2, 'exactly two observations per candidate required')
        comparisons = []
        for case, baseline in zip(cases, baselines, strict=True):
            ns, baseline_ns = case['client_episode_ns'], baseline['client_episode_ns']
            require(type(ns) is int and type(baseline_ns) is int and ns > 0 and baseline_ns > 0,
                    'positive integer episode clocks required')
            comparisons.append({'candidate_episode': case['name'], 'baseline_episode': baseline['name'],
                'candidate_ns': ns, 'baseline_ns': baseline_ns,
                'improvement_fraction': 1 - ns / baseline_ns,
                'at_least_five_percent': ns * 20 <= baseline_ns * 19})
        candidates.append({'variant': variant, 'paired_comparisons': comparisons,
            'paired_threshold_passed': all(row['at_least_five_percent'] for row in comparisons),
            'mean_episode_ms': sum(row['client_episode_ns'] for row in cases) / 2e6,
            'sum_episode_ns': sum(row['client_episode_ns'] for row in cases)})
    qualifiers = [row for row in candidates if row['paired_threshold_passed']]
    winner = min(qualifiers, key=lambda row: (row['sum_episode_ns'], TIE_PRIORITY.index(row['variant']))) if qualifiers else None
    return {'threshold_fraction': 0.05, 'threshold_comparison': 'candidate_ns * 20 <= paired_baseline_ns * 19',
        'paired_baselines': [row['name'] for row in baselines], 'candidates': candidates,
        'exact_mean_tie_priority': list(TIE_PRIORITY), 'winner': winner['variant'] if winner else None,
        'screen_qualified': bool(winner), 'production_adoption_authorized': False,
        'qualification_scope': 'CPU mechanism screen only; implementation explanation and fresh H100 gates remain required.'}


def check_records(root, config, report, workers, environment):
    require(config['schema'] == SCHEMA and config['full_size'] is True, 'full-size screen schema required')
    require(config['shape'] == list(SHAPE) and config['dtype'] == 'torch.float32'
            and config['tensor_bytes'] == TENSOR_BYTES, 'prospective full geometry differs')
    require(config['episodes'] == list(EPISODES), 'prospective episode plan differs')
    require(config['variant_descriptions'] == {variant: {
        'algorithm': 'production segments + bounded writer + final owning receipt', **expected_policy(variant)}
        for variant in VARIANTS}, 'prospective variant descriptions differ')
    require(config['responses_per_episode'] == 5 and config['planned_full_output_files'] == 60
            and config['planned_raw_tensor_bytes'] == 60 * TENSOR_BYTES, 'complete output count/bytes differs')
    require(config['real_model_execution'] is False and config['receipts_enabled'] is False
            and config['separate_sender_client_processes'] is True
            and config['same_persistent_process_pair_across_warmups_and_measurements'] is True,
            'CPU-only independent persistent worker/receipt contract differs')
    require(report['completed'] is True and report['failure'] is None and len(report['episodes']) == 12,
            'capture did not complete all episodes')
    require(report['measurement_order'] == ['B', 'S', 'M', 'P', 'P', 'M', 'S', 'B'], 'reported order differs')
    require(environment['worker_environment'] == {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, 'recorded worker environment differs')
    pids = {}
    for role in ('sender', 'client'):
        ready = workers[role]['worker']
        require(ready['cuda_initialized'] is False and ready['math_threads'] == ready['interop_threads'] == 1,
                'worker CUDA/thread readiness differs')
        require(ready['torch'] == '2.8.0+cu128' and ready['python'] == environment['python'], 'worker toolchain differs')
        require(ready['rss_observed_limit_bytes'] == 4 * 1024**3, 'worker RSS bound differs')
        pids[role] = ready['resources']['pid']
    require(pids['sender'] != pids['client'], 'sender/client are not separate processes')
    initial = config['initial_resources']
    require(initial['ram_available_bytes'] >= initial['ram_required_bytes']
            and initial['disk_free_bytes'] >= initial['disk_required_bytes'], 'initial resource admission failed')
    episodes, censuses, outputs = [], [], []
    previous_persist, previous_excluded = 0, None
    for planned, repeated in zip(EPISODES, report['episodes'], strict=True):
        name, variant = planned['name'], planned['variant']
        epdir = root / name
        client, sender, validation, preflight, interval = (read_json(epdir / filename) for filename in
            ('client_timed.json', 'sender_timed.json', 'validation.json', 'preflight.json', 'interval_cpu.json'))
        require(repeated['episode'] == planned and repeated['client'] == client and repeated['sender'] == sender
                and repeated['validation'] == validation, name + ': duplicate records differ')
        require(client['episode'] == sender['episode'] == validation['episode'] == name, name + ': episode names differ')
        require(len(sender['rows']) == 5, name + ': sender count differs')
        check_policy(client['variant_policy'], variant, 'client')
        check_policy(sender['variant_policy'], variant, 'sender')
        require(client['started_ns'] > previous_persist, name + ': timing overlaps previous persistence')
        pointers = check_lifetime(client, validation)
        check_resources(client, pids['client'], name + ': client episode')
        equal_time(client['episode_client_ms'], (client['ended_ns'] - client['started_ns']) / 1e6, name + ': episode timer')
        chunk, high, low = POLICIES[variant]
        previous_sender_end = 0
        for index, (cr, sr) in enumerate(zip(client['rows'], sender['rows'], strict=True)):
            label = f'{name}/{index}'
            require(sr['index'] == index and sr['close'] is False, label + ': sender sequence differs')
            require(previous_sender_end <= sr['started_ns'] < sr['ended_ns'], label + ': sender calls overlap')
            require(cr['started_ns'] <= sr['started_ns'] < cr['ended_ns'], label + ': sender/client alignment differs')
            previous_sender_end = sr['ended_ns']
            require(cr['body_bytes'] == sr['body_bytes'] == TENSOR_BYTES + 131, label + ': body size differs')
            equal_time(cr['client_total_ms'], (cr['ended_ns'] - cr['started_ns']) / 1e6, label + ': client timer')
            equal_time(sum(cr['partition_ms'].values()), cr['client_total_ms'], label + ': client disjoint partition sum')
            require(all(finite(x, label, nonnegative=True) >= 0 for x in cr['partition_ms'].values()), label + ': negative partition')
            equal_time(sr['sender_total_ms'], (sr['ended_ns'] - sr['started_ns']) / 1e6, label + ': sender timer')
            equal_time(sum(sr[key] for key in ('prepare_serialize_ms', 'bounded_send_ms', 'connection_close_ms')),
                       sr['sender_total_ms'], label + ': sender disjoint partition sum')
            check_resources(cr, pids['client'], label + ': client')
            check_resources(sr, pids['sender'], label + ': sender')
            check_phases(cr, variant)
            check_transport(sr, variant)
            transport = sr['transport']
            require(transport['bytes'] == sr['body_bytes'] + 9 and transport['max_write_bytes'] <= chunk
                    and transport['peak_queue_bytes'] <= high + chunk + 9, label + ': wire/queue bound differs')
        cc, sc = client['close'], sender['close']
        require(sc['index'] == 5 and sc['close'] is True and sc['started_ns'] >= previous_sender_end,
                name + ': sender close order differs')
        require(cc['body_bytes'] == sc['body_bytes'], name + ': close body differs')
        for row, pid, total in ((cc, pids['client'], 'client_total_ms'), (sc, pids['sender'], 'sender_total_ms')):
            check_resources(row, pid, name + ': close')
            equal_time(row[total], (row['ended_ns'] - row['started_ns']) / 1e6, name + ': close timer')
        equal_time(sum(cc['partition_ms'].values()), cc['client_total_ms'], name + ': close partitions')
        check_phases(cc, variant, closing=True)
        check_transport(sc, variant)
        require(validation['persistence_finished_ns'] > max(client['ended_ns'], sc['ended_ns']),
                name + ': persistence precedes sender/client completion')
        previous_persist = validation['persistence_finished_ns']
        excluded = set(preflight['excluded_owned_and_ancestor_pids'])
        require(set(pids.values()) <= excluded and (previous_excluded is None or previous_excluded == excluded),
                name + ': exclusion identities changed')
        previous_excluded = excluded
        require(repeated['sampled_isolation_passed'] is True, name + ': isolation refusal')
        for record in (preflight, interval):
            require(record['isolation_enforced'] is True and record['unexpected_active_cpu_jobs'] == [],
                    name + ': recorded CPU interference')
        before = check_census(preflight['quiet_census_before'], preflight['quiet_census_after'], excluded, name + ': preflight')
        during = check_census(interval['before'], interval['after'], excluded, name + ': timed interval')
        require(before['elapsed_seconds'] >= .5, name + ': short quiet census')
        require(interval['before']['at'] * 1e9 <= client['started_ns']
                and interval['after']['at'] * 1e9 >= max(client['ended_ns'], sc['ended_ns']),
                name + ': census does not cover complete timing')
        resources = preflight['resources']
        require(resources['ram_available_bytes'] >= resources['ram_required_bytes']
                and resources['disk_free_bytes'] >= resources['disk_required_bytes'], name + ': resource admission failed')
        for output in validation['outputs']:
            outputs.append((Path(name) / output['file']).as_posix())
        calls = [row['client_total_ms'] for row in client['rows']]
        residual = client['episode_client_ms'] - sum(calls) - cc['client_total_ms']
        require(residual >= -1e-6, name + ': episode does not cover calls and close')
        episodes.append({**planned, 'client_episode_ns': client['ended_ns'] - client['started_ns'],
            'client_episode_ms': client['episode_client_ms'], 'client_calls_ms': calls,
            'client_close_ms': cc['client_total_ms'], 'client_between_call_overhead_ms': residual,
            'client_storage_pointers': pointers,
            'client_call_partitions_ms': {key: summarize(row['partition_ms'][key] for row in client['rows'])
                                          for key in client['rows'][0]['partition_ms']},
            'client_call_partition_values_ms': {key: [row['partition_ms'][key] for row in client['rows']]
                                                for key in client['rows'][0]['partition_ms']},
            'sender_call_partitions_ms': {key: summarize(row[key] for row in sender['rows'])
                                          for key in ('prepare_serialize_ms', 'bounded_send_ms', 'connection_close_ms')},
            'client_call_resources': [row['resource_delta'] for row in client['rows']],
            'sender_call_resources': [row['resource_delta'] for row in sender['rows']],
            'sender_transport': [row['transport'] for row in sender['rows']],
            'client_phase_observations': [row['phase_observations'] for row in client['rows']]})
        censuses.append({'episode': name, 'preflight': before, 'timed_interval': during, 'excluded_pids': sorted(excluded)})
    require(len(outputs) == len(set(outputs)) == 60 and set(outputs) == {
        p.relative_to(root).as_posix() for p in root.rglob('*.pt')}, 'complete 60-output inventory differs')
    require(report['all_owned_children_reaped'] is True and len(report['cleanup']) == 2, 'worker cleanup incomplete')
    require({row['role'] for row in report['cleanup']} == {'sender', 'client'}, 'cleanup role count differs')
    for row in report['cleanup']:
        require(row['pid'] == pids[row['role']] and row['exit_code'] == 0
                and row['terminated'] is False and row['killed'] is False
                and row['observed_peak_rss_bytes'] <= 4 * 1024**3, 'worker failed or exceeded sampled RSS')
    return episodes, censuses, outputs


def verify_tensors(root, names, fixture_sha256, *, shape=SHAPE):
    import numpy as np
    import torch
    require(not torch.cuda.is_initialized(), 'audit CUDA unexpectedly initialized')
    torch.set_num_threads(1)
    # Test callers may already have fixed this global setting.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    elements = math.prod(shape)
    independently_expected = None
    verified = []
    for index, name in enumerate(names):
        tensor = torch.load(contained(root, name), map_location='cpu', weights_only=True, mmap=True)
        require(isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == tuple(shape)
                and tensor.dtype == torch.float32 and tensor.device.type == 'cpu' and tensor.is_contiguous(),
                name + ': loaded full FP32 CPU tensor differs')
        flat = tensor.numpy().reshape(-1)
        actual_digest = hashlib.sha256()
        reference_digest = hashlib.sha256() if independently_expected is None else None
        for begin in range(0, elements, CHUNK_ELEMENTS):
            end = min(elements, begin + CHUNK_ELEMENTS)
            expected = ((np.arange(begin, end, dtype=np.int64) % np.int64(65521) - np.int64(32760))
                        .astype(np.float32) / np.float32(128))
            actual = flat[begin:end]
            require(np.array_equal(actual.view(np.uint32), expected.view(np.uint32)),
                    f'{name}: complete bitwise values differ in [{begin},{end})')
            actual_digest.update(memoryview(actual).cast('B'))
            if reference_digest is not None:
                reference_digest.update(memoryview(expected).cast('B'))
        if reference_digest is not None:
            independently_expected = reference_digest.hexdigest()
            require(independently_expected == fixture_sha256, 'independent formula differs from sender fixture hash')
        require(actual_digest.hexdigest() == independently_expected, 'full output raw identity differs')
        verified.append({'file': name, 'shape': list(shape), 'dtype': 'torch.float32', 'device': 'cpu',
            'elements_compared': elements, 'tensor_bytes': elements * 4,
            'all_bits_equal': True, 'raw_sha256': actual_digest.hexdigest()})
        del tensor, flat, actual, expected
        gc.collect()
        print(f'full tensor {index + 1}/{len(names)} validated: {name}', flush=True)
    return {'formula': 'NumPy int64 arange modulo65521 minus32760 converted toFP32 and divided byFP32 128',
        'chunk_elements': CHUNK_ELEMENTS, 'formula_raw_sha256': independently_expected,
        'files': verified, 'file_count': len(verified), 'elements_compared': elements * len(verified),
        'tensor_bytes_compared': elements * len(verified) * 4,
        'torch': torch.__version__, 'numpy': np.__version__, 'cuda_initialized': torch.cuda.is_initialized()}


def reduce_variants(episodes):
    result = {}
    for variant in VARIANTS:
        rows = [row for row in episodes if row['variant'] == variant and not row['warmup']]
        result[variant] = {
            'episodes': [row['name'] for row in rows],
            'client_episode_ms': summarize(row['client_episode_ms'] for row in rows),
            'client_call_ms': summarize(value for row in rows for value in row['client_calls_ms']),
            'client_close_ms': summarize(row['client_close_ms'] for row in rows),
            'client_call_partitions_ms': {key: summarize(
                value for row in rows for value in row['client_call_partition_values_ms'][key])
                for key in rows[0]['client_call_partitions_ms']},
            'client_call_minor_faults': summarize(counter['minor_faults'] for row in rows for counter in row['client_call_resources']),
            'sender_call_minor_faults': summarize(counter['minor_faults'] for row in rows for counter in row['sender_call_resources']),
        }
    return result


def render(result):
    if not result['accepted']:
        return '# CPU delivery screen audit refused\n\n' + result['failure']['message'] + '\n\nOriginal capture preserved. No screen winner or production adoption is accepted.\n'
    lines = ['# Independent CPU delivery screen', '',
        '**Capture accepted.** Full-output numerical, source, order, ownership, timing, resource, census and cleanup gates passed.', '',
        f"Expected source: `{result['expected_head']}`. Capture: `{result['capture']}`.", '',
        'All 60 complete FP32 CPU `[1,2048,32000]` outputs were independently compared bitwise using bounded NumPy int64 formula construction. Four warmups precede B/S/M/P/P/M/S/B observations in one persistent separate sender/client pair.', '',
        '| Variant | Episode mean [min,max], ms | Per-call mean [min,max], ms | Client minor faults/call |',
        '|---|---:|---:|---:|']
    for variant, row in result['variants'].items():
        episode, call = row['client_episode_ms'], row['client_call_ms']
        lines.append(f"| {variant} | {episode['mean']:.3f} [{episode['min']:.3f},{episode['max']:.3f}] | {call['mean']:.3f} [{call['min']:.3f},{call['max']:.3f}] | {row['client_call_minor_faults']['mean']:.1f} |")
    lines += ['', '| Candidate | First improvement vs first B | Second improvement vs final B | Both ≥5% |', '|---|---:|---:|---|']
    for row in result['screen']['candidates']:
        first, second = row['paired_comparisons']
        lines.append(f"| {row['variant']} | {100 * first['improvement_fraction']:.3f}% | {100 * second['improvement_fraction']:.3f}% | {row['paired_threshold_passed']} |")
    lines += ['', f"Screen winner: **{result['screen']['winner'] or 'none'}**. Lowest mean selects among candidates passing both pairs; exact ties use M, S, P.", '',
        'Client partitions are disjoint within a request; sender spans overlap them and are never added. Allocation includes page touching where selected; nested page-touch observations must not be counted twice. A smaller queue also changes chunk size, so this screen does not isolate either factor. Counter differences and ranges are observations, not causal attribution or confidence intervals.', '',
        'Offline liveness checks bind recorded pointers/close/persistence evidence; they cannot re-observe historical live pointers. The CPU census excludes only unexpected sampled processes above five percent of one CPU, minimum20ms, not scheduler or bandwidth interference in general. Lifetimes/RSS bounds are recorded process/census evidence, not universal memory accounting.', '',
        'Capture acceptance and screening do not authorize production adoption. A mechanism explanation, focused implementation checks and a separate prospective source-bound H100 plan are still required. No H100 speedup or statistical significance is established.', '']
    return '\n'.join(lines)


def seal(out):
    files = [{'file': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)}
             for path in sorted(out.rglob('*')) if path.is_file() and path.name != 'manifest.json']
    write_json(out / 'manifest.json', {'schema': 'r9-capture-manifest/1', 'files': files})


def run(capture, out, expected_head):
    capture, out = Path(capture).resolve(strict=True), Path(out).resolve()
    require(capture.is_dir() and not out.exists() and not out.is_relative_to(capture)
            and not out.is_relative_to(REPO), 'fresh external independent audit output required')
    require(HEX40.fullmatch(expected_head), 'full expected commit required')
    for key, value in [('CUDA_VISIBLE_DEVICES', ''), ('OMP_NUM_THREADS', '1'),
                       ('MKL_NUM_THREADS', '1'), ('OPENBLAS_NUM_THREADS', '1')]:
        require(os.environ.get(key) == value, 'audit requires hidden CUDA/one math thread: ' + key)
    require(sys.dont_write_bytecode, 'audit requires Python -B')
    out.mkdir(parents=True)
    shutil.copyfile(Path(__file__), out / 'executed_audit.py')
    started = time.monotonic()
    result = {'schema': 'h100-delivery-followup-independent-audit/1', 'accepted': False,
        'capture': str(capture), 'expected_head': expected_head, 'screen_qualified': False,
        'screen_winner': None, 'h100_validated': False, 'production_adoption_authorized': False,
        'failure': None}
    try:
        manifest = verify_manifest(capture)
        print('capture seal verified', flush=True)
        config, report, workers, environment = (read_json(capture / name) for name in
            ('configuration.json', 'report.json', 'workers.json', 'environment.json'))
        source = verify_source(capture, config, report, expected_head)
        episodes, censuses, names = check_records(capture, config, report, workers, environment)
        print('source, records, order, census and cleanup verified', flush=True)
        tensors = verify_tensors(capture, names, workers['sender']['fixture_sha256'])
        screen = paired_screen(episodes)
        result.update(accepted=True, manifest_verification=manifest, source_verification=source,
            episodes=episodes, cpu_census_verification=censuses, tensor_validation=tensors,
            variants=reduce_variants(episodes), screen=screen, screen_qualified=screen['screen_qualified'],
            screen_winner=screen['winner'], capture_cleanup=report['cleanup'])
    except BaseException as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
        (out / 'failure.txt').write_text(traceback.format_exc())
    result['audit_execution'] = {'command': [sys.executable, '-B', '-m', MODULE_PATH.removesuffix('.py').replace('/', '.'),
        '--capture', str(capture), '--out', str(out), '--expected-head', expected_head],
        'python': sys.version, 'script_sha256': digest(Path(__file__)), 'elapsed_seconds': time.monotonic() - started,
        'lifetime_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'environment': {key: os.environ.get(key) for key in
            ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}}
    write_json(out / 'reduction.json', result)
    (out / 'REPORT.md').write_text(render(result))
    seal(out)
    print(json.dumps({'accepted': result['accepted'], 'screen_qualified': result['screen_qualified'],
                      'screen_winner': result['screen_winner'], 'out': str(out)}), flush=True)
    return 0 if result['accepted'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--expected-head', required=True)
    args = parser.parse_args(argv)
    return run(args.capture, args.out, args.expected_head)


if __name__ == '__main__':
    raise SystemExit(main())
