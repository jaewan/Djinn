"""R9-V pinned-host cache diagnostic; one process, no model or service claim.

The private release binding is deliberately pinned to one installed Torch build.
Run only under quick_pilot.monitor: the caller owns GPU exclusivity, the unchanged
five-second census deadline, host fuses, process waiting, and final census. This
worker never converts successful body checks into successful exit/monitoring.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'quick_pilot')]
from fleet_common import seal
from monitor import emit_child_event

TORCH_VERSION = '2.8.0+cu128'
TORCH_GIT = 'a1cb3cc05d46d198467bebbb6e8fba50a325d4e7'
CUDA_BUILD = '12.8'
RELEASE_API = 'torch._C._host_emptyCache'
MODES = ('baseline_cached_exit', 'explicit_cache_release')
GEOMETRIES = ('flat80', 'kv80_leaves')
DEVICE_BYTES = 1024**2
# Actual 2.8.0 binding key is "allocation"; memory.py's "allocated" doc is a typo.
HOST_KEYS = ('allocation.current', 'allocated_bytes.current', 'segment.current',
             'reserved_bytes.current', 'num_host_alloc', 'num_host_free')
SCOPE = ('single no-model pinned allocation/reference/cache-release diagnostic; '
         'sampled contents only; leaf layout qualifies allocation geometry, not '
         'service copies, fleet serving, driver root cause, or portable API support')


def geometry(name):
    if name not in GEOMETRIES:
        raise ValueError('unsupported allocation geometry')
    leaves = 1 if name == 'flat80' else 56
    shape = [469819392] if leaves == 1 else [1, 4, 8193, 128]
    element_size = 1 if leaves == 1 else 2
    elements = math.prod(shape)
    payload = elements * element_size
    rounded = 1 << (payload - 1).bit_length()
    return dict(name=name, sessions=80, allocations_per_session=leaves,
                allocation_count=80 * leaves, shape=shape,
                dtype='torch.uint8' if leaves == 1 else 'torch.float16',
                element_size=element_size, elements_per_allocation=elements,
                payload_bytes_per_allocation=payload,
                rounded_bytes_per_allocation=rounded,
                total_payload_bytes=80 * leaves * payload,
                expected_reserved_bytes=80 * leaves * rounded)


def require_supported_torch(torch):
    """Inspect APIs only: no CUDA initialization or allocator invocation."""
    if (str(torch.__version__), torch.version.git_version, torch.version.cuda) != (
            TORCH_VERSION, TORCH_GIT, CUDA_BUILD):
        raise RuntimeError('private host release diagnostic refuses this Torch build')
    if not callable(getattr(torch._C, '_host_emptyCache', None)):
        raise RuntimeError('required private host release binding is absent')
    if not callable(getattr(torch.cuda.memory, 'host_memory_stats', None)):
        raise RuntimeError('required host allocator observations are absent')


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    def __init__(self, out, report):
        self.stream = (out / 'events.jsonl').open('x')
        self.report = report

    def mark(self, event, **values):
        stamp = time.monotonic_ns()
        anchor = int(os.environ['DJINN_MONITOR_ANCHOR_NS'])
        record = dict(values, event=event, pid=os.getpid(), monotonic_ns=stamp,
                      t=stamp / 1e9, elapsed_s=(stamp - anchor) / 1e9)
        self.report['events'].append(record)
        self.stream.write(json.dumps(record, allow_nan=False) + '\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())
        # Keep shared records small: full observations live in the raw capture.
        emit_child_event(event, local_monotonic_ns=stamp, **values)
        return stamp

    def close(self):
        self.stream.close()


def observe_memory(torch):
    started = time.monotonic_ns()
    host = dict(torch.cuda.memory.host_memory_stats())
    free, total = torch.cuda.mem_get_info()
    device = dict(allocated=torch.cuda.memory_allocated(),
                  reserved=torch.cuda.memory_reserved(),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),
                  free=int(free), total=int(total))
    return dict(started_monotonic_ns=started, monotonic_ns=time.monotonic_ns(),
                host=host, device=device)


def observe_allocation(tensor, index, spec):
    """Only primitive observations escape; no storage/view retains an image."""
    elements = tensor.numel()
    offsets = [0, elements // 2, elements - 1]
    flat = tensor.view(-1)
    return dict(index=index, session=index // spec['allocations_per_session'],
                leaf=index % spec['allocations_per_session'],
                shape=list(tensor.shape), dtype=str(tensor.dtype), device=str(tensor.device),
                numel=elements, element_size=tensor.element_size(),
                nbytes=elements * tensor.element_size(), data_ptr=tensor.data_ptr(),
                storage_data_ptr=tensor.untyped_storage().data_ptr(),
                storage_nbytes=tensor.untyped_storage().nbytes(), is_pinned=tensor.is_pinned(),
                fill_value=index % 127, sample_offsets=offsets,
                samples=[flat[offset].item() for offset in offsets])


def _integer(value):
    return type(value) is int and value >= 0


def allocation_checks(rows, spec):
    count = spec['allocation_count']
    checks = dict(allocation_count=len(rows) == count,
                  allocation_index_coverage=[r.get('index') for r in rows] == list(range(count)))
    expected = dict(shape=spec['shape'], dtype=spec['dtype'], device='cpu',
                    numel=spec['elements_per_allocation'], element_size=spec['element_size'],
                    nbytes=spec['payload_bytes_per_allocation'],
                    storage_nbytes=spec['payload_bytes_per_allocation'])
    checks['allocation_geometry_and_storage'] = all(
        all(row.get(k) == v for k, v in expected.items()) and
        row.get('session') == i // spec['allocations_per_session'] and
        row.get('leaf') == i % spec['allocations_per_session'] for i, row in enumerate(rows))
    pointers = [row.get('data_ptr') for row in rows]
    checks['allocation_identities'] = (all(_integer(p) and p > 0 for p in pointers) and
        len(set(pointers)) == len(pointers) and
        all(row.get('storage_data_ptr') == row.get('data_ptr') for row in rows))
    checks['all_pinned'] = all(row.get('is_pinned') is True for row in rows)
    offsets = [0, spec['elements_per_allocation'] // 2, spec['elements_per_allocation'] - 1]
    checks['sampled_contents'] = all(row.get('fill_value') == i % 127 and
        row.get('sample_offsets') == offsets and isinstance(row.get('samples'), list) and
        len(row['samples']) == 3 and
        all(type(v) in (int, float) and math.isfinite(v) and v == i % 127 for v in row['samples'])
        for i, row in enumerate(rows))
    return checks


def body_checks(report):
    """Small acquisition guard; the independent audit reopens the raw evidence."""
    checks = dict(known_mode=report.get('mode') in MODES)
    try:
        spec = geometry(report['geometry']['name'])
        checks['exact_geometry'] = report['geometry'] == spec
        checks.update(allocation_checks(report.get('allocations', []), spec))
        phases = ('baseline', 'allocated', 'after_del', 'after_release')
        snapshots = [report.get('snapshots', {}).get(phase, {}) for phase in phases]
        hosts = [s.get('host', {}) for s in snapshots]
        checks['host_observations_known'] = all(
            all(_integer(h.get(k)) for k in HOST_KEYS) for h in hosts)
        stamps = [s.get('monotonic_ns') for s in snapshots]
        checks['snapshots_ordered'] = (all(_integer(t) and t > 0 for t in stamps) and
            all(a < b for a, b in zip(stamps, stamps[1:])))
        checks['device_reference_lifetime'] = [s.get('device', {}).get('allocated')
            for s in snapshots] == [DEVICE_BYTES, DEVICE_BYTES, 0, 0]
        if not checks['host_observations_known']:
            return checks
        baseline, allocated, after_del, after_release = hosts
        count, reserved = spec['allocation_count'], spec['expected_reserved_bytes']
        currents = HOST_KEYS[:4]
        checks['fresh_host_cache'] = all(baseline[k] == 0 for k in currents)
        checks['host_counter_accounting'] = all(
            h['num_host_alloc'] - h['num_host_free'] == h['segment.current'] for h in hosts)

        def matches(host, active, segments, freed):
            values = (active * count, active * reserved, segments * count, segments * reserved,
                      count, freed * count)
            return all(host[k] - baseline[k] == v for k, v in zip(HOST_KEYS, values))

        checks['allocated_rounded_footprint'] = matches(allocated, 1, 1, 0)
        checks['references_released_but_cached'] = matches(after_del, 0, 1, 0)
        flush = report.get('flush', {})
        enabled = report.get('mode') == 'explicit_cache_release'
        checks['selected_release_path'] = (flush.get('api') == RELEASE_API and
            all(flush.get(k) is enabled for k in ('requested', 'called', 'returned')))
        if enabled:
            start, end = flush.get('start_ns'), flush.get('end_ns')
            checks['release_bracket'] = (all(_integer(t) for t in (start, end)) and
                checks['snapshots_ordered'] and stamps[2] < start <= end < stamps[3])
            checks['selected_final_host_state'] = matches(after_release, 0, 0, 1)
        else:
            checks['release_bracket'] = flush.get('start_ns') is None and flush.get('end_ns') is None
            checks['selected_final_host_state'] = matches(after_release, 0, 1, 0)
    except (KeyError, TypeError, ValueError):
        checks['raw_structure_valid'] = False
    return checks


def acquire(torch, out, report, journal):
    spec = report['geometry']
    torch.set_num_threads(1)
    journal.mark('cuda_context_begin')
    device = torch.ones(DEVICE_BYTES, dtype=torch.uint8, device='cuda')
    torch.cuda.synchronize()
    report['device_allocation'] = dict(numel=device.numel(), nbytes=device.numel() * device.element_size(),
        dtype=str(device.dtype), device=str(device.device), data_ptr=device.data_ptr())
    write_json(out / 'device_allocation.json', report['device_allocation'])

    def snapshot(phase):
        journal.mark('snapshot_begin', phase=phase)
        observed = observe_memory(torch)
        report['snapshots'][phase] = observed
        write_json(out / 'snapshots' / (phase + '.json'), observed)
        journal.mark('snapshot_complete', phase=phase)
        if not all(_integer(observed['host'].get(k)) for k in HOST_KEYS):
            raise RuntimeError('host allocator census is missing or malformed: ' + phase)
        return observed

    baseline = snapshot('baseline')['host']
    if any(baseline[k] != 0 for k in HOST_KEYS[:4]):
        raise RuntimeError('fresh process has unexpected existing host allocations/cache')
    journal.mark('allocation_begin', geometry=spec['name'], count=spec['allocation_count'],
                 payload_bytes=spec['total_payload_bytes'], rounded_bytes=spec['expected_reserved_bytes'])
    images = []
    dtype = torch.uint8 if spec['element_size'] == 1 else torch.float16
    # No loop-local tensor or storage survives del images. All captured rows are primitives.
    with (out / 'allocations.jsonl').open('x') as stream:
        for index in range(spec['allocation_count']):
            images.append(torch.empty(spec['shape'], dtype=dtype, device='cpu', pin_memory=True))
            images[-1].fill_(index % 127)
            row = observe_allocation(images[-1], index, spec)
            report['allocations'].append(row)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            cadence = 10 if spec['name'] == 'flat80' else 56
            if (index + 1) % cadence == 0:
                stream.flush()
                os.fsync(stream.fileno())
                journal.mark('allocation_progress', allocations=index + 1)
    journal.mark('allocation_complete', count=len(images))
    snapshot('allocated')
    if not all(allocation_checks(report['allocations'], spec).values()):
        raise RuntimeError('allocation geometry, identity, pinning, or sampled contents mismatch')
    journal.mark('references_release_begin')
    del images, device
    gc.collect()
    torch.cuda.synchronize()
    snapshot('after_del')
    journal.mark('references_release_complete')

    # Check the pre-intervention host evidence before attempting any release.
    temporary = dict(report, snapshots=dict(report['snapshots'], after_release=report['snapshots']['after_del']))
    required = ('host_observations_known', 'fresh_host_cache', 'host_counter_accounting',
                'allocated_rounded_footprint', 'references_released_but_cached')
    pre_checks = body_checks(temporary)
    if not all(pre_checks.get(k) is True for k in required):
        raise RuntimeError('host allocation/reference/cache state does not match the selected experiment')
    if report['mode'] == 'explicit_cache_release':
        report['flush']['start_ns'] = journal.mark('host_cache_release_begin', api=RELEASE_API)
        report['flush']['called'] = True
        torch._C._host_emptyCache()
        report['flush']['returned'] = True
        report['flush']['end_ns'] = journal.mark('host_cache_release_end', api=RELEASE_API)
    else:
        journal.mark('host_cache_release_skipped', api=RELEASE_API)
    snapshot('after_release')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--geometry', required=True, choices=GEOMETRIES)
    args = parser.parse_args(argv)
    anchor = int(os.environ['DJINN_MONITOR_ANCHOR_NS'])
    if anchor <= 0 or anchor > time.monotonic_ns() or not Path(os.environ['DJINN_MONITOR_EVENT_LOG']).is_file():
        raise RuntimeError('existing bounded monitor environment is required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'snapshots').mkdir()
    enabled = args.mode == 'explicit_cache_release'
    report = dict(schema='r9v-host-release/1', mode=args.mode, geometry=geometry(args.geometry),
        environment={}, allocations=[], snapshots={}, events=[],
        flush=dict(requested=enabled, called=False, returned=False, api=RELEASE_API, start_ns=None, end_ns=None),
        body_complete=False, body_checks_passed=False, interpreter_exit_observed_here=False, scope=SCOPE)
    write_json(out / 'input.json', dict(mode=args.mode, geometry=report['geometry'],
        device_bytes=DEVICE_BYTES, release_api=RELEASE_API, private_api_diagnostic_only=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), scope=SCOPE))
    journal = Journal(out, report)
    try:
        journal.mark('worker_body_begin', mode=args.mode, geometry=args.geometry)
        import torch
        require_supported_torch(torch)
        if torch.cuda.is_initialized():
            raise RuntimeError('diagnostic requires a fresh CUDA-uninitialized worker')
        report['environment'] = dict(torch=str(torch.__version__), torch_git=torch.version.git_version,
            cuda_build=torch.version.cuda, cuda_initialized_before=False,
            private_release_api=RELEASE_API, private_release_callable=True,
            allocator_environment={k: os.environ.get(k) for k in
                ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'CUDA_VISIBLE_DEVICES')})
        write_json(out / 'environment.json', report['environment'])
        acquire(torch, out, report, journal)
        report['checks'] = body_checks(report)
        report['body_checks_passed'] = all(report['checks'].values())
        if not report['body_checks_passed']:
            raise RuntimeError('completed observations fail body checks')
        report['body_complete'] = True
        journal.mark('worker_body_complete', body_checks_passed=True)
    except Exception as exc:
        report['failure'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        report['checks'] = body_checks(report)
        journal.mark('worker_body_failed', error_type=type(exc).__name__, error=str(exc))
        write_json(out / 'failure.json', report['failure'])
    finally:
        write_json(out / 'result.json', report)
        journal.close()
        seal(out)
        emit_child_event('worker_capture_sealed', capture=str(out), body_complete=report['body_complete'],
                         body_checks_passed=report['body_checks_passed'])
    return 0 if report['body_complete'] and report['body_checks_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
