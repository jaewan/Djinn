"""Summarize acquisition telemetry without filtering latency observations."""
import argparse
import json
import math
from pathlib import Path
from evidence import snapshot, seal, verify, digest, write_json

OPERATIONS = {'donor', 'capture', 'B', 'identity', 'donor_all_channels', 'donor_first_half_channels'}


def observed_gpu_memory(rows, *, nn, samples=(), ceiling_bytes=40*1024**3):
    """Do not mistake the last request's resettable peak for an episode peak."""
    final_peaks = [r['resources']['cuda_peak_allocated'] for r in rows]
    operation_peaks = []
    if not nn:
        for r in rows:
            if set(r['execution']) != OPERATIONS:
                raise ValueError('incomplete operation memory coverage')
            operation_peaks.extend(e['cuda_peak_allocated'] for e in r['execution'].values())
    sampled = [s['cuda_allocated'] for s in samples]
    cumulative = [r['resources']['cumulative_peak_allocated'] for r in rows
                  if 'cumulative_peak_allocated' in r['resources']]
    if cumulative and len(cumulative) != len(rows):
        raise ValueError('partial cumulative memory coverage')
    if cumulative and any(r['resources'].get('coverage') !=
            'installed-before-worker-construction; PyTorch device-0 allocator' for r in rows):
        raise ValueError('unqualified cumulative observer coverage')
    values = final_peaks + operation_peaks + sampled + cumulative
    if not final_peaks or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('invalid GPU memory observation')
    return {'last_request_or_cumulative_peak_bytes': max(final_peaks),
        'all_operation_peak_bytes': max(operation_peaks) if operation_peaks else None,
        'sampled_live_max_bytes': max(sampled) if sampled else None,
        'reset_aware_cumulative_peak_bytes': max(cumulative) if cumulative else None,
        'maximum_observed_bytes': max(values),
        'observed_ceiling_pass': max(values) <= ceiling_bytes,
        'djinn_registration_and_between_request_peak_complete': bool(cumulative) if not nn else None,
        'scope': ('Reset-aware cumulative PyTorch allocator observer installed before worker construction; all six operation peaks retained as an additional check. Not driver/NVML or non-PyTorch allocation coverage.' if cumulative else
            'Djinn resets allocator peaks per request: combine all six saved operation peaks and sampled lifecycle allocations. Brief registration/between-request transients are not exhaustively covered. NN uses its cumulative allocator peak. Not a complete matched startup-memory frontier.')}


def span(values):
    return [min(values), max(values)] if values else None


def cpu_ticks(sample):
    text = sample.get('cpu_stat', {}).get('value', '')
    first = next((line for line in text.splitlines() if line.startswith('cpu ')), None)
    if first is None:
        return None
    # guest/guest_nice are already included in user/nice: do not double count.
    fields = [int(v) for v in first.split()[1:9]]
    return fields if len(fields) == 8 else None


def summarize(samples, rows):
    result = []
    for cut in sorted({r['cut'] for r in rows if not r['warmup']}):
        rs = [r for r in rows if not r['warmup'] and r['cut'] == cut]
        lo = min(r['episode_started_monotonic_ns'] for r in rs)
        hi = max(r['episode_completed_monotonic_ns'] for r in rs)
        ss = [s for s in samples if lo <= s['monotonic_ns'] <= hi]
        busy, io, steal, load, frequency, sm, memory_clock = [], [], [], [], [], [], []
        invalid_cpu_intervals = 0; gpu_errors = []
        for left, right in zip(ss, ss[1:]):
            a, b = cpu_ticks(left), cpu_ticks(right)
            if a is None or b is None:
                invalid_cpu_intervals += 1; continue
            delta = [y-x for x, y in zip(a, b)]; total = sum(delta)
            if total <= 0 or any(v < 0 for v in delta):
                invalid_cpu_intervals += 1; continue
            busy.append(100 * (total-delta[3]-delta[4]) / total)
            io.append(100 * delta[4] / total); steal.append(100 * delta[7] / total)
        for s in ss:
            if 'value' in s.get('loadavg', {}):
                load.append(float(s['loadavg']['value'].split()[0]))
            frequency.extend(float(v['value']) for v in s.get('cpu_frequency_khz', {}).values() if 'value' in v)
            if 'gpu' in s:
                gpu = s['gpu']
                try:
                    if gpu.get('returncode') != 0:
                        raise ValueError('query failed')
                    fields = gpu['stdout'].split(',')
                    a, b = float(fields[1]), float(fields[2])
                    if not math.isfinite(a+b): raise ValueError('nonfinite clocks')
                    sm.append(a); memory_clock.append(b)
                except (ValueError, KeyError, IndexError):
                    gpu_errors.append(gpu)
        result.append({'cut': cut, 'samples_inside_measured_cut_window': len(ss),
            'window_monotonic_ns': [lo, hi], 'load1_range': span(load),
            'machine_cpu_busy_percent_range': span(busy), 'machine_iowait_percent_range': span(io),
            'machine_steal_percent_range': span(steal), 'invalid_cpu_counter_intervals': invalid_cpu_intervals,
            'all_policy_cpu_frequency_khz_range': span(frequency),
            'gpu_sm_mhz_range': span(sm), 'gpu_memory_mhz_range': span(memory_clock),
            'successful_gpu_clock_samples': len(sm), 'gpu_query_errors': gpu_errors})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pilot-audit', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--qualification-audit', type=Path)
    a = ap.parse_args(); verify(a.pilot_audit)
    audit = json.loads((a.pilot_audit / 'summary.json').read_text())
    if not audit['qualified'] or not audit['cells']:
        raise ValueError('complete pilot audit required')
    source_arms = list(audit['arms']); qualification_identity = None
    if a.qualification_audit:
        verify(a.qualification_audit)
        qualification = json.loads((a.qualification_audit / 'summary.json').read_text())
        if not qualification['qualified'] or qualification['cells']:
            raise ValueError('complete qualification audit required')
        source_arms += qualification['arms']
        qualification_identity = {'path': str(a.qualification_audit),
                                  'manifest_sha256': digest(a.qualification_audit / 'manifest.json')}
    out = snapshot(a.out); arms = []
    for arm in source_arms:
        path = Path(arm['path']); verify(path)
        if digest(path / 'manifest.json') != arm['sha256']:
            raise ValueError('audited acquisition identity changed')
        raw = json.loads((path / 'result.json').read_text())
        protocol = json.loads((path / 'comparison_protocol.json').read_text())
        samples = [json.loads(line) for line in (path / 'host_telemetry.jsonl').read_text().splitlines()]
        ready = json.loads((path / 'ready.json').read_text())
        resource_path = path / 'resources.jsonl'
        resources = ([json.loads(line) for line in resource_path.read_text().splitlines()]
                     if resource_path.exists() else [])
        arms.append({'configuration': arm['configuration'], 'block': arm['block'], 'mode': arm['mode'],
            'capture': str(path), 'manifest_sha256': digest(path / 'manifest.json'),
            'vmu_budget_stats_at_ready': ready.get('vmu_budget_stats'),
            'gpu_memory': observed_gpu_memory(raw['rows'], nn=arm['configuration'].startswith('nn_'), samples=resources,
                                             ceiling_bytes=int(protocol['gpu_ceiling_gib']*1024**3)),
            'cuts': summarize(samples, raw['rows']) if arm['mode']=='pilot' else []})
    memory_gate = all(arm['gpu_memory']['observed_ceiling_pass'] for arm in arms)
    startup_complete = all(arm['gpu_memory']['djinn_registration_and_between_request_peak_complete']
                           for arm in arms if not arm['configuration'].startswith('nn_'))
    write_json(out / 'summary.json', {'pilot_audit': str(a.pilot_audit),
        'pilot_audit_manifest_sha256': digest(a.pilot_audit / 'manifest.json'), 'arms': arms,
        'qualification_audit': qualification_identity,
        'observed_memory_gate_pass': memory_gate,
        'complete_djinn_startup_gpu_peak_established': startup_complete,
        'excluded_latency_rows': [],
        'scope': 'Sampled ranges within each measured cut window, including between-episode validation/IO. Machine aggregate CPU is not worker utilization. Frequency samples are not continuous clocks or causal attribution. Missing observations remain null/errors. No run exclusion or reconstruction of the old R9-H slowdown.'})
    seal(out)
    print(json.dumps({'arms': len(arms), 'excluded_latency_rows': [], 'observed_memory_gate_pass': memory_gate,
                     'complete_djinn_startup_gpu_peak_established': startup_complete}))
    return 0 if memory_gate else 2


if __name__ == '__main__':
    raise SystemExit(main())
