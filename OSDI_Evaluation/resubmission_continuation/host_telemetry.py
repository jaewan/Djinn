"""Optional acquisition-side observations, never an automatic exclusion rule.

No Torch/CUDA imports. Raw host counters need interval reductions; frequency and
GPU snapshots are not complete scheduling/isolation proofs. Every arm uses the
same cadence. Missing optional platform observations remain explicit.
"""
import json
import os
from pathlib import Path
import subprocess
import threading
import time


def read_optional(path):
    try:
        return {"value": Path(path).read_text().strip()}
    except OSError as exc:
        return {"error": type(exc).__name__}


def owned_processes(root_pid):
    pending, seen, rows = [root_pid], set(), []
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        base = Path('/proc') / str(pid)
        row = {'pid': pid, 'stat': read_optional(base / 'stat'),
               'schedstat': read_optional(base / 'schedstat')}
        try:
            row['affinity'] = sorted(os.sched_getaffinity(pid))
        except OSError as exc:
            row['affinity_error'] = type(exc).__name__
        rows.append(row)
        children = read_optional(base / 'task' / str(pid) / 'children')
        pending.extend(int(x) for x in children.get('value', '').split())
    return rows


class HostTelemetry:
    def __init__(self, out, settings):
        self.out = Path(out)
        self.interval = float(settings['interval_s'])
        self.gpu_interval = float(settings['gpu_interval_s'])
        if self.interval < 0.1 or self.gpu_interval < self.interval:
            raise ValueError('invalid telemetry cadence')
        self.root_pid = os.getpid()
        self.stop = threading.Event()
        self.error = None
        self.thread = None
        self.frequency_paths = sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'))

    def sample(self, gpu=False):
        row = {'monotonic_ns': time.monotonic_ns(), 'wall_time_ns': time.time_ns(),
               'loadavg': read_optional('/proc/loadavg'), 'cpu_stat': read_optional('/proc/stat'),
               'pressure': {k: read_optional('/proc/pressure/' + k) for k in ('cpu', 'memory', 'io')},
               'cpu_frequency_khz': {str(p): read_optional(p) for p in self.frequency_paths},
               'processes': owned_processes(self.root_pid)}
        if gpu:
            query = 'index,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used'
            try:
                result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=' + query,
                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
                row['gpu'] = {'query': query, 'returncode': result.returncode,
                              'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()}
            except (OSError, subprocess.TimeoutExpired) as exc:
                row['gpu'] = {'query': query, 'error': type(exc).__name__}
        row['sample_completed_monotonic_ns'] = time.monotonic_ns()
        return row

    def _run(self):
        try:
            with (self.out / 'host_telemetry.jsonl').open('x') as stream:
                next_gpu = 0.0
                while True:
                    started = time.monotonic()
                    gpu = started >= next_gpu
                    row = self.sample(gpu=gpu)
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    if gpu:
                        next_gpu = started + self.gpu_interval
                    if self.stop.wait(max(0, self.interval - (time.monotonic() - started))):
                        # Final sample brackets the last completed client episode.
                        stream.write(json.dumps(self.sample(gpu=False)) + '\n')
                        break
        except BaseException as exc:
            self.error = repr(exc)

    def start(self):
        self.thread = threading.Thread(target=self._run, name='r9-host-observer', daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive() or self.error:
            raise RuntimeError('host telemetry incomplete: ' + str(self.error))


def coverage_checks(samples, rows):
    stamps = [s.get('monotonic_ns') for s in samples]
    ordered = len(stamps) >= 2 and all(type(s) is int for s in stamps) and all(a < b for a, b in zip(stamps, stamps[1:]))
    return {
        'ordered_samples': ordered,
        'brackets_all_episodes': bool(ordered and rows and
            stamps[0] <= min(r['episode_started_monotonic_ns'] for r in rows) and
            stamps[-1] >= max(r['episode_completed_monotonic_ns'] for r in rows)),
        'host_counters_present': bool(samples) and all('value' in s.get('cpu_stat', {}) and 'value' in s.get('loadavg', {}) for s in samples),
        'process_observations_present': bool(samples) and all(s.get('processes') for s in samples),
        'gpu_query_attempted': any('gpu' in s for s in samples),
    }
