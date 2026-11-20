"""Owned A40 baseline acquisition; no candidate code or adaptive warmup."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .baseline_protocol import (
    SCHEMA, CELLS, WARMUPS, BLOCK_SIZE, BLOCKS, REPEATS,
    ABS_RESOLUTION_MS, REL_RESOLUTION, MAX_NOISE_FRACTION,
    calibrate, validate_holdout,
)

ROOT = Path(__file__).resolve().parents[2]


def idle_cpu_preflight(cpus):
    selected = set(cpus)
    for cpu in cpus:
        raw = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text()
        for part in raw.strip().split(','):
            ends = [int(value) for value in part.split('-')]
            selected.update(range(ends[0], ends[-1] + 1))
    def sample():
        values = {}
        for line in Path('/proc/stat').read_text().splitlines():
            fields = line.split()
            if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
                cpu = int(fields[0][3:])
                if cpu in selected:
                    ticks = list(map(int, fields[1:9]))
                    values[cpu] = (sum(ticks), ticks[3] + ticks[4])
        return values
    before = sample()
    time.sleep(1)
    after = sample()
    busy = {cpu: 1 - (after[cpu][1] - before[cpu][1]) / max(1, after[cpu][0] - before[cpu][0])
            for cpu in selected}
    if any(value > .1 for value in busy.values()):
        raise RuntimeError('benchmark cores or SMT siblings already busy; do not change their governors')
    return busy


@contextmanager
def performance_governors(cpus, artifact):
    """Temporarily request performance only for owned benchmark CPU roles.

    Called under the exclusive host-performance lock. No global turbo, GPU
    clock, frequency limit, IRQ, cgroup or scheduler policy is changed.
    """
    paths = [Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor') for cpu in cpus]
    original = {str(path): path.read_text().strip() for path in paths}
    changed = []
    errors = []
    try:
        for path in paths:
            if original[str(path)] != 'performance':
                changed.append(path)
                subprocess.run(['sudo', '-n', '/usr/bin/tee', str(path)],
                               input='performance\n', text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, check=True, timeout=5)
            if path.read_text().strip() != 'performance':
                raise RuntimeError('CPU governor change did not take effect')
        yield
    finally:
        for path in reversed(changed):
            try:
                subprocess.run(['sudo', '-n', '/usr/bin/tee', str(path)],
                               input=original[str(path)] + '\n', text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=5)
                if path.read_text().strip() != original[str(path)]:
                    raise RuntimeError('CPU governor restoration mismatch')
            except Exception as error:
                errors.append(dict(path=str(path), error=str(error)))
        artifact.write_text(json.dumps(dict(original=original, changed=[str(p) for p in changed],
                                            restored=not errors, errors=errors), indent=2) + '\n')
        if errors:
            raise RuntimeError('benchmark CPU governors were not fully restored: ' + str(errors))


def select_gpu_owner(owned_pids, gpu_pids):
    if len(gpu_pids) != 1 or gpu_pids[0] not in owned_pids:
        raise RuntimeError('expected exactly one CUDA owner among owned descendants')
    return gpu_pids[0]


def source_identity():
    paths = (list((ROOT / 'djinn').rglob('*.py'))
             + list(Path(__file__).parent.glob('*.py'))
             + [ROOT / 'tests' / name for name in
                ('test_deployment_profile_public_gpu.py', 'test_package_public_contract.py')])
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(paths)}
    encoded = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()
    return dict(sha256=hashlib.sha256(encoded).hexdigest(), files=hashes)


def command_output(command):
    return subprocess.check_output(command, text=True, timeout=10).strip()


def machine_state(cpus):
    cpu_state = {}
    for cpu in cpus:
        base = Path(f'/sys/devices/system/cpu/cpu{cpu}')
        row = {}
        for field in ('topology/thread_siblings_list', 'cpufreq/scaling_governor',
                      'cpufreq/scaling_cur_freq'):
            path = base / field
            row[field] = path.read_text().strip() if path.exists() else None
        cpu_state[str(cpu)] = row
    return dict(host=os.uname().nodename, cpus=cpu_state,
                loadavg=Path('/proc/loadavg').read_text().strip(),
                sockets=Path('/proc/net/sockstat').read_text(),
                gpu=command_output(['nvidia-smi', '--query-gpu=uuid,name,pstate,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu', '--format=csv,noheader']))


def pin_process(pid, cpus):
    import psutil
    process = psutil.Process(pid)
    for thread in process.threads():
        os.sched_setaffinity(thread.id, cpus)
    actual = {thread.id: sorted(os.sched_getaffinity(thread.id)) for thread in process.threads()}
    if any(set(value) != set(cpus) for value in actual.values()):
        raise RuntimeError('thread affinity did not match protocol')
    return dict(pid=pid, created=process.create_time(), threads=actual)


def validate_cpus(cpus):
    if len(cpus) != 4 or len(set(cpus)) != 4 or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError('four distinct allowed CPUs required')
    cores = [(Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id').read_text().strip(),
              Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/core_id').read_text().strip())
             for cpu in cpus]
    if len(set(cores)) != len(cpus):
        raise ValueError('roles must use different physical cores, not SMT siblings')


def acquire(output, handles, mode, cpus, client_python):
    # Reuse the existing public supervisor/worker launcher and exact-owned PID
    # cleanup instead of creating another service lifecycle implementation.
    from tests.test_deployment_profile_public_gpu import public_profile_worker
    output.mkdir(exist_ok=False)
    worker_env = dict(DJINN_REMOTE_REGION_EXECUTOR=mode,
                      DJINN_REMOTE_REGION_PLAN_CACHE='1' if mode == 'fx' else '0',
                      DJINN_REMOTE_TENSOR_DIAGNOSTICS='0')
    before = machine_state(cpus)
    with public_profile_worker(output, 'managed-tensor-v1', extra_env=worker_env) as worker:
        pins = [pin_process(worker.process.pid, {cpus[1]})]
        gpu_owners = command_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'])
        gpu_pid = select_gpu_owner(worker.worker_pids,
                                   [int(value) for value in gpu_owners.splitlines() if value.strip()])
        pins.append(pin_process(gpu_pid, {cpus[2]}))
        client_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', DJINN_IMPORT_MODE='managed',
                          PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                          OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        command = [client_python, '-B', '-m', 'OSDI_Evaluation.remote_tensor.baseline_client',
                   '--address', worker.address, '--output', str(output / 'client.json'),
                   '--handles', str(handles), '--mode', mode, '--cpu', str(cpus[3])]
        with (output / 'client.log').open('x') as stream:
            subprocess.run(command, env=client_env, cwd=ROOT, stdout=stream,
                           stderr=subprocess.STDOUT, check=True, timeout=120)
        result = json.loads((output / 'client.json').read_text())
        if (Path(result['source']).resolve() != ROOT / 'djinn/__init__.py'
                or result['cuda_initialized'] or result['affinity'] != [cpus[3]]):
            raise RuntimeError('client identity or affinity mismatch')
    cleanup = json.loads((output / 'managed-tensor-v1/cleanup.json').read_text())
    if cleanup['remaining'] or cleanup['supervisor_returncode'] != 0:
        raise RuntimeError('owned worker cleanup failed')
    metadata = dict(before=before, after=machine_state(cpus), pins=pins,
                    worker_env=worker_env, command=command, cleanup=cleanup)
    (output / 'acquisition.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return result


def main():
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('development', 'calibration', 'holdout'))
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--client-python', required=True)
    parser.add_argument('--cpus', default='8,9,10,12')
    parser.add_argument('--performance-governor', action='store_true',
                        help='explicitly allow temporary per-role CPU governors; restore on exit')
    args = parser.parse_args()
    if not args.performance_governor:
        parser.error('V3 requires explicit --performance-governor and noninteractive sudo for its four CPU roles')
    cpus = [int(value) for value in args.cpus.split(',')]
    validate_cpus(cpus)
    calibration = None
    if args.phase == 'holdout':
        if args.calibration is None:
            parser.error('holdout requires frozen calibration result')
        calibration = json.loads(args.calibration.read_text())
        if calibration.get('phase') != 'calibration' or not calibration.get('qualified'):
            parser.error('calibration must qualify before holdout')
    elif args.calibration is not None:
        parser.error('calibration input belongs only to holdout')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(DJINN_IMPORT_MODE='managed', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    start = time.monotonic()
    source = source_identity()
    config = dict(schema=SCHEMA, phase=args.phase, warmups=WARMUPS, block_size=BLOCK_SIZE,
                  blocks=BLOCKS, repeats=1 if args.phase == 'development' else REPEATS,
                  abs_resolution_ms=ABS_RESOLUTION_MS, rel_resolution=REL_RESOLUTION,
                  max_noise_fraction=MAX_NOISE_FRACTION, cpus=cpus,
                  role_order=['controller', 'supervisor', 'worker', 'client'],
                  client_python=args.client_python, source=source,
                  calibration_sha256=(hashlib.sha256(args.calibration.read_bytes()).hexdigest()
                                      if args.calibration else None),
                  gc='default enabled', clocks='GPU unmodified; temporary CPU performance governors',
                  pinning='affinity, not CPU isolation',
                  timing='completed observe plus exact CPU output validation; no extra GPU fence',
                  phase_wall_ceiling_seconds=1800)
    encoded = json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    config['configuration_sha256'] = hashlib.sha256(encoded).hexdigest()
    if calibration and (calibration['source_sha256'] != source['sha256']
                        or calibration['cpus'] != cpus
                        or calibration['client_python'] != args.client_python):
        raise RuntimeError('holdout source/CPU identity differs from calibration')
    (output / 'protocol.json').write_text(json.dumps(config, indent=2) + '\n')
    results = {f'h{h}-{mode}': [] for h, mode in CELLS}
    status = dict(schema=SCHEMA, phase=args.phase, source_sha256=source['sha256'],
                  cpus=cpus, client_python=args.client_python,
                  complete=False, qualified=False, runs=results)
    try:
        with ExitStack() as stack:
            for name, mode in [('host-performance', fcntl.LOCK_EX), ('gpu0', fcntl.LOCK_EX),
                               ('remote-correctness-source', fcntl.LOCK_SH)]:
                lock = stack.enter_context(open(f'/tmp/djinn-resource-locks/{name}.lock', 'a'))
                fcntl.flock(lock, mode | fcntl.LOCK_NB)
            idle = idle_cpu_preflight(cpus)
            (output / 'cpu-quiescence.json').write_text(json.dumps(idle, indent=2) + '\n')
            stack.enter_context(performance_governors(cpus, output / 'governor-restoration.json'))
            os.sched_setaffinity(0, {cpus[0]})
            for repeat in range(config['repeats']):
                order = CELLS[repeat:] + CELLS[:repeat]
                for h, mode in order:
                    if time.monotonic() - start >= 1800:
                        raise TimeoutError('baseline phase wall budget exhausted')
                    if source_identity() != source:
                        raise RuntimeError('source changed before acquisition')
                    active = command_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'])
                    if active:
                        raise RuntimeError('GPU already has an owner; do not disturb it')
                    name = f'r{repeat + 1}-h{h}-{mode}'
                    result = acquire(output / name, h, mode, cpus, args.client_python)
                    if source_identity() != source:
                        raise RuntimeError('source changed during acquisition')
                    results[f'h{h}-{mode}'].append(dict(
                        acquisition=name, summary=result['summary'], cold_ms=result['cold_ms'],
                        drain_ms=result['drain_ms']))
                    print(name, json.dumps(result['summary']), flush=True)
            if args.phase == 'calibration':
                status['cells'] = {key: calibrate(runs) for key, runs in results.items()}
                status['qualified'] = all(cell['qualified'] for cell in status['cells'].values())
            elif args.phase == 'holdout':
                status['cells'] = {key: validate_holdout(calibration['cells'][key], runs)
                                   for key, runs in results.items()}
                status['qualified'] = all(cell['qualified'] for cell in status['cells'].values())
            status['complete'] = True
    finally:
        status['elapsed_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(status, indent=2) + '\n')
    if args.phase != 'development' and not status['qualified']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
