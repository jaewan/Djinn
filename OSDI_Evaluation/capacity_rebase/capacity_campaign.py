#!/usr/bin/env python3
"""Bounded sequential N-CAP campaign with process-tree resource observations.

Requires a previously passing OPT-30B baseline qualification. Three policy
screens (50/60/66), three warm calls each; then three reversed-order pairs with
five warm calls per fresh process. Source and independent oracle checks remain
inside each arm. Any failure stops the campaign without discarding the attempt.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def process_tree(root):
    lines = subprocess.check_output(['ps', '-e', '-o', 'pid=,ppid='], text=True).splitlines()
    parents = {int(parts[0]): int(parts[1]) for line in lines if len(parts := line.split()) == 2}
    children = {root}
    while True:
        expanded = children | {pid for pid, parent in parents.items() if parent in children}
        if expanded == children:
            return children
        children = expanded


def process_start(pid):
    try:
        # comm may contain spaces; fields after ')' start at field 3.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def observe(root, known):
    for pid in process_tree(root):
        started = process_start(pid)
        if started is not None:
            known[pid] = started
    # Retain ownership across child teardown; NVML may report a destroying CUDA
    # context briefly after /proc disappears. Reject actual PID reuse.
    members = {pid for pid, started in known.items() if process_start(pid) in (None, started)}
    procs = []
    for pid in members:
        try:
            fields = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
        except FileNotFoundError:
            continue
        if 'VmRSS' not in fields and not fields.get('State', '').strip().startswith(('Z', 'X')):
            raise RuntimeError(f'required RSS unavailable for live process {pid}')
        # RSS is required budget evidence; disk-read counters are optional
        # diagnostics. A short-lived or privilege-changing helper can deny io
        # access even when its status/RSS is readable. Preserve that distinction.
        io_error = None
        try:
            io = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/io').read_text().splitlines())
            read_bytes = int(io.get('read_bytes', 0))
        except (FileNotFoundError, PermissionError, ProcessLookupError) as exc:
            read_bytes = None
            io_error = repr(exc)
        procs.append(dict(pid=pid, rss=int(fields.get('VmRSS', '0 kB').split()[0])*1024,
                          high_water=int(fields.get('VmHWM', '0 kB').split()[0])*1024,
                          read_bytes=read_bytes, io_observation_error=io_error,
                          name=fields.get('Name', '').strip(), state=fields.get('State', '').strip()))
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                   '--format=csv,noheader'], text=True, timeout=10).strip()
    rows = [(int(line.split(',')[0]), int(line.split(',')[1].strip().split()[0])*2**20)
            for line in gpu.splitlines()]
    return dict(monotonic=time.monotonic(), processes=procs, gpu=gpu,
                host_rss_sum=sum(p['rss'] for p in procs),
                gpu_bytes_sum=sum(value for pid, value in rows if pid in members),
                unexpected_gpu_pids=[pid for pid, value in rows if pid not in members])


def stop_owned_child(proc):
    """Only a child launched with start_new_session=True owns this group."""
    if proc.poll() is not None:
        return
    try:
        if os.getpgid(proc.pid) != proc.pid:
            raise RuntimeError('refusing to signal a process group not owned by the arm')
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait(timeout=30)
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--qualification', type=Path, required=True)
    ap.add_argument('--resume-from', type=Path,
                    help='Only continue a verified seven-capture prefix missing the final pair.')
    args = ap.parse_args()
    qualification = json.loads((args.qualification / 'manifest.json').read_text())
    assert qualification['status'] == 'PASS', 'baseline must qualify before a campaign'
    args.out.mkdir(parents=True, exist_ok=False)
    from ring_layout_pilot import preflight, digest
    from shutil import copyfile, copytree
    copyfile(Path(__file__), args.out / 'campaign_source.py')
    ref = HERE / 'oracle_runs/opt30b/ref_20.json'
    assert qualification['reference_sha256'] == digest(ref), 'qualification used a different reference'
    copyfile(args.qualification/'manifest.json', args.out/'qualification_manifest.json')
    budget = dict(gpu_bytes=40*2**30, host_rss_bytes=112*2**30)
    declaration = dict(argv=sys.argv, status='RUNNING', budgets=budget,
                       reference_sha256=digest(ref), screen_policies=[50, 60, 66],
                       screen_warm_calls=3, paired_warm_calls=5,
                       pair_order=[['djinn', 'flexgen'], ['flexgen', 'djinn'], ['djinn', 'flexgen']],
                       statistic='median client/API request duration within each capture',
                       exclusions='any arm failure, source drift, oracle failure, resource/ownership violation',
                       scope='one interactive-sized request; no throughput or C2 inference')
    (args.out / 'declaration.json').write_text(json.dumps(declaration, indent=2))
    records = []
    if args.resume_from:
        from capacity_campaign_reduce import verify_inventory, validate_resources
        previous = json.loads((args.resume_from/'declaration.json').read_text())
        assert previous['status'] == 'STOPPED_INCOMPLETE' and 'Address already in use' in previous['error']
        for key in ('budgets', 'reference_sha256', 'screen_policies', 'screen_warm_calls',
                    'paired_warm_calls', 'pair_order', 'statistic', 'exclusions', 'scope'):
            assert previous[key] == declaration[key], f'resume changed declaration: {key}'
        records = json.loads((args.resume_from/'records.json').read_text())
        assert [r['name'] for r in records] == [
            'screen_50', 'screen_60', 'screen_66', 'pair1_djinn', 'pair1_flexgen',
            'pair2_flexgen', 'pair2_djinn'], 'resume is limited to this completed prefix'
        assert previous['selected_policy'] == 66
        for record in records:
            old = args.resume_from/record['name']
            verify_inventory(old)
            manifest = json.loads((old/'manifest.json').read_text())
            assert manifest['status'] == 'PASS' and not manifest['source_drift']
            assert record['returncode'] == 0 and record['resource_violation_count'] == 0
            assert all(digest(REPO/p) == h for p, h in manifest['source_sha256'].items()), 'arm source changed since prefix'
            raw = args.resume_from/(record['name']+'_resources.jsonl')
            rows = [json.loads(line) for line in raw.read_text().splitlines()]
            assert validate_resources(rows, budget) == record['resource_samples']
            copytree(old, args.out/record['name'])
            copyfile(raw, args.out/raw.name)
            copyfile(args.resume_from/(record['name']+'.log'), args.out/(record['name']+'.log'))
            record['preserved_from'] = str(old.resolve())
        copyfile(args.resume_from/'declaration.json', args.out/'resumed_declaration.json')
        copyfile(args.resume_from/'campaign_source.py', args.out/'resumed_campaign_source.py')
        declaration['resumed_from'] = str(args.resume_from.resolve())
        declaration['continuation_scope'] = 'Preserved seven verified captures; execute only the missing final pair.'
        (args.out/'declaration.json').write_text(json.dumps(declaration, indent=2))
        (args.out/'records.json').write_text(json.dumps(records, indent=2))
    def run(arm, name, warm, percent=66):
        existing = next((r for r in records if r['name'] == name), None)
        if existing is not None:
            print(f'PRESERVED {name}', flush=True)
            return existing
        ports = (15994, 15995) if arm == 'djinn' else ()
        for attempt in range(91):
            try:
                preflight(ports)
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or attempt == 90:
                    raise
                # Readiness only; no arm or measured interval has started.
                # Do not terminate a listener or relax GPU ownership checks.
                print(f'WAIT_PORT {name}: {exc}', flush=True)
                time.sleep(1)
        target = args.out / name
        if arm == 'flexgen':
            cmd = [sys.executable, str(HERE/'flexgen_supplied_ids.py'), '--reference', str(ref),
                   '--weights-root', '/home/anna_yoon/flexgen_weights', '--out', str(target),
                   '--weight-gpu-percent', str(percent), '--warm-calls', str(warm)]
        else:
            cmd = [sys.executable, str(HERE/'ring_layout_pilot.py'), '--reference', str(ref),
                   '--out', str(target), '--slots', '2', '--sizing', 'exact',
                   '--ring-gib', '34', '--warm-calls', str(warm)]
        env = {**os.environ, 'OMP_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4',
               'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'}
        env.pop('GENIE_VMU_RING_THRESHOLD', None)
        print(f'START {name}', flush=True)
        observations = []
        known = {}
        with (args.out / (name+'.log')).open('w') as log:
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while proc.poll() is None:
                    # Do not treat CUDA-context teardown as part of the resource
                    # measurement. Calls are persisted only after their responses;
                    # each arm retains its own monitor and final acceptance checks.
                    completed = False
                    try:
                        persisted = json.loads((target/'calls.json').read_text())
                        completed = len(persisted) == (warm if arm=='flexgen' else warm+1)
                    except (FileNotFoundError, json.JSONDecodeError):
                        pass
                    if completed:
                        time.sleep(1)
                        continue
                    row = observe(proc.pid, known)
                    observations.append(row)
                    with (args.out / (name+'_resources.jsonl')).open('a') as f:
                        f.write(json.dumps(row)+'\n')
                    # The arm has its own persistent ownership monitor and fails
                    # closed. Preserve resource violations here for final exclusion;
                    # do not kill another worker or discard a capture mid-cleanup.
                    time.sleep(1)
                code = proc.wait()
            except BaseException:
                stop_owned_child(proc)
                raise
        manifest_path = target/'manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        violations = [r for r in observations if r['unexpected_gpu_pids']
                      or r['gpu_bytes_sum'] > budget['gpu_bytes']
                      or r['host_rss_sum'] > budget['host_rss_bytes']]
        record = dict(name=name, arm=arm, cmd=cmd, returncode=code,
                      capture_status=manifest.get('status'), weight_gpu_percent=percent if arm=='flexgen' else None,
                      resource_samples=len(observations), resource_violation_count=len(violations),
                      peak_observed_gpu=max((r['gpu_bytes_sum'] for r in observations), default=0),
                      peak_observed_host_rss=max((r['host_rss_sum'] for r in observations), default=0))
        records.append(record)
        (args.out/'records.json').write_text(json.dumps(records, indent=2))
        assert code == 0 and manifest.get('status') == 'PASS' and observations and not violations, record
        calls = json.loads((target/'calls.json').read_text())
        durations = ([c['request_seconds'] for c in calls] if arm=='flexgen' else
                     [c['reply']['elapsed_ms']/1000 for c in calls if not c['cold']])
        assert len(durations) == warm
        record['median_request_seconds'] = statistics.median(durations)
        (args.out/'records.json').write_text(json.dumps(records, indent=2))
        print(f'PASS {name}: {record["median_request_seconds"]:.6f} seconds', flush=True)
        return record
    try:
        screens = [run('flexgen', f'screen_{p}', 3, p) for p in (50, 60, 66)]
        chosen = min(screens, key=lambda r: (r['median_request_seconds'], r['weight_gpu_percent']))['weight_gpu_percent']
        declaration['selected_policy'] = chosen
        (args.out/'declaration.json').write_text(json.dumps(declaration, indent=2))
        pairs = []
        for i, order in enumerate(declaration['pair_order']):
            pair = {arm: run(arm, f'pair{i+1}_{arm}', 5, chosen) for arm in order}
            pairs.append(dict(pair=i+1, ratio_djinn_over_flexgen=
                              pair['djinn']['median_request_seconds']/pair['flexgen']['median_request_seconds']))
        declaration['status'] = 'PASS'
        (args.out/'paired_ratios.json').write_text(json.dumps(pairs, indent=2))
    except BaseException as exc:
        declaration['status'] = 'STOPPED_INCOMPLETE'
        declaration['error'] = repr(exc)
        raise
    finally:
        (args.out/'declaration.json').write_text(json.dumps(declaration, indent=2))


if __name__ == '__main__':
    main()
