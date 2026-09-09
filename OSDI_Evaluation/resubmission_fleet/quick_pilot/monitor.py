"""Bounded, fail-closed launcher for explicitly selected diagnostic pilots.

GPU census subprocesses never block the host/arm safety loop. Query failures
invalidate the capture, including after a successful child exit. This does not
repair or qualify any historical capture. Linux /proc and pidfds are required.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


GPU_CENSUS_COMMAND = (
    'nvidia-smi', '--query-compute-apps=pid,used_memory',
    '--format=csv,noheader,nounits',
)
GIB = 1024 ** 3


@dataclass(frozen=True)
class Config:
    timeout: float = 1800
    host_rss_gib: float = 96
    min_available_gib: float = 8
    query_timeout: float = 5
    census_interval: float = 1
    sample_interval: float = .1
    exit_grace: float = 2
    term_grace: float = 10
    kill_grace: float = 5

    def validate(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0 or (key != 'min_available_gib' and value == 0):
                raise ValueError('invalid resource bound: ' + key)


def emit_child_event(event, **values):
    """Pilot hook for cohort, shutdown request/ack, and known worker exits.

    The launcher supplies both environment variables. Absolute monotonic times
    use the same host clock as monitor events; descendant exit codes must be
    supplied by their actual parent, never inferred from /proc disappearance.
    """
    anchor = int(os.environ['DJINN_MONITOR_ANCHOR_NS'])
    stamp = time.monotonic_ns()
    record = dict(values, event=event, pid=os.getpid(), monotonic_ns=stamp,
                  t=stamp / 1e9, elapsed_s=(stamp - anchor) / 1e9)
    data = (json.dumps(record, allow_nan=False) + '\n').encode()
    if len(data) > 16384:
        raise ValueError('child event exceeds 16 KiB')
    fd = os.open(os.environ['DJINN_MONITOR_EVENT_LOG'], os.O_WRONLY | os.O_APPEND)
    try:
        if os.write(fd, data) != len(data):
            raise OSError('partial child event write')
        os.fsync(fd)
    finally:
        os.close(fd)


class Events:
    def __init__(self, stream):
        self.stream = stream
        self.anchor_ns = time.monotonic_ns()

    def emit(self, event, **values):
        stamp = time.monotonic_ns()
        row = dict(values, event=event, monotonic_ns=stamp, t=stamp / 1e9,
                   elapsed_s=(stamp - self.anchor_ns) / 1e9)
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()
        return row


def process_identity(pid, proc=Path('/proc')):
    """PID plus kernel start ticks distinguish a reused numeric PID."""
    try:
        text = (proc / str(pid) / 'stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = text[text.rfind(')') + 2:].split()
    return {'pid': int(pid), 'start_ticks': int(fields[19]), 'state': fields[0],
            'ppid': int(fields[1]), 'pgid': int(fields[2]), 'session': int(fields[3]),
            'comm': text[text.find('(') + 1:text.rfind(')')]}


def identity_key(process):
    return process['pid'], process['start_ticks']


def signal_owned(process, signum):
    """Pin the task, verify its identity, then signal that task only.

    No killpg fallback: a check followed by numeric-PID kill has a reuse race.
    A task that cannot be identified/signalled remains a cleanup failure.
    """
    try:
        fd = os.pidfd_open(process['pid'])
    except ProcessLookupError:
        return 'already_absent'
    try:
        current = process_identity(process['pid'])
        if current is None or identity_key(current) != identity_key(process):
            return 'identity_changed_or_absent'
        signal.pidfd_send_signal(fd, signum)
        return 'sent'
    except ProcessLookupError:
        return 'already_absent'
    finally:
        os.close(fd)


def process_memory(item, proc=Path('/proc')):
    """Read one address space once, including a zombie leader's live threads."""
    base = proc / str(item['pid'])
    tasks = []
    if item['state'] == 'Z':
        try:
            tasks = [process_identity(int(path.name), base / 'task')
                     for path in (base / 'task').iterdir() if path.name.isdigit()]
        except (FileNotFoundError, ProcessLookupError):
            return None
        sources = [task for task in tasks if task is not None and task['state'] != 'Z']
    else:
        sources = [item]
    for source in sources:
        thread_source = source['pid'] != item['pid']
        source_root = base / 'task' if thread_source else proc
        path = source_root / str(source['pid'])
        try:
            status = (path / 'status').read_text()
            fields = dict(line.split(':', 1) for line in status.splitlines() if ':' in line)
            if int(fields['Tgid'].strip()) != item['pid']:
                raise RuntimeError('RSS representative changed thread group')
            memory = {name: int(fields[name].split()[0]) * 1024
                      for name in ('VmRSS', 'VmHWM') if name in fields}
            if 'VmRSS' not in memory:
                # Observe kernel resident pages; absence is never zero-filled.
                pages = int((path / 'statm').read_text().split()[1])
                if pages < 0:
                    raise ValueError('negative resident page count')
                memory.update(VmRSS=pages * os.sysconf('SC_PAGE_SIZE'), rss_source='statm')
            current = process_identity(item['pid'], proc)
            if current is None or identity_key(current) != identity_key(item):
                return None
            if current['state'] == 'Z' and item['state'] != 'Z':
                return process_memory(current, proc)
            observed = process_identity(source['pid'], source_root)
            if observed is None or observed['state'] == 'Z' or identity_key(observed) != identity_key(source):
                continue
            memory['rss_observer'] = {'tid': observed['pid'], 'start_ticks': observed['start_ticks'],
                                      'state': observed['state'], 'tgid': item['pid']}
            if thread_source:
                memory['thread_states'] = [{'tid': t['pid'], 'start_ticks': t['start_ticks'], 'state': t['state']}
                                           for t in tasks if t is not None]
            return dict(current, **memory)
        except (FileNotFoundError, ProcessLookupError) as exc:
            current = process_identity(item['pid'], proc)
            if current is None or identity_key(current) != identity_key(item):
                return None
            if current['state'] == 'Z' and item['state'] != 'Z':
                return process_memory(current, proc)
            if thread_source and process_identity(source['pid'], source_root) is None:
                continue
            raise RuntimeError('owned host observation missing for live identity') from exc
    return None


def host_sample(root, known, proc=Path('/proc')):
    """Simultaneous owned RSS, conservatively counting shared pages twice.

    Track the original session/group plus observed descendants, including ones
    that later leave the group. Ownership never follows a reused PID.
    """
    all_processes = {}
    if root is not None:
        for path in proc.iterdir():
            if path.name.isdigit():
                item = process_identity(int(path.name), proc)
                if item is not None:
                    all_processes[item['pid']] = item
    current_root = all_processes.get(root['pid']) if root else None
    reused = current_root is not None and identity_key(current_root) != identity_key(root)
    owned = {pid: item for pid, item in all_processes.items()
             if identity_key(item) in known or (not reused and
                 item['pgid'] == root['pid'] and item['session'] == root['pid'] and
                 item['start_ticks'] >= root['start_ticks'])}
    while True:
        added = {pid: item for pid, item in all_processes.items()
                 if pid not in owned and item['ppid'] in owned and
                 item['start_ticks'] >= owned[item['ppid']]['start_ticks']}
        if not added:
            break
        owned.update(added)
    processes = []
    for item in owned.values():
        observed = process_memory(item, proc)
        if observed is not None:
            processes.append(observed)
    available = next(int(line.split()[1]) * 1024 for line in (proc / 'meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    return {'processes': processes, 'rss_sum_bytes': sum(p['VmRSS'] for p in processes),
            'host_mem_available_bytes': available}


class CensusQuery:
    """One query, one outcome. No thread, synchronous wait, or hidden retry."""
    def __init__(self, command, phase, timeout, events, number):
        self.events, self.phase, self.number = events, phase, number
        self.result = None
        self.handled = False
        self.proc = None
        self.identity = None
        self.stdout, self.stderr = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        self.started_ns = time.monotonic_ns()
        self.deadline = self.started_ns / 1e9 + timeout
        events.emit('census_query_start', query=number, phase=phase,
                    started_monotonic_ns=self.started_ns, timeout_s=timeout, command=list(command))
        try:
            self.proc = subprocess.Popen(command, stdout=self.stdout, stderr=self.stderr,
                start_new_session=True, env=dict(os.environ, DJINN_MONITOR_CENSUS_PHASE=phase))
            self.identity = process_identity(self.proc.pid)
        except Exception as exc:
            self.finish(None, 'query launch failed: ' + repr(exc))

    def finish(self, rows, error=None):
        if self.result is not None:
            return
        ended = time.monotonic_ns()
        details = {}
        if error:
            for name, stream in (('stdout', self.stdout), ('stderr', self.stderr)):
                details[name + '_prefix'] = os.pread(stream.fileno(), 4096, 0).decode(errors='replace')
            self.events.emit('census_query_error', query=self.number, phase=self.phase, error=error, **details)
        self.result = {'query': self.number, 'phase': self.phase,
            'status': 'unknown' if error else 'ok', 'processes': rows, 'error': error,
            'started_monotonic_ns': self.started_ns, 'ended_monotonic_ns': ended,
            'duration_s': (ended - self.started_ns) / 1e9}
        self.events.emit('census_query_end', **self.result)

    def poll(self):
        if self.result is not None:
            if self.proc is not None:
                self.proc.poll()
            return
        code = self.proc.poll()
        # A result first observed after the deadline is still late, even when
        # the subprocess happened to exit between safety-loop samples.
        if time.monotonic() >= self.deadline:
            self.cancel('declared census query timeout')
            return
        if code is None:
            return
        if code:
            self.finish(None, 'query exited with code ' + str(code))
            return
        try:
            self.stdout.seek(0)
            text = self.stdout.read(1048577).decode()
            if len(text) > 1048576:
                raise ValueError('census output exceeds 1 MiB')
            rows = []
            for line in text.strip().splitlines():
                pid, memory = line.split(',')
                if int(pid.strip()) <= 0 or not memory.strip():
                    raise ValueError('malformed census row')
                rows.append({'pid': int(pid.strip()), 'memory_mib': memory.strip()})
            if len({r['pid'] for r in rows}) != len(rows):
                raise ValueError('duplicate census PID')
            self.finish(rows)
        except Exception as exc:
            self.finish(None, 'query parse failed: ' + repr(exc))

    def cancel(self, reason):
        self.finish(None, reason)
        if self.proc is not None and self.proc.poll() is None:
            if self.identity is None:
                self.events.emit('census_cleanup_error', query=self.number, error='query PID identity unavailable')
            else:
                try:
                    result = signal_owned(self.identity, signal.SIGKILL)
                    self.events.emit('census_signal', query=self.number, identity=self.identity, result=result)
                except Exception as exc:
                    self.events.emit('census_cleanup_error', query=self.number, error=repr(exc))

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def close(self):
        self.stdout.close()
        self.stderr.close()


def run(command, log, *, config=None, extra_env=None, census_command=GPU_CENSUS_COMMAND,
        host_reader=host_sample, lock_dir=Path('/tmp/djinn-resource-locks')):
    """Run one pilot; return and persist its diagnostic status.

    census_command/host_reader/lock_dir are dependency injection for CPU tests.
    The production CLI always uses the GPU census and shared resource locks.
    The arm deadline excludes explicitly bounded termination and final census.
    """
    config = config or Config()
    config.validate()
    if not command or not census_command:
        raise ValueError('command and census command required')
    log, lock_dir = Path(log), Path(lock_dir)
    log.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        output = stack.enter_context(log.open('x'))
        events = Events(stack.enter_context(log.with_suffix('.events.jsonl').open('x')))
        child_events = log.with_suffix('.child_events.jsonl').resolve()
        stack.enter_context(child_events.open('x'))
        status_file = stack.enter_context(log.with_suffix('.status.json').open('x'))
        events.emit('monitor_start', anchor_monotonic_ns=events.anchor_ns,
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    bounds=asdict(config), command=list(command))
        failures, queries, known = [], [], {}
        live, cleanup_before = [], []
        child = root = query = None
        final_gpu = None
        driver_exit_recorded = False
        locks_acquired = False
        deadline = events.anchor_ns / 1e9 + config.timeout

        def fail(reason):
            if reason not in failures:
                failures.append(reason)
                events.emit('safety_failure', reason=reason)

        def start_query(phase):
            nonlocal query
            if query is not None:
                if query.alive():
                    raise RuntimeError('previous census subprocess still alive')
                query.close()
            query = CensusQuery(census_command, phase, config.query_timeout, events, len(queries) + 1)
            queries.append(query)

        def step(check_deadline=True):
            nonlocal live, final_gpu, driver_exit_recorded
            if child is not None and child.poll() is not None and not driver_exit_recorded:
                driver_exit_recorded = True
                events.emit('driver_exit', identity=root, returncode=child.returncode)
                if child.returncode:
                    fail('owned driver exited with code ' + str(child.returncode))
            if check_deadline and time.monotonic() >= deadline:
                fail('declared arm timeout')
            try:
                host = host_reader(root, known)
                current = {identity_key(item): item for item in host['processes']}
                if (root is not None and identity_key(root) not in current and child.poll() is None):
                    raise RuntimeError('unexited driver has no observable live-thread RSS')
                for key, item in current.items():
                    if key not in known:
                        events.emit('process_seen', identity=item,
                                    role='driver' if root and key == identity_key(root) else 'descendant')
                for item in live:
                    if identity_key(item) not in current:
                        events.emit('process_exit_observed', identity=item,
                            returncode=child.returncode if root and identity_key(item) == identity_key(root) else None,
                            evidence='no live task observed or changed identity; driver exit is recorded separately')
                known.update(current)
                live = list(current.values())
                events.emit('host_sample', **host)
                if host['rss_sum_bytes'] > config.host_rss_gib * GIB:
                    fail('declared simultaneous owned RSS safety ceiling exceeded')
                if host['host_mem_available_bytes'] < config.min_available_gib * GIB:
                    fail('declared host MemAvailable safety floor crossed')
            except Exception as exc:
                fail('host observation unknown: ' + repr(exc))
            if query is not None:
                query.poll()
                if query.result is not None and not query.handled:
                    query.handled = True
                    result = query.result
                    if result['status'] != 'ok':
                        fail(query.phase + ' census unknown: ' + result['error'])
                    elif query.phase == 'preflight' and result['processes']:
                        fail('competing GPU process before launch')
                    elif query.phase == 'final':
                        final_gpu = result['processes']
                        if final_gpu:
                            fail('GPU contexts remained at final observation')
                    elif query.phase == 'during':
                        foreign, unresolved = [], []
                        for row in result['processes']:
                            observed = process_identity(row['pid'])
                            if observed is None:
                                unresolved.append(row)
                            elif identity_key(observed) not in known:
                                foreign.append(row)
                        events.emit('census_ownership', query=query.number, foreign=foreign, unresolved=unresolved)
                        if foreign:
                            fail('foreign GPU work invalidates capture')
                        if unresolved:
                            fail('GPU process ownership unknown')

        def pause():
            time.sleep(config.sample_interval)

        def terminate_owned(signum, grace):
            until, signalled = time.monotonic() + grace, set()
            while time.monotonic() < until:
                step(check_deadline=False)
                for item in live:
                    key = identity_key(item)
                    if key not in signalled:
                        signalled.add(key)
                        try:
                            outcome = signal_owned(item, signum)
                            events.emit('cleanup_signal', identity=item, signal=signum, result=outcome)
                        except Exception as exc:
                            fail('identity cleanup failed: ' + repr(exc))
                if not live and (child is None or child.poll() is not None):
                    return
                pause()

        def interrupted(signum, frame):
            raise InterruptedError('launcher received signal ' + str(signum))

        old_handlers = {}
        try:
            if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
                raise RuntimeError('Linux Python with pidfd_open/pidfd_send_signal required')
            for signum in (signal.SIGTERM, signal.SIGINT):
                old_handlers[signum] = signal.signal(signum, interrupted)
            lock_dir.mkdir(parents=True, exist_ok=True)
            for name in ('host-performance.lock', 'gpu0.lock', 'gpu0-a40.lock'):
                handle = stack.enter_context((lock_dir / name).open('a'))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks_acquired = True
            start_query('preflight')
            step()
            while query.result is None and not failures:
                step()
                if query.result is None and not failures:
                    pause()
            if not failures:
                env = dict(os.environ, **(extra_env or {}))
                env.update(CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                    HF_HUB_CACHE='/home/anna_yoon/.cache/huggingface/hub', OMP_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                    PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                    DJINN_MONITOR_ANCHOR_NS=str(events.anchor_ns), DJINN_MONITOR_EVENT_LOG=str(child_events))
                if Path(command[0]).is_absolute():
                    env['PATH'] = str(Path(command[0]).parent) + os.pathsep + env.get('PATH', '')
                child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                         start_new_session=True, env=env)
                root = process_identity(child.pid)
                if root is None:
                    raise RuntimeError('driver PID identity unavailable')
                known[identity_key(root)] = root
                live = [root]
                events.emit('driver_start', identity=root)
                start_query('during')
                while child.poll() is None and not failures:
                    step()
                    if (not failures and child.poll() is None and query.result is not None and
                            time.monotonic_ns() / 1e9 >= query.result['ended_monotonic_ns'] / 1e9 + config.census_interval):
                        start_query('during')
                    if not failures and child.poll() is None:
                        pause()
        except BaseException as exc:
            fail('launcher exception: ' + repr(exc))
        finally:
            for signum in old_handlers:
                signal.signal(signum, signal.SIG_IGN)
            step()
            cleanup_before = list(live)
            events.emit('cleanup_start', processes=cleanup_before)
            if not failures and live:
                until = time.monotonic() + config.exit_grace
                while live and not failures and time.monotonic() < until:
                    pause()
                    step()
                if live and not failures:
                    fail('owned descendants remained after driver exit')
            if failures and query is not None and query.result is None:
                query.cancel('query cancelled for independent safety cleanup')
            if live or (child is not None and child.poll() is None):
                terminate_owned(signal.SIGTERM, config.term_grace)
                if live or child.poll() is None:
                    terminate_owned(signal.SIGKILL, config.kill_grace)
            # A query pending at a normal exit remains observable to its original
            # deadline. Driver/worker exit and host samples continue meanwhile.
            while query is not None and query.result is None:
                step()
                if failures and query.result is None:
                    query.cancel('query cancelled for independent safety cleanup')
                if query.result is None:
                    pause()
            until = time.monotonic() + config.kill_grace
            while query is not None and query.alive() and time.monotonic() < until:
                step(check_deadline=False)
                pause()
            if query is not None and query.alive():
                fail('census subprocess survived termination')
            elif locks_acquired:
                start_query('final')
                while query.result is None:
                    step(check_deadline=False)
                    if query.result is None:
                        pause()
                # Reap a final timed-out query without blocking host samples.
                until = time.monotonic() + config.kill_grace
                while query.alive() and time.monotonic() < until:
                    step(check_deadline=False)
                    pause()
                if query.alive():
                    fail('final census subprocess survived termination')
            step(check_deadline=False)
            if live:
                fail('owned processes survived termination')
            if child is not None and child.poll() is None:
                fail('owned driver did not exit after termination')
            events.emit('cleanup_end', processes=live)
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)
        if final_gpu is None:
            fail('final GPU census unknown')
        status = {'schema': 'r9t-bounded-monitor/1', 'command': list(command),
            'valid_capture': not failures and child is not None and child.returncode == 0,
            'failure': failures[0] if failures else None, 'failures': failures,
            'returncode': child.returncode if child is not None else None,
            'anchor_monotonic_ns': events.anchor_ns,
            'elapsed_s': (time.monotonic_ns() - events.anchor_ns) / 1e9,
            'final_gpu_census': final_gpu, 'queries': [item.result for item in queries],
            'owned_process_cleanup': {'before': cleanup_before, 'after': live},
            'census_processes_remaining': [item.identity for item in queries if item.alive()],
            'bounds': asdict(config),
            'host_metric': 'sampled simultaneous owned RSS sum; shared pages may be counted twice',
            'worker_exit_evidence': 'observed absence has unknown code; exact codes require parent child events'}
        events.emit('monitor_end', valid_capture=status['valid_capture'], failures=failures)
        json.dump(status, status_file, indent=2, allow_nan=False)
        status_file.write('\n')
        status_file.flush()
        for item in queries:
            item.close()
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--host-rss-gib', type=float, default=96)
    parser.add_argument('--min-available-gib', type=float, default=8)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    status = run(command, args.log, config=Config(timeout=args.timeout,
        host_rss_gib=args.host_rss_gib, min_available_gib=args.min_available_gib))
    print(json.dumps(status), flush=True)
    return 0 if status['valid_capture'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
