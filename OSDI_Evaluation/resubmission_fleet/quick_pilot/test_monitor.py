"""Real CPU subprocess fault injection. Never invokes GPU tools or libraries."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor


CPU = [sys.executable, '-B', '-c']
EMPTY_CENSUS = CPU + ['pass']
CONFIG = monitor.Config(timeout=3, min_available_gib=0, query_timeout=.6,
    census_interval=.2, sample_interval=.02, exit_grace=.08, term_grace=.08, kill_grace=.4)
HUNG_DURING = CPU + [
    'import os,time\n'
    'if os.environ["DJINN_MONITOR_CENSUS_PHASE"] == "during": time.sleep(30)\n']


@unittest.skipUnless(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'),
                     'requires Linux pidfds; use the pinned .venv-a40-py311 Python')
class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='r9t-monitor-cpu-')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.log = self.directory / 'arm.log'

    def run_arm(self, code='import time; time.sleep(.1)', *, census=EMPTY_CENSUS,
                config=CONFIG, host_reader=monitor.host_sample):
        status = monitor.run(CPU + [code], self.log, config=config,
            census_command=census, host_reader=host_reader, lock_dir=self.directory / 'locks')
        self.events = [json.loads(line) for line in self.log.with_suffix('.events.jsonl').read_text().splitlines()]
        self.assertEqual(status, json.loads(self.log.with_suffix('.status.json').read_text()))
        self.assertEqual(status['owned_process_cleanup']['after'], [])
        self.assertEqual(status['census_processes_remaining'], [])
        return status

    def event(self, name):
        return next(row for row in self.events if row['event'] == name)

    def test_clean_child_and_worker_events_share_absolute_monotonic_anchor(self):
        code = ('import sys,subprocess\n'
            f'sys.path.insert(0, {str(Path(monitor.__file__).parent)!r})\n'
            'from monitor import emit_child_event\n'
            'emit_child_event("cohort_start")\n'
            'worker=subprocess.Popen([sys.executable,"-B","-c","import time; time.sleep(.15)"])\n'
            'emit_child_event("worker_shutdown_begin", worker_pid=worker.pid)\n'
            'worker.wait(timeout=2)\n'
            'emit_child_event("worker_exit", worker_pid=worker.pid, returncode=worker.returncode)\n'
            'emit_child_event("cohort_end")\n')
        status = self.run_arm(code)
        self.assertTrue(status['valid_capture'], status)
        self.assertEqual(status['final_gpu_census'], [])
        self.assertEqual(self.event('driver_exit')['returncode'], 0)
        child_events = [json.loads(line) for line in self.log.with_suffix('.child_events.jsonl').read_text().splitlines()]
        self.assertEqual(child_events[-2]['returncode'], 0)
        for row in self.events + child_events:
            self.assertGreaterEqual(row['monotonic_ns'], status['anchor_monotonic_ns'])
            self.assertAlmostEqual(row['t'], row['monotonic_ns'] / 1e9)
            self.assertAlmostEqual(row['elapsed_s'], (row['monotonic_ns'] - status['anchor_monotonic_ns']) / 1e9)
        starts = [r for r in self.events if r['event'] == 'census_query_start']
        ends = [r for r in self.events if r['event'] == 'census_query_end']
        self.assertEqual([r['query'] for r in starts], [r['query'] for r in ends])
        descendants = [r for r in self.events if r['event'] == 'process_exit_observed'
                       and r['identity']['pid'] == child_events[-2]['worker_pid']]
        self.assertEqual(len(descendants), 1)
        self.assertIsNone(descendants[0]['returncode'])

    def test_hung_query_does_not_disable_overall_timeout(self):
        status = self.run_arm('import time; time.sleep(30)', census=HUNG_DURING,
                              config=replace(CONFIG, timeout=.25, query_timeout=1.5))
        self.assertFalse(status['valid_capture'])
        self.assertEqual(status['failure'], 'declared arm timeout')
        start = next(r for r in self.events if r['event'] == 'census_query_start' and r['phase'] == 'during')
        self.assertLess(self.event('safety_failure')['monotonic_ns'], start['monotonic_ns'] + 1500000000)
        self.assertLess(status['elapsed_s'], 2)
        self.assertTrue(any(r['status'] == 'unknown' for r in status['queries']))
        self.assertEqual(status['final_gpu_census'], [])

    def test_hung_query_does_not_disable_host_rss_fuse(self):
        def high_rss(root, known):
            result = monitor.host_sample(root, known)
            if root is not None:
                result['rss_sum_bytes'] = 2 * monitor.GIB
            return result
        status = self.run_arm('import time; time.sleep(30)', census=HUNG_DURING,
            config=replace(CONFIG, host_rss_gib=1, query_timeout=1.5), host_reader=high_rss)
        self.assertIn('RSS safety ceiling', status['failure'])
        self.assertLess(status['elapsed_s'], 1)
        self.assertFalse(status['valid_capture'])
        self.assertTrue(any(r['phase'] == 'during' and r['status'] == 'unknown' for r in status['queries']))

    def test_hung_query_does_not_disable_host_available_fuse(self):
        def low_available(root, known):
            result = monitor.host_sample(root, known)
            if root is not None:
                result['host_mem_available_bytes'] = 0
            return result
        status = self.run_arm('import time; time.sleep(30)', census=HUNG_DURING,
            config=replace(CONFIG, min_available_gib=.1), host_reader=low_available)
        self.assertIn('MemAvailable safety floor', status['failure'])
        self.assertFalse(status['valid_capture'])

    def test_foreign_process_invalidates_without_signalling_foreign_pid(self):
        census = CPU + ['import os\n'
            'if os.environ["DJINN_MONITOR_CENSUS_PHASE"] == "during": print(str(os.getppid()) + ", 1")\n']
        status = self.run_arm('import time; time.sleep(30)', census=census)
        self.assertEqual(status['failure'], 'foreign GPU work invalidates capture')
        self.assertFalse(status['valid_capture'])
        self.assertTrue(any(row['pid'] == os.getpid() for row in self.event('census_ownership')['foreign']))
        self.assertFalse(any(r['identity']['pid'] == os.getpid()
                             for r in self.events if r['event'] == 'cleanup_signal'))

    def test_unresolved_census_pid_is_unknown_not_clean(self):
        census = CPU + ['import os\n'
            'if os.environ["DJINN_MONITOR_CENSUS_PHASE"] == "during": print("2147483647, 1")\n']
        status = self.run_arm('import time; time.sleep(30)', census=census)
        self.assertEqual(status['failure'], 'GPU process ownership unknown')
        self.assertFalse(status['valid_capture'])

    def test_final_unknown_invalidates_successful_child(self):
        census = CPU + ['import os,sys\n'
            'if os.environ["DJINN_MONITOR_CENSUS_PHASE"] == "final":\n'
            ' print("injected final error", file=sys.stderr)\n'
            ' sys.exit(7)\n']
        status = self.run_arm(census=census)
        self.assertEqual(status['returncode'], 0)
        self.assertFalse(status['valid_capture'])
        self.assertIsNone(status['final_gpu_census'])
        self.assertEqual(status['queries'][-1]['status'], 'unknown')
        self.assertIn('injected final error', self.event('census_query_error')['stderr_prefix'])

    def test_successful_child_exit_during_hung_query_does_not_erase_unknown(self):
        status = self.run_arm(census=HUNG_DURING, config=replace(CONFIG, query_timeout=.3))
        self.assertEqual(status['returncode'], 0)
        self.assertFalse(status['valid_capture'])
        self.assertIn('declared census query timeout', status['failure'])
        self.assertLess(self.event('driver_exit')['monotonic_ns'], self.event('census_query_error')['monotonic_ns'])
        self.assertEqual(status['final_gpu_census'], [])
        samples = [row for row in self.events if row['event'] == 'host_sample'
                   and self.event('driver_exit')['monotonic_ns'] < row['monotonic_ns'] < self.event('census_query_error')['monotonic_ns']]
        self.assertGreater(len(samples), 2)

    def test_unknown_preflight_does_not_launch_child(self):
        status = self.run_arm(census=CPU + ['print("malformed row")'])
        self.assertIsNone(status['returncode'])
        self.assertFalse(status['valid_capture'])
        self.assertFalse(any(row['event'] == 'driver_start' for row in self.events))
        self.assertIsNone(status['final_gpu_census'])

    def test_missing_census_executable_does_not_launch_child(self):
        status = self.run_arm(census=[str(self.directory / 'absent-census')])
        self.assertIsNone(status['returncode'])
        self.assertFalse(status['valid_capture'])
        self.assertIn('query launch failed', status['failure'])
        self.assertFalse(any(row['event'] == 'driver_start' for row in self.events))

    def test_cleanup_kills_observed_orphan_even_if_term_is_ignored(self):
        code = ('import subprocess,sys,time\n'
            'worker=subprocess.Popen([sys.executable,"-B","-c",'
            '"import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)"])\n'
            'print(worker.pid, flush=True)\n'
            'time.sleep(.15)\n')
        status = self.run_arm(code)
        self.assertFalse(status['valid_capture'])
        self.assertEqual(status['returncode'], 0)
        self.assertIn('descendants remained', status['failure'])
        pid = int(self.log.read_text().strip())
        observed = monitor.process_identity(pid)
        self.assertTrue(observed is None or observed['state'] == 'Z')
        self.assertTrue(any(row['identity']['pid'] == pid and row['signal'] == signal.SIGKILL
                            for row in self.events if row['event'] == 'cleanup_signal'))

    def test_pid_reuse_identity_mismatch_refuses_signal(self):
        child = subprocess.Popen(CPU + ['import time; time.sleep(30)'], start_new_session=True)
        try:
            identity = monitor.process_identity(child.pid)
            forged = dict(identity, start_ticks=identity['start_ticks'] + 1)
            self.assertEqual(monitor.signal_owned(forged, signal.SIGKILL), 'identity_changed_or_absent')
            self.assertIsNone(child.poll())
        finally:
            monitor.signal_owned(identity, signal.SIGKILL)
            child.wait(timeout=2)

    def test_completed_query_first_observed_after_deadline_is_unknown(self):
        query = monitor.CensusQuery(EMPTY_CENSUS, 'cpu-test', .03,
                                    monitor.Events(io.StringIO()), 1)
        try:
            query.proc.wait(timeout=2)
            time.sleep(.04)
            query.poll()
            self.assertEqual(query.proc.returncode, 0)
            self.assertEqual(query.result['status'], 'unknown')
            self.assertIsNone(query.result['processes'])
        finally:
            query.close()

    def test_completed_queries_do_not_accumulate_file_descriptors(self):
        before = len(list(Path('/proc/self/fd').iterdir()))
        counts = []
        def count_fds(root, known):
            counts.append(len(list(Path('/proc/self/fd').iterdir())))
            return monitor.host_sample(root, known)
        status = self.run_arm('import time; time.sleep(.8)', host_reader=count_fds,
                              config=replace(CONFIG, census_interval=.01))
        self.assertTrue(status['valid_capture'], status)
        self.assertGreater(len(status['queries']), 8)
        self.assertLessEqual(max(counts), before + 12)
        self.assertEqual(len(list(Path('/proc/self/fd').iterdir())), before)

    def test_host_observation_error_invalidates_and_still_cleans_up(self):
        injected = False
        def fail_once(root, known):
            nonlocal injected
            if root is not None and not injected:
                injected = True
                raise OSError('injected host observation fault')
            return monitor.host_sample(root, known)
        status = self.run_arm('import time; time.sleep(30)', host_reader=fail_once)
        self.assertFalse(status['valid_capture'])
        self.assertIn('host observation unknown', status['failure'])

    def test_zombie_leader_with_live_threads_counts_address_space_once(self):
        code = ('import threading,time,ctypes\n'
            'payload=bytearray(8*1024**2)\n'
            'for _ in range(2): threading.Thread(target=lambda: time.sleep(30)).start()\n'
            'ctypes.CDLL(None).pthread_exit(None)\n')
        child = subprocess.Popen(CPU + [code], start_new_session=True)
        identity = monitor.process_identity(child.pid)
        try:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                current = monitor.process_identity(child.pid)
                if current['state'] == 'Z':
                    break
                time.sleep(.01)
            self.assertIsNone(child.poll())
            self.assertEqual(current['state'], 'Z')
            sample = monitor.host_sample(identity, {monitor.identity_key(identity): identity})
            self.assertEqual(len(sample['processes']), 1)
            group = sample['processes'][0]
            self.assertEqual(group['pid'], child.pid)
            self.assertEqual(group['state'], 'Z')
            self.assertNotEqual(group['rss_observer']['tid'], child.pid)
            self.assertGreater(group['VmRSS'], 8 * 1024**2)
            self.assertEqual(sample['rss_sum_bytes'], group['VmRSS'])
            self.assertEqual(len([t for t in group['thread_states'] if t['state'] != 'Z']), 2)
        finally:
            monitor.signal_owned(identity, signal.SIGKILL)
            child.wait(timeout=2)

    def test_live_thread_rss_fuse_and_cleanup_work_after_leader_exit(self):
        code = ('import threading,time,ctypes\n'
            'def worker():\n'
            ' time.sleep(.08)\n'
            ' payload=bytearray(32*1024**2)\n'
            ' time.sleep(30)\n'
            'threading.Thread(target=worker).start()\n'
            'ctypes.CDLL(None).pthread_exit(None)\n')
        status = self.run_arm(code, census=HUNG_DURING,
                              config=replace(CONFIG, host_rss_gib=.025))
        self.assertFalse(status['valid_capture'])
        self.assertIn('RSS safety ceiling', status['failure'])
        self.assertTrue(any(p['state'] == 'Z' and p['VmRSS'] > .025 * monitor.GIB
            for event in self.events if event['event'] == 'host_sample' for p in event['processes']))
        self.assertTrue(any(event['event'] == 'cleanup_signal' and event['result'] == 'sent'
                            for event in self.events))


if __name__ == '__main__':
    unittest.main()
