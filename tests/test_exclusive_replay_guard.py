"""CPU-only exclusion, portability and failure-custody checks."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from OSDI_Evaluation.resubmission_pilot import run_guarded as guard


class ExclusiveGuardTests(unittest.TestCase):
    def test_device_identity_and_mig_refuse(self):
        for row in ('GPU-ab, NVIDIA H100, 580, 81920, Enabled',
                    'GPU-cd, NVIDIA H100, 580, 81920, Disabled'):
            with self.subTest(row=row), patch.object(guard, 'query', return_value=[row]):
                with self.assertRaises(RuntimeError):
                    guard.device_snapshot('GPU-ab')

    def test_query_is_bounded(self):
        with patch.object(guard.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='')) as run:
            guard.census()
        self.assertEqual(run.call_args.kwargs['timeout'], 10)
        self.assertTrue(run.call_args.kwargs['check'])

    def invoke(self, directory, census, command=None, timeout='10'):
        base = Path(directory)
        argv = ['guard', '--log', str(base/'run.log'), '--lock-dir', str(base/'locks'),
                '--hf-hub-cache', str(base), '--gpu-uuid', 'GPU-ab', '--exclusive-host',
                '--timeout', timeout, '--'] + (command or [sys.executable, '-c', 'pass'])
        with patch.object(sys, 'argv', argv), patch.object(guard, 'census', side_effect=census), \
             patch.object(guard, 'device_snapshot', return_value={'uuid': 'GPU-ab'}):
            code = guard.main()
        return code, json.loads((base/'run.status.json').read_text())

    def test_competing_process_refuses_before_spawn_and_preserves_receipt(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(guard.subprocess, 'Popen') as spawn:
            code, status = self.invoke(directory, lambda: [{'pid': 999, 'memory_mib': '1'}])
            self.assertEqual(code, 1)
            spawn.assert_not_called()
            self.assertIn('before launch', status['failure'])
            self.assertEqual(status['peer_termination_attempts'], 0)

    def test_host_cache_uuid_and_offline_environment_reach_child(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory)/'env.json')
            script = 'import json,os;json.dump({k:os.environ[k] for k in ("HF_HUB_CACHE","CUDA_VISIBLE_DEVICES","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")},open('+repr(output)+',"w"))'
            code, status = self.invoke(directory, lambda: [], [sys.executable, '-c', script])
            self.assertEqual(code, 0)
            self.assertTrue(status['group_cleanup']['cleanup_complete'])
            env = json.loads(Path(output).read_text())
            self.assertEqual(env['HF_HUB_CACHE'], directory)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-ab')
            self.assertEqual(env['TRANSFORMERS_OFFLINE'], '1')

    def test_timeout_terminates_owned_child(self):
        with tempfile.TemporaryDirectory() as directory:
            code, status = self.invoke(directory, lambda: [],
                [sys.executable, '-c', 'import time;time.sleep(30)'], timeout='.01')
            self.assertEqual(code, 1)
            self.assertIn('TimeoutError', status['failure'])
            self.assertTrue(status['group_cleanup']['cleanup_complete'])

    def test_foreign_arrival_invalidates_without_terminating_peer(self):
        peer = subprocess.Popen(['sleep', '30'])
        try:
            with tempfile.TemporaryDirectory() as directory:
                samples = iter([[], [{'pid': peer.pid, 'memory_mib': '1'}], []])
                code, status = self.invoke(directory, lambda: next(samples),
                    [sys.executable, '-c', 'import time;time.sleep(30)'])
                self.assertEqual(code, 1)
                self.assertIn('foreign CUDA', status['failure'])
                self.assertIsNone(peer.poll())
                self.assertTrue(status['group_cleanup']['cleanup_complete'])
        finally:
            peer.terminate()
            peer.wait(timeout=5)

    def test_final_census_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = iter([[], [], subprocess.TimeoutExpired('nvidia-smi', 3)])
            def census():
                value = next(samples)
                if isinstance(value, Exception):
                    raise value
                return value
            code, status = self.invoke(directory, census)
            self.assertEqual(code, 1)
            self.assertIn('final GPU census/identity unknown', status['failure'])
            self.assertIsNone(status['final_gpu_census'])

    def test_existing_resource_lock_refuses_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            locks = Path(directory)/'locks'
            locks.mkdir()
            with (locks/'gpu0.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    self.invoke(directory, lambda: [])
            self.assertFalse((Path(directory)/'run.log').exists())

    def test_nonfinite_timeout_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.invoke(directory, lambda: [], timeout='nan')

    def test_cleanup_reaps_group_even_after_leader_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            script = 'import subprocess;subprocess.Popen(["sleep","30"])'
            child = subprocess.Popen([sys.executable, '-c', script], start_new_session=True)
            try:
                child.wait(timeout=5)
                receipt = guard.stop_owned_group(child)
                self.assertTrue(receipt['cleanup_complete'])
                self.assertEqual(receipt['active_remaining'], [])
            finally:
                try:
                    os.killpg(child.pid, 9)
                except ProcessLookupError:
                    pass


if __name__ == '__main__':
    unittest.main()
