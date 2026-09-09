"""Temporary-tree custody tests; all repository/GPU/lock interactions are mocked."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import close_r9s as closure


class ClosureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='r9s-closure-test-')
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.repo = base / 'repo'
        self.here = self.repo / 'OSDI_Evaluation/resubmission_fleet'
        self.root = self.repo / 'artifacts/resubmission/20260908_r9s'
        self.approved = base / 'approved'
        for directory in (self.here, self.root, self.approved, self.repo / 'djinn'):
            directory.mkdir(parents=True, exist_ok=True)
        self.backup = self.approved / 'fresh'
        self.state = {'head': 'fixture-head', 'patch': ''}
        self.patchers = [patch.object(closure, name, value) for name, value in (
            ('REPO', self.repo), ('HERE', self.here), ('APPROVED', self.approved),
            ('RUNTIME_COUNT', 2), ('git_state', lambda: dict(self.state)),
            ('resource_locks', nullcontext), ('gpu_census', lambda: []), ('capture', self.capture))]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        runtime = []
        for name in ('one.py', 'two.py'):
            path = self.repo / 'djinn' / name
            path.write_text('# unchanged runtime\n')
            runtime.append({'original': str(path), 'sha256': closure.digest(path)})
        fixtures = self.root / 'fixtures_v1'
        fixtures.mkdir()
        closure.write_json(fixtures / 'source_manifest.json', {'head': self.state['head'], 'files': runtime})
        (fixtures / 'tracked.patch').write_text('')
        closure.write_json(fixtures / 'fixture.json', {'cases': ['a', 'b']})
        closure.seal(fixtures)
        self.add_capture('passed_v1', {'qualified': True})
        self.add_capture('failed_v1', {'error': 'preserved model/reference failure'})
        self.launcher('passed', code=0)
        self.launcher('failed', code=2)
        closure.write_json(self.root / 'stage_config.json', {'selected': 'bounded'})
        (self.root / 'attempts.jsonl').write_text('{"attempt":"failed","started":true}\n')

    def capture(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        closure.write_json(path / 'source_manifest.json', {'test_capture': True})
        return path

    def add_capture(self, name, value):
        path = self.root / name
        path.mkdir()
        closure.write_json(path / 'result.json', value)
        closure.seal(path)
        return path

    def launcher(self, name, code=0, failure=None):
        status = {'command': ['python', 'driver.py'], 'returncode': code, 'failure': failure,
                  'final_gpu_census': [], 'owned_process_cleanup': {'before': [], 'after': []}}
        closure.write_json(self.root / (name + '.status.json'), status)
        (self.root / (name + '.log')).write_text('preserved complete log\n')
        (self.root / (name + '.census.jsonl')).write_text('{"processes":[],"foreign":[]}\n')

    def test_copy_only_closure_preserves_failed_and_flat_inputs(self):
        before = closure.inventory(self.root)
        record = closure.close(self.root, self.backup)
        self.assertTrue(record['backup_verified'])
        self.assertEqual(record['capture_count'], 5)
        self.assertEqual(record['launcher_status_count'], 2)
        self.assertEqual(record['launcher_status_class_counts'], {'completed_zero_exit': 1, 'failed_or_incomplete': 1})
        self.assertFalse(record['all_recorded_launchers_zero_exit'])
        self.assertFalse(record['scientific_success_inferred'])
        self.assertEqual(before, closure.inventory(self.root, exclude=('run_records_v1', 'closure_v1')))
        records = self.root / 'run_records_v1'
        self.assertEqual((records / 'flat/stage_config.json').read_bytes(), (self.root / 'stage_config.json').read_bytes())
        self.assertEqual((records / 'flat/attempts.jsonl').read_bytes(), (self.root / 'attempts.jsonl').read_bytes())
        local = self.here / closure.RECORD_NAME
        self.assertEqual(local.read_bytes(), (self.backup / closure.RECORD_NAME).read_bytes())
        receipt = json.loads((self.backup / 'BACKUP_RECEIPT.json').read_text())
        for row in receipt['captures']:
            closure.verify(row['copy'])
            self.assertEqual(closure.digest(Path(row['source']) / 'manifest.json'), row['manifest_sha256'])

    def test_unsealed_interrupted_directory_is_archived_without_amendment(self):
        partial = self.root / 'interrupted_attempt'
        partial.mkdir()
        (partial / 'partial_events.jsonl').write_text('{"response_delivered":true}\n')
        (partial / 'empty').mkdir()
        record = closure.close(self.root, self.backup)
        self.assertEqual(record['unsealed_originals_archived'], 1)
        self.assertFalse((partial / 'manifest.json').exists())
        copied = self.root / 'run_records_v1/unsealed_originals/interrupted_attempt'
        self.assertEqual(closure._file_rows(copied), closure._file_rows(partial))
        self.assertTrue((copied / 'empty').is_dir())

    def test_malformed_missing_status_and_foreign_census_are_preserved_and_classified(self):
        (self.root / 'broken.status.json').write_text('{interrupted JSON')
        (self.root / 'orphan.log').write_text('launcher interrupted')
        (self.root / 'failed.census.jsonl').write_text('{"processes":[],"foreign":[{"pid":17}]}\ninvalid\n')
        record = closure.close(self.root, self.backup)
        self.assertEqual(record['launcher_status_class_counts']['unreadable_status'], 1)
        data = json.loads((self.root / 'run_records_v1/run_records.json').read_text())['launcher_classification']
        self.assertTrue(any(row['stem'] == 'orphan' for row in data['incomplete_launcher_record_groups']))
        census = next(row for row in data['censuses'] if row['file'] == 'failed.census.jsonl')
        self.assertEqual(census['foreign_samples'], 1)
        self.assertEqual(len(census['malformed_samples']), 1)
        self.assertFalse(record['all_recorded_launchers_zero_exit'])

    def test_refuse_existing_record_or_backup(self):
        marker = self.here / closure.RECORD_NAME
        marker.write_text('preexisting user record')
        with self.assertRaises(FileExistsError):
            closure.close(self.root, self.backup)
        self.assertEqual(marker.read_text(), 'preexisting user record')
        self.assertFalse(self.backup.exists())
        another = self.approved / 'already-there'
        another.mkdir()
        with self.assertRaises(ValueError):
            closure.close(self.root, another)

    def test_live_gpu_or_lock_failure_prevents_closure(self):
        with patch.object(closure, 'gpu_census', lambda: [{'pid': 123}]):
            with self.assertRaises(ValueError):
                closure.close(self.root, self.backup)
        self.assertFalse((self.root / 'run_records_v1').exists())
        self.assertFalse(self.backup.exists())

    def test_runtime_inventory_content_and_head_must_match(self):
        path = self.repo / 'djinn/one.py'
        path.write_text('# changed\n')
        with self.assertRaises(ValueError):
            closure.verify_scope(self.root / 'fixtures_v1')
        path.write_text('# unchanged runtime\n')
        self.state['head'] = 'other-head'
        with self.assertRaises(ValueError):
            closure.verify_scope(self.root / 'fixtures_v1')
        self.state['head'] = 'fixture-head'
        (self.repo / 'djinn/extra.py').write_text('# new\n')
        with self.assertRaises(ValueError):
            closure.verify_scope(self.root / 'fixtures_v1')

    def test_only_master_plan_tracked_patch_delta_is_allowed(self):
        def changed(path):
            return f'diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+new\n'
        self.state['patch'] = changed('DJINN_RESUBMISSION_MASTER_PLAN.md')
        self.assertEqual(closure.verify_scope(self.root / 'fixtures_v1')['tracked_patch_changes_since_fixtures'],
                         ['DJINN_RESUBMISSION_MASTER_PLAN.md'])
        self.state['patch'] += changed('preexisting.txt')
        with self.assertRaises(ValueError):
            closure.verify_scope(self.root / 'fixtures_v1')

    def test_path_escape_and_symlink_are_refused(self):
        with self.assertRaises(ValueError):
            closure.close(self.root, self.approved.parent / 'outside')
        (self.root / 'foreign-link').symlink_to(self.approved)
        with self.assertRaises(ValueError):
            closure.close(self.root, self.backup)
        self.assertFalse(self.backup.exists())

    def test_changed_input_during_copy_never_publishes_closure_record(self):
        original_capture = self.capture
        def changing_capture(path):
            result = original_capture(path)
            if Path(path).name == 'closure_v1':
                (self.root / 'attempts.jsonl').write_text('new attempt appeared\n')
            return result
        with patch.object(closure, 'capture', changing_capture):
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                closure.close(self.root, self.backup)
        self.assertFalse((self.here / closure.RECORD_NAME).exists())

    def test_copy_corruption_never_publishes_closure_record(self):
        real_copy = closure.shutil.copytree
        def corrupting_copy(source, destination, *args, **kwargs):
            result = real_copy(source, destination, *args, **kwargs)
            if Path(source).name == 'passed_v1':
                (Path(destination) / 'result.json').write_text('corrupt')
            return result
        with patch.object(closure.shutil, 'copytree', corrupting_copy):
            with self.assertRaises(ValueError):
                closure.close(self.root, self.backup)
        self.assertFalse((self.here / closure.RECORD_NAME).exists())


if __name__ == '__main__':
    unittest.main()
