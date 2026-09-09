"""CPU-only source/manifest/gate discrimination for R9-X prerequisite reuse."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lineage
from fleet_common import digest, seal


class SourceBindingTests(unittest.TestCase):
    def setup_files(self, directory):
        root = Path(directory)
        current, captured = root / 'current.py', root / 'capture'
        current.write_text('value = 1\n')
        captured.mkdir()
        target = captured / 'copy.py'
        target.write_text(current.read_text())
        manifest = {'files': [{'original': str(current), 'file': 'copy.py',
                               'bytes': target.stat().st_size, 'sha256': digest(target)}]}
        return current, captured, target, manifest

    def test_exact_original_and_copy_are_both_required(self):
        with tempfile.TemporaryDirectory() as directory:
            current, captured, target, manifest = self.setup_files(directory)
            result = lineage.check_source_subset(captured, manifest, [current])
            self.assertEqual(result['count'], 1)
            self.assertEqual(result['sources'], {str(current): digest(current)})
            current.write_text('value = 2\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                lineage.check_source_subset(captured, manifest, [current])

    def test_changed_copy_does_not_hide_behind_live_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            current, captured, target, manifest = self.setup_files(directory)
            target.write_text('value = 2\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                lineage.check_source_subset(captured, manifest, [current])

    def test_duplicate_missing_or_misdirected_inventory_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            current, captured, target, manifest = self.setup_files(directory)
            changes = [lambda m: m['files'].append(copy.deepcopy(m['files'][0])),
                       lambda m: m['files'][0].update(original=str(current) + '.other'),
                       lambda m: m['files'][0].update(file='../current.py'),
                       lambda m: m['files'][0].update(file=str(current)),
                       lambda m: m['files'][0].update(bytes=0)]
            for change in changes:
                altered = copy.deepcopy(manifest)
                change(altered)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    lineage.check_source_subset(captured, altered, [current])

    def test_unrelated_historical_original_need_not_match_current_source(self):
        with tempfile.TemporaryDirectory() as directory:
            current, captured, target, manifest = self.setup_files(directory)
            manifest['files'].append({'original': '/not-a-selected-file', 'file': 'unselected',
                                      'sha256': 'not-used'})
            result = lineage.check_source_subset(captured, manifest, [current])
            self.assertTrue(result['matched'])
            self.assertEqual(result['count'], 1)

    def test_runtime_inventory_checks_members_not_only_count(self):
        paths = [lineage.REPO / 'djinn' / f'dummy{i:03d}.py' for i in range(285)]
        frozen = {str(path): 'identity-to-be-source-checked' for path in paths}
        self.assertEqual(lineage.check_runtime_inventory(frozen, paths), sorted(frozen))
        changed = dict(frozen)
        changed[str(lineage.REPO / 'djinn/other.py')] = changed.pop(str(paths[-1]))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            lineage.check_runtime_inventory(changed, paths)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            lineage.check_runtime_inventory(frozen, paths[:283])


class SealTests(unittest.TestCase):
    def test_mutated_artifact_cannot_keep_a_valid_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captured = root / 'capture'
            captured.mkdir()
            payload = captured / 'raw.json'
            payload.write_text(json.dumps({'value': 1}))
            seal(captured)
            with patch.object(lineage, 'REPO', root):
                registry = lineage.Seals()
                self.assertEqual(registry.check(captured), digest(captured / 'manifest.json'))
                registry.finish()
                payload.write_text(json.dumps({'value': 2}))
                with self.assertRaises((ValueError, RuntimeError)):
                    registry.finish()

    def test_sealed_failure_capture_remains_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captured = root / 'capture'
            captured.mkdir()
            (captured / 'failure.json').write_text('{}')
            seal(captured)
            with patch.object(lineage, 'REPO', root), self.assertRaisesRegex(ValueError, 'records failure'):
                lineage.Seals().check(captured)


class ProtocolTests(unittest.TestCase):
    def test_prior_gate_failure_never_turns_into_an_empty_success(self):
        for failing in ('_r9s', '_r9w'):
            with self.subTest(failing=failing), patch.object(lineage, '_r9s', return_value={}) as s, \
                    patch.object(lineage, '_r9w', return_value={}) as w, \
                    patch.object(lineage.Seals, 'finish') as final:
                (s if failing == '_r9s' else w).side_effect = ValueError('required gate failed')
                with self.assertRaisesRegex(ValueError, 'required gate failed'):
                    lineage.prior_lineage()
                final.assert_not_called()
                if failing == '_r9s':
                    w.assert_not_called()

    def test_finish_rechecks_seals_before_qualification(self):
        with patch.object(lineage, '_r9s', return_value={}), patch.object(lineage, '_r9w', return_value={}), \
                patch.object(lineage.Seals, 'finish', side_effect=ValueError('seal changed')):
            with self.assertRaisesRegex(ValueError, 'seal changed'):
                lineage.prior_lineage()

    def test_raw_gates_and_final_seals_are_all_required(self):
        with patch.object(lineage, '_r9s', return_value={'checked': 's'}) as s, \
                patch.object(lineage, '_r9w', return_value={'checked': 'w'}) as w, \
                patch.object(lineage.Seals, 'finish') as final:
            result = lineage.prior_lineage()
        self.assertTrue(result['qualified'])
        self.assertEqual(result['gpu_acquisitions'], 0)
        self.assertEqual(result['r9s'], {'checked': 's'})
        self.assertEqual(result['r9w'], {'checked': 'w'})
        s.assert_called_once()
        w.assert_called_once()
        final.assert_called_once()


if __name__ == '__main__':
    unittest.main()
