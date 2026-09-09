import json
from pathlib import Path
import tempfile
import unittest

from close_packet import inventory, runtime_patch, verify


class PreservationTests(unittest.TestCase):
    def test_manifest_detects_bytes_and_extra_files(self):
        with tempfile.TemporaryDirectory(prefix='djinn-r7-manifest-') as directory:
            root=Path(directory);p=root/'raw.json';p.write_text('{"value":1}')
            (root/'MANIFEST.json').write_text(json.dumps({'files':inventory(root)}))
            self.assertEqual(verify(root),1)
            p.write_text('{"value":2}')
            with self.assertRaises(ValueError):verify(root)
            p.write_text('{"value":1}');(root/'extra.json').write_text('{}')
            with self.assertRaises(ValueError):verify(root)
    def test_runtime_change_check_excludes_plan_only(self):
        runtime='diff --git a/djinn/a.py b/djinn/a.py\n+code\n'
        self.assertEqual(runtime_patch(runtime),runtime_patch(runtime+'diff --git a/plan.md b/plan.md\n+plan\n'))
        self.assertNotEqual(runtime_patch(runtime),runtime_patch(runtime.replace('+code','+different')))


if __name__=='__main__':unittest.main()
