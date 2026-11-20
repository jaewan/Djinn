"""Qualification refuses absent tooling, empty collection and skipped gates."""
import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_qualification.py'
spec = importlib.util.spec_from_file_location('djinn_qualification_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize('body', [
    '<testsuites><testsuite tests="0"/></testsuites>',
    '<testsuites><testsuite errors="1"><testcase name="collection"/></testsuite></testsuites>',
    '<testsuites><testsuite><testcase name="hardware"><skipped/></testcase></testsuite></testsuites>',
    '<testsuites><testsuite><testcase name="bad"><failure/></testcase></testsuite></testsuites>',
])
def test_report_rejects_empty_failed_or_skipped_gate(tmp_path, body):
    path = tmp_path / 'result.xml'
    path.write_text(body)
    with pytest.raises(ValueError):
        runner.check_report(path)


def test_report_accepts_completed_gate(tmp_path):
    path = tmp_path / 'result.xml'
    path.write_text('<testsuites><testsuite><testcase name="hardware"/></testsuite></testsuites>')
    assert runner.check_report(path) == 1


def test_missing_sanitizer_refuses_before_test_launch(monkeypatch):
    monkeypatch.setattr(runner.shutil, 'which', lambda name: None)
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **kw: pytest.fail('launched without sanitizer'))
    assert runner.main(['gpu', '--sanitizer', 'memcheck']) == 2


def test_all_declared_rosters_name_existing_tests():
    for path in runner.ROSTERS.glob('*.txt'):
        assert runner.read_roster(path.stem)
