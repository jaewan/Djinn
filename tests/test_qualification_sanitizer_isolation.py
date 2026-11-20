"""Isolated sanitizer evidence must cover unchanged selectors without reuse."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_qualification.py'
spec = importlib.util.spec_from_file_location('isolated_qualification_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def write_report(path, name, outcome=''):
    path.write_text('<testsuites><testsuite errors="0">'
                    f'<testcase classname="tests.sample" name="{name}">{outcome}</testcase>'
                    '</testsuite></testsuites>')


def test_grouping_preserves_exact_selectors_and_first_file_order():
    entries = ['tests/a.py::test_one[x]', 'tests/b.py', 'tests/a.py::test_two']
    assert runner.file_groups(entries) == [
        ['tests/a.py::test_one[x]', 'tests/a.py::test_two'], ['tests/b.py']]


@pytest.mark.parametrize('kind', ['skipped', 'failure', 'error'])
def test_aggregate_refuses_child_failure_or_skip(tmp_path, kind):
    child, result = tmp_path / 'child.xml', tmp_path / 'result.xml'
    write_report(child, 'bad', f'<{kind}/>')
    with pytest.raises(ValueError):
        runner.merge_reports([child], result)
    assert not result.exists()


def test_aggregate_refuses_duplicate_ids_and_stale_output(tmp_path):
    first, second, result = [tmp_path / name for name in ('a.xml', 'b.xml', 'result.xml')]
    write_report(first, 'same')
    write_report(second, 'same')
    with pytest.raises(ValueError, match='duplicate'):
        runner.merge_reports([first, second], result)
    assert not result.exists()
    write_report(second, 'different')
    assert runner.merge_reports([first, second], result) == 2
    frozen = result.read_bytes()
    with pytest.raises(FileExistsError):
        runner.merge_reports([first, second], result)
    assert result.read_bytes() == frozen


def test_isolated_runner_preserves_commands_and_exact_completed_ids(tmp_path, monkeypatch):
    calls = []

    def run(command, cwd):
        calls.append(command)
        report = Path(command[command.index('--junitxml') + 1])
        write_report(report, 'file_' + str(len(calls)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, 'run', run)
    report = tmp_path / 'result.xml'
    entries = ['tests/a.py::test_one', 'tests/b.py::test_two', 'tests/a.py::test_three']
    prefix = ['sanitizer', '--target-processes', 'all']
    assert runner.run_isolated(entries, prefix, report) == 0
    assert len(calls) == 2
    assert all(command[:len(prefix)] == prefix for command in calls)
    assert calls[0][-2:] == [entries[0], entries[2]]
    assert calls[1][-1:] == [entries[1]]
    manifest = json.loads((tmp_path / 'result.xml.files/manifest.json').read_text())
    assert manifest['selectors'] == entries
    assert manifest['complete'] is True and manifest['completed_tests'] == 2
    assert [group['test_ids'] for group in manifest['groups']] == [
        [['tests.sample', 'file_1']], [['tests.sample', 'file_2']]]
    assert runner.check_report(report) == 2
    with pytest.raises(ValueError, match='already exists'):
        runner.run_isolated(entries, prefix, report)
    assert len(calls) == 2


def test_failed_child_keeps_evidence_and_cannot_be_reused(tmp_path, monkeypatch):
    def fail(command, cwd):
        write_report(Path(command[command.index('--junitxml') + 1]), 'bad', '<failure/>')
        return SimpleNamespace(returncode=99)

    monkeypatch.setattr(runner.subprocess, 'run', fail)
    report = tmp_path / 'result.xml'
    assert runner.run_isolated(['tests/a.py'], ['sanitizer'], report) == 99
    assert not report.exists()
    parts = tmp_path / 'result.xml.files'
    assert (parts / '000.xml').exists()
    manifest = json.loads((parts / 'manifest.json').read_text())
    assert manifest['complete'] is False
    assert manifest['groups'][0]['returncode'] == 99
    with pytest.raises(FileExistsError):
        runner.run_isolated(['tests/a.py'], ['sanitizer'], report)


def test_isolation_without_sanitizer_refuses_before_launch(monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'run', lambda *args, **kwargs: pytest.fail('launched'))
    assert runner.main(['gpu', '--isolate-sanitizer-files']) == 2
