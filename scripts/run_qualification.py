#!/usr/bin/env python3
"""Run a named explicit test roster and reject empty/skipped qualification.

Direct dependency constraints select an environment; this runner never installs
dependencies or treats a skipped hardware test as a successful gate.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
ROSTERS = ROOT / 'tests' / 'qualification'


def read_roster(name: str) -> list[str]:
    if name not in {path.stem for path in ROSTERS.glob('*.txt')}:
        raise ValueError(f'unknown qualification roster: {name}')
    entries = [line.strip() for line in (ROSTERS / f'{name}.txt').read_text().splitlines()
               if line.strip() and not line.lstrip().startswith('#')]
    if not entries or len(entries) != len(set(entries)):
        raise ValueError(f'empty or duplicate qualification roster: {name}')
    parsed = {}
    for entry in entries:
        path = Path(entry.split('::', 1)[0])
        if (path.is_absolute() or '..' in path.parts or path.parts[0] != 'tests'
                or path.suffix != '.py' or not (ROOT / path).is_file()):
            raise ValueError(f'invalid qualification test: {entry}')
        selectors = entry.split('::')[1:]
        if selectors:
            if path not in parsed:
                parsed[path] = ast.parse((ROOT / path).read_text()).body
            body = parsed[path]
            for selector in selectors:
                selected = next((node for node in body
                                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                                 and node.name == selector.split('[', 1)[0]), None)
                if selected is None:
                    raise ValueError(f'unknown qualification test selector: {entry}')
                body = selected.body
    return entries


def check_report(path: Path) -> int:
    """Require at least one completed test and no skipped/failing test cases."""
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    if not cases:
        raise ValueError('qualification collected or completed no tests')
    rejected = [case.get('name', '?') for case in cases
                if any(child.tag in {'skipped', 'failure', 'error'} for child in case)]
    if rejected or any(suite.get('errors', '0') != '0' for suite in root.iter('testsuite')):
        raise ValueError('qualification failed or skipped tests: ' + ', '.join(rejected))
    return len(cases)


def file_groups(entries: list[str]) -> list[list[str]]:
    """Keep each selector exactly once, grouping by first file occurrence."""
    groups = {}
    for entry in entries:
        groups.setdefault(entry.split('::', 1)[0], []).append(entry)
    return list(groups.values())


def merge_reports(paths: list[Path], output: Path) -> int:
    """Merge only complete successful children, refusing duplicate test IDs."""
    root = ET.Element('testsuites')
    seen = set()
    for path in paths:
        check_report(path)
        child = ET.parse(path).getroot()
        for case in child.iter('testcase'):
            identity = (case.get('classname', ''), case.get('name', ''))
            if identity in seen:
                raise ValueError(f'duplicate isolated qualification test: {identity}')
            seen.add(identity)
        suites = [child] if child.tag == 'testsuite' else list(child)
        for suite in suites:
            root.append(copy.deepcopy(suite))
    if not seen:
        raise ValueError('isolated qualification completed no tests')
    # Exclusive creation prevents an interrupted acquisition reusing old XML.
    with output.open('xb') as stream:
        ET.ElementTree(root).write(stream, encoding='utf-8', xml_declaration=True)
    return len(seen)


def run_isolated(entries: list[str], prefix: list[str], report: Path) -> int:
    """Sanitizer coverage in fresh processes; not a combined-process gate."""
    if report.exists():
        raise ValueError(f'isolated qualification report already exists: {report}')
    parts = report.with_name(report.name + '.files')
    parts.mkdir(exist_ok=False)
    manifest = {'scope': 'sanitizer_per_file_processes_not_combined_process',
                'selectors': entries, 'groups': [], 'complete': False}
    manifest_path = parts / 'manifest.json'

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    save_manifest()
    reports = []
    for index, group in enumerate(file_groups(entries)):
        child_report = parts / f'{index:03d}.xml'
        command = prefix + [sys.executable, '-B', '-m', 'pytest', '-q',
                            '-p', 'no:cacheprovider', '--strict-markers',
                            '--junitxml', str(child_report), *group]
        record = {'selectors': group, 'command': command,
                  'report': str(child_report), 'returncode': None}
        manifest['groups'].append(record)
        save_manifest()
        result = subprocess.run(command, cwd=ROOT)
        record['returncode'] = result.returncode
        save_manifest()
        if result.returncode:
            return result.returncode
        record['completed_tests'] = check_report(child_report)
        record['test_ids'] = [[case.get('classname', ''), case.get('name', '')]
                              for case in ET.parse(child_report).getroot().iter('testcase')]
        reports.append(child_report)
        save_manifest()
    manifest['completed_tests'] = merge_reports(reports, report)
    manifest['complete'] = True
    save_manifest()
    print(f'Qualified isolated sanitizer coverage: {manifest["completed_tests"]} '
          'completed tests, no skips; combined-process sanitizer coverage is not established',
          flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roster')
    parser.add_argument('--junitxml', type=Path)
    parser.add_argument('--sanitizer', choices=('memcheck', 'racecheck', 'synccheck'))
    parser.add_argument('--compute-sanitizer', default='compute-sanitizer')
    parser.add_argument('--isolate-sanitizer-files', action='store_true',
                        help='run each file in a fresh sanitizer process; narrower than combined coverage')
    args = parser.parse_args(argv)
    try:
        entries = read_roster(args.roster)
        if args.isolate_sanitizer_files and not args.sanitizer:
            raise ValueError('--isolate-sanitizer-files requires --sanitizer')
        prefix = []
        if args.sanitizer:
            sanitizer = shutil.which(args.compute_sanitizer)
            if sanitizer is None:
                raise ValueError(f'compute-sanitizer is unavailable: {args.compute_sanitizer}')
            prefix = [sanitizer, '--tool', args.sanitizer, '--error-exitcode', '99',
                      '--target-processes', 'all', '--print-session-details']
        with tempfile.TemporaryDirectory(prefix='djinn-qualification-') as temporary:
            report = args.junitxml or Path(temporary) / 'result.xml'
            report.parent.mkdir(parents=True, exist_ok=True)
            if args.isolate_sanitizer_files:
                return run_isolated(entries, prefix, report)
            # Remove stale reports before launch so a failed collection cannot
            # reuse evidence from an earlier successful run.
            report.unlink(missing_ok=True)
            command = prefix + [sys.executable, '-B', '-m', 'pytest', '-q',
                                '-p', 'no:cacheprovider', '--strict-markers',
                                '--junitxml', str(report), *entries]
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode:
                return result.returncode
            count = check_report(report)
            print(f'Qualified {args.roster}: {count} completed tests, no skips', flush=True)
        return 0
    except (ValueError, OSError, ET.ParseError) as exc:
        print(f'Qualification refused: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
