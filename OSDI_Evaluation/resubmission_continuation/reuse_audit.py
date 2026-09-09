"""Reconstruct incremental R9 integration from preserved stages, not HEAD's huge diff."""
import argparse
import difflib
import json
from pathlib import Path
import re
import subprocess
from evidence import REPO, snapshot, seal, verify, digest, write_json

STAGES = (
    ('continuation_integration', '20260907_r9_2_preintegration_v1', '20260907_r9_2_completion_v1'),
    ('region_integration', '20260907_r9_3_preintegration_v1', '20260907_r9_3_public_v2'))


def sources(path):
    verify(path)
    return {str(Path(x['original']).relative_to(REPO)): x for x in json.loads((path / 'source_manifest.json').read_text())['files']
            if Path(x['original']).is_relative_to(REPO) and str(Path(x['original']).relative_to(REPO)).startswith('djinn/')}


def tracked_reconstruction(capture, path):
    head = json.loads((capture / 'source_manifest.json').read_text())['head']
    base = subprocess.run(['git', 'show', head + ':' + path], cwd=REPO, capture_output=True, text=True)
    if base.returncode: return None
    original = base.stdout.splitlines(True)
    patch = (capture / 'tracked.patch').read_text()
    prefix = 'diff --git a/' + path + ' b/' + path + '\n'
    sections = re.split(r'(?=^diff --git )', patch, flags=re.MULTILINE)
    section = [s for s in sections if s.startswith(prefix)]
    if not section: return base.stdout
    if len(section) != 1 or 'GIT binary patch' in section[0]: raise ValueError('unsupported patch')
    output, cursor, active, old_consumed, new_consumed = [], 0, False, 0, 0
    old_count = new_count = 0
    for line in section[0].splitlines(True):
        match = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
        if match:
            if active and (old_consumed, new_consumed) != (old_count, new_count): raise ValueError('hunk count mismatch')
            start = int(match[1]) - 1; old_count = int(match[2] or 1); new_count = int(match[4] or 1)
            if old_count == 0: start += 1
            if start < cursor: raise ValueError('overlapping hunks')
            output.extend(original[cursor:start]); cursor = start; old_consumed = new_consumed = 0; active = True
        elif active and line[:1] in (' ', '-', '+'):
            if line[0] in (' ', '-'):
                if cursor >= len(original) or original[cursor] != line[1:]: raise ValueError('patch context differs')
                cursor += 1; old_consumed += 1
            if line[0] in (' ', '+'): output.append(line[1:]); new_consumed += 1
        elif active and line.startswith('\\'): raise ValueError('no-newline patch needs explicit adapter')
    if not active or (old_consumed, new_consumed) != (old_count, new_count): raise ValueError('incomplete hunk')
    return ''.join(output + original[cursor:])


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); out = snapshot(a.out, [REPO / name for name in (
        'djinn/handlers/agent_handler.py', 'djinn/server/multi_tenant/kv_session_manager.py',
        'djinn/server/host_swap_pool_v2.py', 'djinn/server/session_manager.py')])
    report = []
    for name, before_name, after_name in STAGES:
        before, after = [REPO / 'artifacts/resubmission' / n for n in (before_name, after_name)]
        old, new = sources(before), sources(after); rows = []; patches = []
        for path in sorted(set(old) | set(new)):
            values = []
            for label, capture, mapping in [('before', before, old), ('after', after, new)]:
                recovered = tracked_reconstruction(capture, path)
                copied = (capture / mapping[path]['file']).read_text() if path in mapping else None
                if copied is not None and recovered is not None and copied != recovered:
                    raise ValueError('tracked reconstruction differs from executed copy: ' + path)
                value = copied if copied is not None else recovered
                values.append(value)
                if value is not None:
                    target = out / 'reconstructed' / name / label / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('x') as f: f.write(value)
            left, right = values
            known = left is not None and right is not None
            lines = list(difflib.unified_diff(left.splitlines(True), right.splitlines(True),
                fromfile=before_name + '/' + path, tofile=after_name + '/' + path)) if known else []
            rows.append({'path': path, 'before_captured': path in old, 'after_captured': path in new,
                'before_sha256': old.get(path, {}).get('sha256'), 'after_sha256': new.get(path, {}).get('sha256'),
                'both_states_reconstructed': known,
                'changed': left != right if known else None,
                'added_lines': sum(l.startswith('+') and not l.startswith('+++') for l in lines) if known else None,
                'removed_lines': sum(l.startswith('-') and not l.startswith('---') for l in lines) if known else None})
            patches.extend(lines)
        with (out / (name + '.patch')).open('x') as f: f.writelines(patches)
        report.append({'name': name, 'before': str(before), 'before_manifest_sha256': digest(before / 'manifest.json'),
            'after': str(after), 'after_manifest_sha256': digest(after / 'manifest.json'), 'files': rows})
    write_json(out / 'summary.json', {'stages': report,
        'scope': 'Source provenance and integration delta, not developer productivity, runtime reachability or novelty proof. Uncaptured files are explicitly unknown, not zero work.'})
    seal(out)
    print(json.dumps({s['name']: [r['path'] for r in s['files'] if r['changed']] for s in report}))


if __name__ == '__main__': main()
