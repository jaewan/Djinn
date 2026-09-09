"""Close R9-D: source/guard continuity, preserved patches, verified copy-only backup."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
from close_packet import patch_sections
from evidence import REPO, HERE, digest, seal, snapshot, verify, write_json


def sources(path):
    return {e['original']: e for e in json.loads((path / 'source_manifest.json').read_text())['files']}


def function_source(path, names):
    tree = ast.parse(path.read_text())
    found = {node.name: ast.dump(node, include_attributes=False) for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names}
    if set(found) != set(names): raise ValueError('missing qualification helper')
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--backup', type=Path, required=True)
    a = ap.parse_args()
    base = REPO / 'artifacts/resubmission'
    approved = Path('/home/anna_yoon/djinn_evidence_backup_20260905T220838Z').resolve()
    backup = a.backup.resolve()
    if not backup.is_relative_to(approved) or backup == approved or backup.exists():
        raise ValueError('new child of the approved backup required')
    if a.out.exists(): raise FileExistsError(a.out)
    captures = sorted(p for p in base.glob('20260907_r9d_*') if p.is_dir())
    parent = base / '20260907_r9d_pilot_campaign_v1'
    campaign = json.loads((parent / 'campaign.json').read_text())
    planned = json.loads((parent / 'planned_commands.json').read_text())
    if not campaign['completed'] or campaign['captures'] != [j['capture'] for j in planned] or len(planned) != 18:
        raise ValueError('completed campaign differs from prospective commands')
    audit = base / '20260907_r9d_pilot_audit_v1'; verify(audit)
    result = json.loads((audit / 'summary.json').read_text())
    if not result['qualified'] or {x['path'] for x in result['arms']} != set(campaign['captures']):
        raise ValueError('campaign is not independently qualified')
    verify(base / '20260907_r9d_synthesis_v1')
    for gate in json.loads((parent / 'gates.json').read_text()):
        path = Path(gate['path']); verify(path)
        if digest(path / 'manifest.json') != gate['manifest_sha256']: raise ValueError('qualification gate drift')
    guard_records = []
    for logs in (base / '20260907_r9d_gpu_logs_v1', base / '20260907_r9d_pilot_gpu_logs_v1'):
        statuses = sorted(logs.glob('*.status.json'))
        if not statuses or len(statuses) != len(list(logs.glob('*.log'))): raise ValueError('unfinished guards')
        for status in statuses:
            r = json.loads(status.read_text())
            if r['failure'] is not None or r['final_gpu_census'] or not r['exclusive_host']:
                raise ValueError('contamination/cleanup/host-lock gate failed')
            if logs.name == '20260907_r9d_pilot_gpu_logs_v1' and r['returncode'] != 0:
                raise ValueError('unsuccessful pilot arm')
            guard_records.append({'path': str(status), 'returncode': r['returncode']})
        if not (logs / 'manifest.json').exists(): seal(logs)
    frozen_path = Path(campaign['captures'][0]); frozen_entries = sources(frozen_path)
    frozen = {p: e['sha256'] for p, e in frozen_entries.items() if Path(p).suffix in ('.py', '.json')}
    current_drift = [p for p, sha in frozen.items() if not Path(p).exists() or digest(p) != sha]
    if current_drift: raise ValueError('timed source changed in current tree: ' + repr(current_drift))
    continuity = []
    for path in map(Path, campaign['captures']):
        captured = sources(path)
        drift = [p for p, sha in frozen.items() if captured.get(p, {}).get('sha256') != sha]
        if drift: raise ValueError('source drift between pilot arms: ' + repr(drift))
        continuity.append({'path': str(path), 'common_files': len(frozen), 'drift': drift})
    # Main-only qualifier instrumentation grew after resident qualification;
    # assert the actually imported execution helpers did not change.
    helper_names = ('layers', 'native', 'capture', 'resume')
    helper_path = HERE / 'nnsight_qualification.py'
    functions = function_source(helper_path, helper_names)
    qualification_continuity = []
    for name in ('20260907_r9d_nn_gpt2_v2', '20260907_r9d_nn_opt_v1',
                 '20260907_r9d_nn_wire_gpt2_v1', '20260907_r9d_nn_wire_opt_v1'):
        path = base / name; entries = sources(path)
        entry = entries[str(helper_path)]
        if functions != function_source(path / entry['file'], helper_names):
            raise ValueError('NNsight execution helper changed since qualification')
        if 'wire' in name:
            for filename in ('comparison_run.py', 'nnsight_backend.py'):
                p = HERE / filename
                if entries[str(p)]['sha256'] != digest(p): raise ValueError('wire execution source drift')
        qualification_continuity.append({'path': str(path), 'unchanged_execution_helpers': list(helper_names),
            'scope': 'Execution helpers/wire driver, not an assertion that unrelated diagnostic main functions or protocol prose never changed.'})
    pre = base / '20260907_r9d_preintegration_v1'
    before = patch_sections((pre / 'tracked.patch').read_text())
    after = patch_sections(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO, text=True))
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    if not set(changed) <= {'DJINN_RESUBMISSION_MASTER_PLAN.md'}:
        raise ValueError('unexpected tracked edit during R9-D: ' + repr(changed))
    if not (parent / 'manifest.json').exists(): seal(parent)
    for capture in captures: verify(capture)
    # Read-only final census. Prior guards cover every acquisition's lifetime.
    census = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                     '--format=csv,noheader'], text=True)
    if census.strip(): raise ValueError('GPU no longer idle; no process terminated by closure')
    out = snapshot(a.out)
    write_json(out / 'closure.json', {'packet': 'R9-D', 'runtime_changed': False,
        'changed_tracked_patches': changed, 'other_tracked_patches_preserved': True,
        'pilot_source_continuity': continuity, 'current_execution_source_drift': current_drift,
        'qualification_execution_continuity': qualification_continuity,
        'guard_records': guard_records, 'final_gpu_census': [],
        'backup': str(backup), 'independent_storage_replication': False,
        'inputs': [{'path': str(p), 'manifest_sha256': digest(p / 'manifest.json')} for p in captures]})
    seal(out)
    backup.mkdir(parents=True, exist_ok=False)
    entries = []
    for capture in captures + [out]:
        target = backup / capture.resolve().relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copytree(capture, target); verify(target)
        if digest(capture / 'manifest.json') != digest(target / 'manifest.json'): raise ValueError('backup identity mismatch')
        entries.append({'source': str(capture), 'copy': str(target), 'manifest_sha256': digest(target / 'manifest.json')})
    write_json(backup / 'BACKUP_RECEIPT.json', {'verified': True, 'copy_only': True, 'captures': entries})
    print(json.dumps({'copied_captures': len(entries), 'pilot_common_files': len(frozen),
        'other_tracked_patches_preserved': True, 'runtime_changed': False,
        'receipt': str(backup / 'BACKUP_RECEIPT.json')}))
    return 0


if __name__ == '__main__': raise SystemExit(main())
