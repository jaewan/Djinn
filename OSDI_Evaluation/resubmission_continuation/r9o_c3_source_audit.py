"""R9-O bounded source-history inventory, not a semantic or productivity test.

Verify complete selected captures with the existing manifest verifier, then
compare copied source bytes and AST definitions. A missing earlier copy means
NOT_CAPTURED, never that the file did not exist. No runtime/provider imports.
"""
import ast
import hashlib
import json
from pathlib import Path

from evidence import REPO, digest, seal, snapshot, verify, write_json


STAGES = (
    ('before_heads', '20260908_r9j_preintegration_v1'),
    ('heads_measured', '20260908_r9j_confirmation_djinn_all_b0_v1'),
    ('growing_closed', '20260908_r9l_closure_v1'),
    ('placement_closed', '20260908_r9n_completion_v1'),
    ('assessment_start', '20260908_r9o_prework_v1'),
)
PATHS = (
    'djinn/core/model_execution_serializer.py',
    'djinn/server/continuation_contract.py',
    'djinn/server/continuation_executor.py',
    'djinn/server/head_continuation.py',
    'djinn/server/persistent_state_store.py',
    'djinn/server/hybrid_executor.py',
    'djinn/server/server.py',
    'djinn/server/gpu_reservation.py',
    'djinn/server/gpu_serialization.py',
    'djinn/backend/runtime/weight_hooks.py',
    'djinn/backend/runtime/weight_streamer.py',
    'djinn/backend/runtime/ring_buffer.py',
) + tuple('OSDI_Evaluation/resubmission_continuation/' + name for name in (
    'nnsight_backend.py', 'head_nnsight_backend.py', 'head_service.py',
    'improved_nnsight_backend.py', 'residency_nnsight_backend.py',
    'nnsight_qualification.py', 'wavefront_nnsight.py', 'comparison_run.py',
))


def definitions(source):
    """Names, locations and normalized ASTs; equality is not semantic proof."""
    result = {}

    def walk(nodes, prefix=''):
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if name in result:
                    raise ValueError('ambiguous definition: ' + name)
                result[name] = {
                    'line': node.lineno, 'end_line': node.end_lineno,
                    'ast_sha256': hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
                }
                if isinstance(node, ast.ClassDef):
                    walk(node.body, name + '.')

    walk(ast.parse(source).body)
    return result


def read_stage(name, directory):
    root = REPO / 'artifacts/resubmission' / directory
    manifest = verify(root)
    entries = json.loads((root / 'source_manifest.json').read_text())['files']
    by_original = {entry['original']: entry for entry in entries}
    if len(by_original) != len(entries):
        raise ValueError('duplicate source original')
    selected = {}
    for relative in PATHS:
        entry = by_original.get(str(REPO / relative))
        if entry is None:
            selected[relative] = {'status': 'NOT_CAPTURED'}
            continue
        copied = root / entry['file']
        if not copied.resolve().is_relative_to(root.resolve()):
            raise ValueError('escaping copied source')
        if digest(copied) != entry['sha256'] or copied.stat().st_size != entry['bytes']:
            raise ValueError('source-manifest disagreement: ' + relative)
        selected[relative] = {'status': 'COPIED', 'file': str(copied.relative_to(REPO)),
            'sha256': entry['sha256'], 'definitions': definitions(copied.read_text())}
    return {'stage': name, 'capture': directory, 'manifest_sha256': digest(root / 'manifest.json'),
            'verified_capture_files': len(manifest['files']), 'sources': selected}


def compare(left, right):
    rows = {}
    for relative in PATHS:
        a, b = left['sources'][relative], right['sources'][relative]
        if a['status'] != 'COPIED' or b['status'] != 'COPIED':
            rows[relative] = {'status': 'INCOMPLETE_CAPTURE', 'before': a['status'], 'after': b['status']}
            continue
        old, new = a['definitions'], b['definitions']
        rows[relative] = {
            'status': 'UNCHANGED' if a['sha256'] == b['sha256'] else 'CHANGED',
            'changed_definitions': sorted(k for k in old.keys() & new.keys()
                if old[k]['ast_sha256'] != new[k]['ast_sha256']),
            'added_definitions': sorted(new.keys() - old.keys()),
            'removed_definitions': sorted(old.keys() - new.keys()),
            'unchanged_definitions': sorted(k for k in old.keys() & new.keys()
                if old[k]['ast_sha256'] == new[k]['ast_sha256']),
        }
    return {'before': left['stage'], 'after': right['stage'], 'files': rows}


def main():
    stages = [read_stage(*stage) for stage in STAGES]
    prework = REPO / 'artifacts/resubmission/20260908_r9o_prework_v1'
    old = json.loads((prework / 'scope.json').read_text())['runtime']
    current = {str(p.relative_to(REPO)): digest(p) for p in sorted((REPO / 'djinn').rglob('*.py'))}
    if old != current:
        raise ValueError('runtime changed during source-only assessment')
    result = {'schema': 'r9o-c3-source-audit/1', 'stages': stages,
        'comparisons': [compare(a, b) for a, b in zip(stages, stages[1:])],
        'runtime_unchanged_from_prework': len(current),
        'limits': ['Copied-source/AST comparison only; not executed-behavior equivalence.',
                   'Missing copies do not establish historical absence.',
                   'No effort, LOC, novel capability, comparative value or performance conclusion.']}
    out = snapshot(REPO / 'artifacts/resubmission/20260908_r9o_source_audit_v1')
    write_json(out / 'source_audit.json', result)
    seal(out)
    verify(out)
    print(json.dumps({'output': str(out), 'stages_verified': len(stages),
                      'runtime_unchanged': len(current)}))


if __name__ == '__main__':
    main()
