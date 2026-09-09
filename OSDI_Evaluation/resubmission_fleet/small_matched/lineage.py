"""Read-only prerequisite lineage for the single R9-X comparison block.

Reopens selected R9-W physical/admission witnesses and the R9-S long-context
native/incumbent numerical controls. No experiment is launched or original
capture rewritten. Current Djinn is bound to W's285 sources, not S's historical
283-source runtime. S contributes unchanged baseline/oracle lineage, not timing.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path.insert(0, str(FLEET))
from fleet_common import REPO, digest, identity, verify

W = REPO / 'artifacts/resubmission/20260909_r9w'
S = REPO / 'artifacts/resubmission/20260908_r9s'
W_AUDITS = {'small': 'small_audit_v2', 'fleet': 'fleet_audit_v1', 'pressure': 'pressure_audit_v2'}
W_SOURCES = [FLEET / relative for relative in (
    'public_resource_gate/shutdown.py', 'public_resource_gate/pressure.py',
    'public_resource_gate/public_gate.py', 'quick_pilot/monitor.py', 'public_fleet.py',
    'service_projection/reduce_smoke.py', 'resource_lifecycle/audit.py')]
S_SOURCES = [FLEET / name for name in ('fleet_common.py', 'r9s_incumbent.py',
    'r9s_histories.py', 'r9s_oracle.py', 'r9s_reference.py', 'r9s_stage_gate.py')]
S_SOURCES.append(REPO / 'OSDI_Evaluation/resubmission_continuation/evidence.py')


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_source_subset(capture, manifest, required):
    """Require live originals and contained source copies, not a matching count.

    An extra unrelated original in a historical capture is not required to equal
    today's code. Every selected original must exist exactly once and be bound.
    """
    capture = Path(capture).resolve()
    entries = manifest.get('files')
    require(type(entries) is list and entries, 'missing source inventory')
    original_names = [row.get('original') for row in entries if type(row) is dict]
    require(len(original_names) == len(entries) and len(set(original_names)) == len(original_names),
            'duplicate or malformed source originals')
    indexed = {row['original']: row for row in entries}
    checked = {}
    for original in sorted(set(Path(path).resolve() for path in required)):
        row = indexed.get(str(original))
        require(type(row) is dict, 'selected qualified source missing: ' + str(original))
        name = row.get('file')
        require(type(name) is str and not Path(name).is_absolute(), 'invalid source copy name')
        copy = (capture / name).resolve()
        require(copy.is_relative_to(capture) and copy.is_file(), 'missing or escaping executed source')
        require(original.is_file() and digest(original) == row.get('sha256') == digest(copy),
                'selected qualified source changed: ' + str(original))
        if 'bytes' in row:
            require(type(row['bytes']) is int and row['bytes'] == copy.stat().st_size,
                    'executed source size differs')
        checked[str(original)] = row['sha256']
    return {'matched': True, 'count': len(checked), 'sources': checked}


def check_runtime_inventory(frozen, paths):
    expected = {str(Path(path).resolve()) for path in paths}
    captured = {path for path in frozen if Path(path).is_relative_to(REPO / 'djinn') and Path(path).suffix == '.py'}
    require(len(expected) == 285 and captured == expected, 'R9-W285 runtime inventory differs or is incomplete')
    return sorted(expected)


class Seals:
    def __init__(self):
        self.manifests = {}

    def check(self, path):
        path = Path(path).resolve()
        require(path.is_relative_to(REPO), 'prerequisite capture must be in the local repository')
        verify(path)
        value = digest(path / 'manifest.json')
        require(str(path) not in self.manifests or self.manifests[str(path)] == value,
                'prerequisite seal changed during inspection')
        self.manifests[str(path)] = value
        require(not (path / 'failure.json').exists(), 'prerequisite capture records failure: ' + str(path))
        return value

    def finish(self):
        for path, expected in self.manifests.items():
            verify(Path(path))
            require(digest(Path(path) / 'manifest.json') == expected, 'prerequisite seal changed')


def _r9s(seals):
    from r9s_histories import extract_incumbent, extract_reference
    from r9s_stage_gate import fixture_gate, incumbent_gate, launcher_gate, oracle_gate
    gate_path = S / 'stage_gate_workload_v2'
    seals.check(gate_path)
    gate, spec = read(gate_path / 'stage_gate.json'), read(gate_path / 'input.json')
    require(gate.get('qualified') is True and gate.get('status') == 'passed' and
            gate.get('stage') == spec.get('stage') == 'workload', 'historical workload gate failed')
    require(gate.get('missing') == [] and gate.get('errors') == [], 'historical workload gate has gaps')
    selected = spec['contexts']['8192']
    fixture_path = Path(selected['fixture']).resolve()
    require(fixture_path == S / 'fixtures_v1/workload_8192.json', 'selected fixture changed')
    seals.check(fixture_path.parent)
    fixture = read(fixture_path)
    fixture_gate(fixture, 'workload', 8192)
    result = {'gate': str(gate_path), 'gate_manifest_sha256': digest(gate_path / 'manifest.json'),
              'fixture': str(fixture_path), 'fixture_sha256': identity(fixture), 'paths': {},
              'scope': 'Re-reduced selected8192 native/baseline histories and controls; no historical timing reused.'}

    def acquisition(group, kind, expected):
        descriptor = selected[group][kind]
        directory = Path(descriptor['capture']).resolve()
        require(directory == S / expected, 'unexpected selected qualification capture: ' + str(directory))
        seals.check(directory)
        manifest = read(directory / 'source_manifest.json')
        sources = check_source_subset(directory, manifest, S_SOURCES)
        status = Path(descriptor['launcher']).resolve()
        require(status == S / (expected + '.status.json'), 'unexpected qualification launcher')
        census = status.with_name(expected + '.census.jsonl')
        # The stage gate captured these external launcher files; their bytes are
        # bound to that immutable copy instead of trusting only current files.
        launcher_sources = check_source_subset(gate_path, read(gate_path / 'source_manifest.json'), [status, census])
        launcher = launcher_gate(read(status), lines(census), directory, REPO, manifest['invocation'])
        if (directory / 'exit.json').exists():
            exits = read(directory / 'exit.json')
            require(type(exits) is dict and exits and all(type(v) is int and v == 0 for v in exits.values()),
                    'historical managed acquisition exit failed')
        return directory, {'manifest_sha256': digest(directory / 'manifest.json'),
                           'sources': sources, 'launcher_sources': launcher_sources,
                           'launcher': launcher}

    for kind in ('reference', 'incumbent_none', 'incumbent_lmcache'):
        name = 'native' if kind == 'reference' else kind
        acquired, observation = acquisition('acquisitions', kind, name + '_workload_8192_v2')
        report = read(acquired / ('reference.json' if kind == 'reference' else 'client_report.json'))
        bound = extract_reference(fixture, report) if kind == 'reference' else extract_incumbent(fixture, report)
        if kind != 'reference':
            connector = kind.removeprefix('incumbent_')
            controls = incumbent_gate(fixture, report, read(acquired / 'ready.json'), lines(acquired / 'events.jsonl'), connector)
            require(controls['qualified'], 'historical incumbent controls did not requalify')
            cleanup = read(acquired / 'worker_cleanup.json')
            require(cleanup.get('engine_shutdown') is True and not cleanup.get('engine_shutdown_error') and
                    read(acquired / 'owned_cleanup.json').get('remaining_descendants') == {} and
                    not (acquired / 'worker_request_failure.json').exists(), 'historical baseline cleanup failed')
            installed = read(acquired / 'incumbent_source_manifest.json')
            require(len(installed.get('files', [])) == 511, 'historical incumbent source inventory changed')
            observation['installed'] = check_source_subset(acquired, installed,
                [Path(row['original']) for row in installed['files']])
            observation['controls'] = controls
        else:
            require(report.get('environment', {}).get('dtype') == 'torch.float16' and
                    report['environment'].get('attention') == 'sdpa', 'native served-state policy changed')
        scored, oracle_sources = acquisition('oracles', kind, 'fp32_' + name + '_workload_8192_v2')
        scores, input_data = read(scored / 'scores.json'), read(scored / 'input.json')
        candidates = [entry for entry in read(scored / 'source_manifest.json')['files']
                      if entry['sha256'] == scores.get('input_file_sha256')]
        require(any(read(scored / entry['file']) == input_data for entry in candidates),
                'FP32 input does not match its executed source bytes')
        numerical = oracle_gate(bound, scores, input_data, read(scored / 'environment.json'))
        require(numerical['qualified'], 'historical actual-prefix scores did not requalify')
        result['paths'][kind] = {'acquisition': str(acquired), 'oracle': str(scored),
            'acquisition_manifest_sha256': digest(acquired / 'manifest.json'),
            'oracle_manifest_sha256': digest(scored / 'manifest.json'),
            'histories_sha256': bound['histories_sha256'], 'accepted_tokens': numerical['accepted_tokens'],
            'acquisition_lineage': observation, 'oracle_lineage': oracle_sources,
            'numerical_qualified': numerical['qualified']}
    return result


def _r9w(seals):
    import torch
    from public_resource_gate import audit
    from resource_lifecycle.audit import _freeze_bound
    native, oracle = S / 'native_workload_8192_v2', S / 'fp32_native_workload_8192_v2'
    seals.check(native)
    seals.check(oracle)
    def loader(root):
        def load(name):
            path = (root / name).resolve()
            require(path.is_relative_to(root), 'escaping prerequisite tensor')
            return torch.load(path, map_location='cpu', weights_only=True)
        return load
    result = {}
    for stage, name in W_AUDITS.items():
        audited = W / name
        seals.check(audited)
        prior = read(audited / 'reduction.json')
        require(prior.get('qualified') is True and prior.get('source_manifests_verified') is True and
                prior.get('stage') == stage, 'selected R9-W audited prerequisite failed')
        outer = Path(prior['source_capture']).resolve()
        expected = W / {'small': 'small_v2', 'fleet': 'fleet_v1', 'pressure': 'pressure_v1'}[stage]
        require(outer == expected and seals.check(outer) == prior.get('source_manifest_sha256'),
                'R9-W audit/source seal mismatch')
        selected, manifest = read(outer / 'result.json'), read(outer / 'source_manifest.json')
        frozen = selected['frozen_sources']
        require(selected.get('stage') == stage and selected.get('qualification_inferred') is False and
                _freeze_bound(frozen, manifest) and
                read(outer / 'source_check.json') == {'unchanged': True, 'changed': []},
                'R9-W acquisition source freeze failed')
        runtime = check_runtime_inventory(frozen, (REPO / 'djinn').rglob('*.py'))
        current = check_source_subset(outer, manifest, [*map(Path, runtime), *W_SOURCES])
        cpu = Path(selected['cpu_gate']).resolve()
        require(seals.check(cpu) == selected['cpu_gate_manifest'], 'R9-W acquisition CPU seal mismatch')
        cpu_result = read(cpu / 'result.json')
        require(cpu_result.get('stage') == 'cpu' and cpu_result.get('returncode') == 0 and
                cpu_result.get('passed') is True and cpu_result.get('frozen_sources') == frozen and
                read(cpu / 'source_check.json') == {'unchanged': True, 'changed': []}, 'R9-W acquisition CPU gate failed')
        acquisition = outer / 'acquisition'
        seals.check(acquisition)
        inputs = read(acquisition / 'input.json')
        require(inputs.get('reference') == str(native) and inputs.get('reference_manifest_sha256') == digest(native / 'manifest.json') and
                inputs.get('oracle') == str(oracle) and inputs.get('oracle_manifest_sha256') == digest(oracle / 'manifest.json'),
                'R9-W native/FP32 references differ')
        raw = audit.reduce_stage(read(acquisition / 'client_report.json'), loader(acquisition),
            read(native / 'reference.json'), loader(native), read(oracle / 'scores.json'), input_record=inputs,
            worker_final=read(acquisition / 'worker_final.json'), shutdown=read(acquisition / 'shutdown/result.json'),
            pressure=read(acquisition / 'pressure_worker.json') if stage == 'pressure' else None,
            execution_receipts=read(acquisition / 'execution_receipts.json'),
            monitor_status=read(outer / 'worker.status.json'), monitor_events=lines(outer / 'worker.events.jsonl'),
            child_events=lines(outer / 'worker.child_events.jsonl'), exit_record=read(acquisition / 'exit.json'),
            protocol=read(acquisition / 'protocol.json'))
        require(raw['qualified'], 'R9-W raw prerequisite failed current independent reduction: ' + stage)
        result[stage] = {'audit': str(audited), 'audit_manifest_sha256': digest(audited / 'manifest.json'),
            'acquisition': str(outer), 'acquisition_manifest_sha256': digest(outer / 'manifest.json'),
            'current_sources': current, 'raw_reduction_qualified': raw['qualified'],
            'checks': {key: raw[key] for key in ('body_valid', 'output_contract_valid', 'lifecycle_valid',
                'shutdown_valid', 'execution_valid', 'pressure_valid', 'process_exit_valid', 'monitor_valid')}}
    # The corrected pressure auditor has its own later CPU qualification. Bind
    # that actual source rather than pretending the original acquisition ran it.
    pressure_audit = W / W_AUDITS['pressure']
    patched = read(pressure_audit / 'reduction.json').get('auditor_cpu_gate', {})
    corrected_cpu = Path(patched.get('path', '/not-selected')).resolve()
    require(corrected_cpu == W / 'cpu_v4', 'corrected pressure auditor CPU source missing')
    seals.check(corrected_cpu)
    auditor_check = audit.auditor_cpu_gate(corrected_cpu, pressure_audit)
    require(auditor_check['valid'] and auditor_check['manifest_sha256'] == patched.get('manifest_sha256'),
            'corrected pressure auditor no longer has its actual passing source gate')
    result['corrected_auditor'] = auditor_check
    return result


def prior_lineage():
    """Return immutable receipts or raise; never launches work or defaults a gate."""
    seals = Seals()
    result = {'schema': 'r9x-prior-lineage/1', 'qualified': False, 'gpu_acquisitions': 0,
        'scope': 'Selected prerequisites re-reduced; not current80projected qualification or comparative timing.'}
    result['r9s'] = _r9s(seals)
    result['r9w'] = _r9w(seals)
    seals.finish()
    result['seals'] = dict(seals.manifests)
    result['qualified'] = True
    return result
