"""Independent checks against a caller-selected prospective contract."""
import hashlib
import json
import math
from pathlib import Path
import uuid

from .acquisition_contract import PREFIX, GUARD_POLICY, digest, receipt_valid, runner_namespace, validate_runner, public_host_environment
from .alias_evidence import spans_allowed


def read(root, name):
    return json.loads((root/name).read_text())


def placement_valid(value, fingerprint):
    try:
        return (set(value) == {'schema', 'worker_id', 'incarnation', 'fingerprint', 'content_digest', 'descriptor_digest'}
                and value['schema'] == 'djinn.placement/1'
                and str(uuid.UUID(value['worker_id'])) == value['worker_id']
                and type(value['incarnation']) is int and value['incarnation'] > 0
                and value['fingerprint'] == fingerprint
                and all(isinstance(value[k], str) and len(value[k]) == 64
                        and all(c in '0123456789abcdef' for c in value[k])
                        for k in ('content_digest', 'descriptor_digest')))
    except (TypeError, ValueError, KeyError):
        return False


def sampling_checks(samples, report, policy):
    elapsed = report.get('execution_elapsed_s')
    times = [row.get('elapsed_s') for row in samples]
    valid_times = (bool(times) and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times)
                   and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0)
    coverage = False
    if valid_times:
        boundaries = [0, *times, elapsed]
        coverage = all(0 <= end-start <= policy['max_sample_gap_s']
                       for start, end in zip(boundaries, boundaries[1:]))
    safe = bool(samples)
    for row in samples:
        resource = row.get('owned_rss' if policy['mode'] == 'raw-rss' else 'owned_committed')
        swap = row.get('owned_swap')
        if swap is None:
            swap = row.get('swap_growth')
        available = row.get('available')
        safe &= (type(resource) is int and 0 <= resource <= policy['limit_bytes']
                 and type(swap) is int and swap <= policy['owned_swap_limit_bytes']
                 and type(available) is int and available >= policy['availability_floor_bytes']
                 and row.get('rss_unreadable_processes') == 0
                 and row.get('foreign_gpu_pids') == [])
    return dict(sample_coverage=bool(coverage), samples_within_contract=bool(safe),
                execution_deadline=valid_times and elapsed <= policy['timeout_s'])


def contract_checks(contract, public, native, public_guard, native_guard, *, mode):
    checks, unknown = {}, []
    sha = digest(contract)
    for role, capture, guard_root in (('public', public, public_guard), ('native', native, native_guard)):
        report = read(guard_root, 'guard.json')
        for label, root in ((role, capture), (role + '_guard', guard_root)):
            required = ('acquisition_contract.json', 'contract_binding.json', 'prospective_receipt.json')
            if not all((root/name).is_file() for name in required):
                unknown.append(label + '_prospective_binding')
                continue
            binding = read(root, 'contract_binding.json')
            checks[label + '_prospective_binding'] = (
                read(root, 'acquisition_contract.json') == contract
                and binding == dict(schema='capacity-contract-binding/1', contract_sha256=sha,
                    role=role, observation_mode=mode if role == 'public' else None,
                    source_manifest_sha256=digest(contract['sources'][role]))
                and receipt_valid(root))
        scope = read(capture, 'scope.json')
        checks[role + '_prospective_checkpoint'] = digest(read(capture, 'checkpoint.json')) == contract['model']['checkpoint_digest']
        checks[role + '_prospective_inputs'] = digest(read(capture, 'inputs.json')) == contract['endpoint']['input_digest']
        checks[role + '_prospective_endpoint'] = (scope.get('tokens') == contract['endpoint']['generated_tokens']
            and scope.get('model') == contract['model']['id'] and scope.get('revision') == contract['model']['revision'])
        checks[role + '_prospective_versions'] = all(
            scope.get(name) == contract['runtime'][name] for name in ('torch', 'transformers'))
        if role == 'native':
            checks[role + '_prospective_versions'] &= scope.get('accelerate') == contract['runtime']['accelerate']
        try:
            validate_runner(contract, role, runner_namespace(report['args'], role))
            valid_args = True
        except (KeyError, ValueError, TypeError, SystemExit):
            valid_args = False
        checks[role + '_prospective_launch'] = valid_args and report.get('contract_sha256') == sha
        policy = contract['guard']
        limit_field = 'rss_limit_bytes' if policy['mode'] == 'raw-rss' else 'committed_limit_bytes'
        checks[role + '_prospective_guard'] = (
            report.get('limit_mode') == policy['mode'] and report.get(limit_field) == policy['limit_bytes']
            and report.get('requested_timeout_s') == policy['timeout_s']
            and report.get('monitoring_policy') == dict(GUARD_POLICY, max_sample_gap_s=policy['max_sample_gap_s'])
            and (report.get('teardown') or {}).get('deadline_s') == policy['cleanup_deadline_s'])
        samples_path = guard_root/'samples.jsonl'
        if not samples_path.is_file():
            unknown.append(role + '_prospective_sampling')
        else:
            samples = [json.loads(line) for line in samples_path.read_text().splitlines()]
            checks.update({role + '_' + name: passed
                           for name, passed in sampling_checks(samples, report, policy).items()})
        expected_sources = contract['sources'][role]
        if role == 'public':
            checks[role + '_prospective_sources'] = read(capture, 'source_manifest.json') == expected_sources
            source_root = capture/'executed_source'
            files = [(source_root/name, sha) for name, sha in expected_sources.items()]
        else:
            files = [(guard_root/'executed_source'/Path(name).name, sha) for name, sha in expected_sources.items()]
        checks[role + '_prospective_source_bytes'] = all(
            path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha for path, sha in files)
    scope = read(public, 'scope.json')
    env, p = scope.get('env') or {}, contract['placement']
    checks['prospective_public_environment'] = (
        scope.get('ring_gib') * 2**30 == p['ring_bytes']
        and env.get('DJINN_RING_STREAMING_SLOTS') == str(p['slots'])
        and env.get('DJINN_RING_SLOT_SIZING') == p['slot_sizing']
        and env.get('DJINN_RING_RESIDENT_ALIASES') == p['resident_aliases']
        and env.get('DJINN_RING_HOST_BACKING') == p['host_backing']
        and all(env.get(key) == value for key, value in public_host_environment(contract).items())
        and (p['host_payload_limit_bytes'] is not None or 'DJINN_HOST_PAYLOAD_LIMIT_BYTES' not in env))
    checks['prospective_mode'] = (mode in contract['public_modes']
        and bool(scope.get('physical_use')) == (mode == 'physical')
        and bool(scope.get('service_profile')) == (mode == 'profile'))
    return checks, unknown


def alias_placement_checks(observation, permission, expected, alias_policy):
    groups = permission['groups'] if alias_policy == 'exact' else []
    rows = observation.get('resident_tensor_spans') or []
    resident = {name for block in observation.get('physical_blocks', []) if block['resident']
                for name in block['param_names']}
    start = observation.get('buffer_start_offset', 0)
    end = start + (observation.get('streaming_layout') or {}).get('resident_footprint_bytes', 0)
    spans, valid = [], bool(rows)
    for row in rows:
        name, lo, size = row.get('name'), row.get('offset'), row.get('bytes')
        valid &= (name in expected and type(lo) is int and type(size) is int and size > 0
                  and size == expected.get(name, {}).get('bytes') and lo == row.get('expected_offset'))
        if type(lo) is int and type(size) is int:
            valid &= start <= lo < lo + size <= end
            spans.append((name, lo, lo + size))
    return dict(independent_alias_semantics=(observation.get('runtime_parameter_groups')
                     == permission['semantics']['parameter_groups']),
                resident_alias_placement=bool(valid) and {row.get('name') for row in rows} == resident
                    and len(rows) == len(resident) and spans_allowed(spans, groups))
