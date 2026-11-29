"""Prospective capacity experiment contract; integrity, not chain attestation."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[3]
PREFIX = 'OSDI_Evaluation/resubmission_replay/capacity_a40/'
SCHEMA = 'capacity-acquisition-contract/1'
EXECUTION_SCHEMA = 'capacity-acquisition-contract/2'
GUARD_POLICY = dict(ownership='process-tree-pid-create-time',
    unknown_policy='refuse-rss-gpu-selected-commitment;swap-system-growth-fallback',
    availability_floor_bytes=10 * 2**30, initial_available_bytes=14 * 2**30,
    owned_swap_limit_bytes=256 * 2**20, sample_interval_s=1,
    cleanup_deadline_s=120)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'CONTRACT_SCHEMA: {label} fields differ')


def _positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f'CONTRACT_SCHEMA: positive integer required for {label}')


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def source_manifest(role, repo=REPO):
    paths = list((repo/PREFIX).glob('*.py'))
    if role == 'public':
        paths += list((repo/'djinn').rglob('*.py'))
        paths += [repo/'OSDI_Evaluation/capacity_rebase/djinn_public_arm.py',
                  repo/'OSDI_Evaluation/capacity_rebase/measurement_protocol.py']
    return {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def validate(contract):
    execution = isinstance(contract, dict) and contract.get('schema') == EXECUTION_SCHEMA
    _keys(contract, ('schema', 'experiment_id', 'model', 'runtime', 'endpoint',
                     'placement', 'guard', 'public_modes', 'sources',
                     *(('execution',) if execution else ())), 'contract')
    if contract['schema'] not in (SCHEMA, EXECUTION_SCHEMA) or not isinstance(contract['experiment_id'], str) or not contract['experiment_id']:
        raise ValueError('CONTRACT_SCHEMA: identity required')
    if execution:
        policy = contract['execution']
        _keys(policy, ('mapped_hash_pageout', 'offloop_model_launch', 'ring_turnover', 'turnover_allowed_models', 'request_timeout_s'), 'execution')
        _positive(policy['request_timeout_s'], 'request_timeout_s')
        if any(type(policy[k]) is not bool for k in ('mapped_hash_pageout', 'offloop_model_launch', 'ring_turnover')):
            raise ValueError('CONTRACT_SCHEMA: execution flags must be boolean')
        allowed = policy['turnover_allowed_models']
        if (not isinstance(allowed, list) or any(not isinstance(v, str) or not v or ',' in v for v in allowed)
                or len(allowed) != len(set(allowed))
                or (not policy['ring_turnover'] and allowed)
                or (policy['ring_turnover'] and not allowed)
                or (policy['offloop_model_launch'] and not policy['ring_turnover'])):
            raise ValueError('CONTRACT_SCHEMA: unsupported execution roster')
    model = contract['model']
    _keys(model, ('id', 'revision', 'checkpoint_digest'), 'model')
    if not all(isinstance(model[k], str) and model[k] for k in ('id', 'revision')) or not _sha(model['checkpoint_digest']):
        raise ValueError('CONTRACT_SCHEMA: model identity invalid')
    if execution and contract['execution']['offloop_model_launch'] and model['id'] not in contract['execution']['turnover_allowed_models']:
        raise ValueError('CONTRACT_SCHEMA: off-loop model omitted from turnover roster')
    _keys(contract['runtime'], ('torch', 'transformers', 'accelerate'), 'runtime')
    if not all(isinstance(v, str) and v for v in contract['runtime'].values()):
        raise ValueError('CONTRACT_SCHEMA: runtime versions required')
    endpoint = contract['endpoint']
    _keys(endpoint, ('prompt_tokens', 'generated_tokens', 'public_requests', 'comparison', 'stop_on_eos', 'input_digest'), 'endpoint')
    if (endpoint['prompt_tokens'] != 48 or endpoint['public_requests'] != 2
            or endpoint['comparison'] != 'exact-ids-final-logits-and-continuation'
            or endpoint['stop_on_eos'] is not False):
        raise ValueError('CONTRACT_SCHEMA: unsupported endpoint')
    if not _sha(endpoint['input_digest']):
        raise ValueError('CONTRACT_SCHEMA: input identity required')
    _positive(endpoint['generated_tokens'], 'generated_tokens')
    if endpoint['generated_tokens'] > 50:
        raise ValueError('CONTRACT_SCHEMA: generation exceeds bounded route')
    placement = contract['placement']
    _keys(placement, ('ring_bytes', 'slots', 'slot_sizing', 'host_backing', 'resident_aliases',
                     'native_gpu_bytes', 'native_cpu_bytes', 'dtype', 'attention',
                     'host_payload_limit_bytes', 'host_load_buffer_allowance_bytes',
                     'retain_immutable_sources', 'placement_identity'), 'placement')
    for key in ('ring_bytes', 'slots', 'native_gpu_bytes', 'native_cpu_bytes'):
        _positive(placement[key], key)
    if placement['host_payload_limit_bytes'] is not None:
        _positive(placement['host_payload_limit_bytes'], 'host_payload_limit_bytes')
    if (type(placement['host_load_buffer_allowance_bytes']) is not int
            or placement['host_load_buffer_allowance_bytes'] < 0
            or type(placement['retain_immutable_sources']) is not bool):
        raise ValueError('CONTRACT_SCHEMA: invalid host loader policy')
    if (placement['slots'] != 2 or placement['slot_sizing'] != 'exact'
            or placement['host_backing'] not in ('pinned', 'bounded')
            or placement['resident_aliases'] not in ('separate', 'exact')
            or placement['dtype'] != 'float16' or placement['attention'] != 'eager'
            or placement['placement_identity'] != 'djinn.placement/1'):
        raise ValueError('CONTRACT_SCHEMA: unsupported placement')
    guard = contract['guard']
    _keys(guard, (*GUARD_POLICY, 'mode', 'limit_bytes', 'timeout_s', 'max_sample_gap_s'), 'guard')
    if any(type(guard[k]) is not type(v) or guard[k] != v for k, v in GUARD_POLICY.items()):
        raise ValueError('CONTRACT_SCHEMA: unsupported monitoring/ownership policy')
    if guard['mode'] not in ('raw-rss', 'committed'):
        raise ValueError('CONTRACT_SCHEMA: host mode invalid')
    for key in ('limit_bytes', 'timeout_s', 'max_sample_gap_s'):
        _positive(guard[key], key)
    if execution and contract['execution']['request_timeout_s'] > guard['timeout_s']:
        raise ValueError('CONTRACT_SCHEMA: request timeout exceeds whole-arm deadline')
    if guard['mode'] == 'raw-rss' and guard['limit_bytes'] != 112 * 2**30:
        raise ValueError('CONTRACT_SCHEMA: current raw-RSS guard is fixed at 112 GiB')
    modes = contract['public_modes']
    if (not isinstance(modes, list) or not modes or not all(isinstance(mode, str) for mode in modes)
            or len(modes) != len(set(modes))
            or not set(modes) <= {'normal', 'physical', 'profile'}):
        raise ValueError('CONTRACT_SCHEMA: invalid observation modes')
    _keys(contract['sources'], ('public', 'native'), 'sources')
    for role, manifest in contract['sources'].items():
        required = {PREFIX + n for n in ('guard.py', 'acquisition_contract.py', 'checkpoint.py',
                    'public_qualification.py' if role == 'public' else 'run.py')}
        if not isinstance(manifest, dict) or not required <= set(manifest):
            raise ValueError('CONTRACT_SCHEMA: incomplete source authority')
        for name, sha in manifest.items():
            if not isinstance(name, str):
                raise ValueError('CONTRACT_SCHEMA: invalid source name')
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.suffix != '.py' or not _sha(sha):
                raise ValueError('CONTRACT_SCHEMA: invalid source entry')
        if role == 'public' and not any(n.startswith('djinn/') for n in manifest):
            raise ValueError('CONTRACT_SCHEMA: public runtime omitted')
    return contract


def load(path, expected_sha256):
    if not _sha(expected_sha256):
        raise ValueError('CONTRACT_DIGEST_REQUIRED')
    value = validate(json.loads(Path(path).read_text()))
    if digest(value) != expected_sha256:
        raise ValueError('CONTRACT_DIGEST_MISMATCH')
    return value


def verify_sources(contract, role, repo=REPO):
    if source_manifest(role, repo) != contract['sources'][role]:
        raise ValueError(f'CONTRACT_SOURCE_MISMATCH: {role}')
    versions = {name: importlib.metadata.version(name) for name in contract['runtime']}
    if versions != contract['runtime']:
        raise ValueError('CONTRACT_RUNTIME_MISMATCH')


def mode_from_args(args):
    physical = bool(getattr(args, 'physical_use', False))
    profile = bool(getattr(args, 'service_profile', False))
    if physical and profile:
        raise ValueError('CONTRACT_MODE: physical observation and service profile must be separate')
    return 'physical' if physical else ('profile' if profile else 'normal')


def validate_runner(contract, role, args):
    if (args.model != contract['model']['id'] or args.revision != contract['model']['revision']
            or args.tokens != contract['endpoint']['generated_tokens']):
        raise ValueError('CONTRACT_ENDPOINT_OR_MODEL_MISMATCH')
    p = contract['placement']
    if role == 'public':
        if getattr(args, 'execution_budget_s', None) is not None:
            raise ValueError('CONTRACT_EXECUTION_BUDGET_OVERRIDE_UNSELECTED')
        if (int(args.ring_gib * 2**30) != p['ring_bytes'] or args.host_backing != p['host_backing']
                or getattr(args, 'resident_aliases', 'separate') != p['resident_aliases']
                or mode_from_args(args) not in contract['public_modes']):
            raise ValueError('CONTRACT_PUBLIC_PLACEMENT_MISMATCH')
    elif int(args.gpu_gib * 2**30) != p['native_gpu_bytes'] or int(args.cpu_gib * 2**30) != p['native_cpu_bytes']:
        raise ValueError('CONTRACT_NATIVE_PLACEMENT_MISMATCH')


def write_binding(out, contract, role, mode=None):
    out = Path(out)
    with (out/'acquisition_contract.json').open('xb') as f:
        f.write(canonical(contract))
    binding = dict(schema='capacity-contract-binding/1', contract_sha256=digest(contract),
                   role=role, observation_mode=mode, source_manifest_sha256=digest(contract['sources'][role]))
    with (out/'contract_binding.json').open('x') as f:
        json.dump(binding, f, indent=2)
    return binding


def runner_contract(args, role, out):
    path = getattr(args, 'contract', None)
    sha = getattr(args, 'contract_sha256', None)
    if path is None and sha is None:
        return None
    if path is None:
        raise ValueError('CONTRACT_PATH_REQUIRED')
    contract = load(path, sha)
    validate_runner(contract, role, args)
    verify_sources(contract, role)
    write_binding(out, contract, role, mode_from_args(args) if role == 'public' else None)
    return contract


def verify_checkpoint(contract, receipt):
    if contract is not None and digest(receipt) != contract['model']['checkpoint_digest']:
        raise ValueError('CONTRACT_CHECKPOINT_MISMATCH')


def runner_namespace(argv, role):
    """Parse only the same frozen options the actual runner receives."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    for name in ('model', 'revision'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--tokens', type=int, default=4 if role == 'public' else 50)
    parser.add_argument('--ring-gib', type=float)
    parser.add_argument('--host-backing', default='pinned')
    parser.add_argument('--resident-aliases', default='separate')
    parser.add_argument('--gpu-gib', type=float)
    parser.add_argument('--cpu-gib', type=float, default=102)
    parser.add_argument('--physical-use', action='store_true')
    parser.add_argument('--service-profile', action='store_true')
    parser.add_argument('--execution-budget-s', type=float)
    return parser.parse_known_args(argv)[0]


def guard_preflight(contract, role, argv, *, mode, effective_limit_bytes, timeout_s):
    if (mode != contract['guard']['mode'] or effective_limit_bytes != contract['guard']['limit_bytes']
            or timeout_s != contract['guard']['timeout_s']):
        raise ValueError('CONTRACT_GUARD_POLICY_MISMATCH')
    args = runner_namespace(argv, role)
    validate_runner(contract, role, args)
    verify_sources(contract, role)
    return mode_from_args(args) if role == 'public' else None


def seal_prospective_capture(out):
    out = Path(out)
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(out.iterdir()) if path.is_file() and path.name != 'prospective_receipt.json'}
    with (out/'prospective_receipt.json').open('x') as f:
        json.dump(dict(schema='capacity-prospective-receipt/1', files=files), f, indent=2)


def receipt_valid(out):
    out = Path(out)
    try:
        receipt = json.loads((out/'prospective_receipt.json').read_text())
        actual = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in out.iterdir() if path.is_file() and path.name != 'prospective_receipt.json'}
        return receipt == dict(schema='capacity-prospective-receipt/1', files=actual)
    except (OSError, ValueError):
        return False


def public_host_environment(contract):
    p = contract['placement']
    values = dict(DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES=str(p['host_load_buffer_allowance_bytes']),
                  DJINN_RETAIN_IMMUTABLE_HOST_SOURCES=str(int(p['retain_immutable_sources'])))
    if p['host_payload_limit_bytes'] is not None:
        values['DJINN_HOST_PAYLOAD_LIMIT_BYTES'] = str(p['host_payload_limit_bytes'])
    if contract['schema'] == EXECUTION_SCHEMA:
        policy = contract['execution']
        values.update(DJINN_HASH_MAPPED_PAGEOUT=str(int(policy['mapped_hash_pageout'])),
                      DJINN_MODEL_EXECUTION_TIMEOUT_S=str(policy['request_timeout_s']),
                      DJINN_OFFLOOP_MODEL_LAUNCH=str(int(policy['offloop_model_launch'])),
                      DJINN_ENABLE_RING_TURNOVER=str(int(policy['ring_turnover'])),
                      DJINN_RING_TURNOVER_ALLOWED_MODELS=','.join(policy['turnover_allowed_models']))
    return values
