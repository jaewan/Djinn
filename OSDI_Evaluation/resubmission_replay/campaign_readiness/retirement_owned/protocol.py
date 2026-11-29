"""Explicit v2 scope; preserve all legacy workload/resource/image requirements."""
import argparse
import copy
import json
from pathlib import Path
from ..retirement import protocol as old

SCHEMA = 'r9ak-owned-retirement-contrast/2'
EXPERIMENT_SCHEMA = 'r9ak-owned-retirement-experiment/2'
MODES, ORDER, KEYS, GIB = old.MODES, old.ORDER, old.KEYS, old.GIB
read, require, fingerprint, file_sha = old.read, old.require, old.fingerprint, old.file_sha
cache_root, expected_owners, switching = old.cache_root, old.expected_owners, old.switching
EVIDENCE = dict(schema='r9ak-owned-wire-capture/2', hash_during_receive=True,
    actual_receive_storage=True, persistence='after_service_close',
    timing='instrumented_qualification_not_lean', concurrency=False)


def upgrade(spec):
    old.validate_scope(spec)
    value = copy.deepcopy(spec)
    value.update(schema=SCHEMA, output_evidence=copy.deepcopy(EVIDENCE))
    return validate_scope(value)


def legacy(spec):
    require(spec.get('schema') == SCHEMA and
            fingerprint(spec.get('output_evidence')) == fingerprint(EVIDENCE),
            'explicit owned-receive contract required')
    value = copy.deepcopy(spec)
    value.pop('output_evidence')
    value['schema'] = old.SCHEMA
    return value


def validate_scope(spec, files=False):
    old.validate_scope(legacy(spec), files=files)
    return spec


def load_scope(path, verify_payloads=True):
    return validate_scope(read(path), files=verify_payloads)


def prior_scope(spec, stage='control12'):
    return old.prior_scope(legacy(spec), stage)


def predictions(spec):
    return old.predictions(legacy(spec))


def comparison_fingerprint(spec):
    validate_scope(spec)
    return fingerprint({k: v for k, v in spec.items() if k != 'retirement_mode'})


def make_experiment(root, specs):
    result = old.make_experiment(root, {k: legacy(v) for k, v in specs.items()})
    identities = {comparison_fingerprint(s) for s in specs.values()}
    require(len(identities) == 1, 'modes differ beyond retirement')
    result.update(schema=EXPERIMENT_SCHEMA, comparison_sha256=identities.pop())
    for mode, row in result['scopes'].items():
        row['sha256'] = fingerprint(specs[mode])
    for row in result['entries']:
        row['scope_sha256'] = result['scopes'][row['mode']]['sha256']
    return result


def validate_experiment(experiment, files=False):
    require(experiment.get('schema') == EXPERIMENT_SCHEMA, 'new experiment schema required')
    structural = copy.deepcopy(experiment)
    structural['schema'] = old.EXPERIMENT_SCHEMA
    old.validate_experiment(structural, files=False)
    if files:
        specs = {k: load_scope(v['path']) for k, v in experiment['scopes'].items()}
        root = Path(experiment['scopes']['copy_back']['path']).parent
        require(make_experiment(root, specs) == experiment, 'scope/experiment binding differs')
    return experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy-experiment', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    previous = old.validate_experiment(read(args.legacy_experiment), files=True)
    specs = {k: upgrade(old.load_scope(v['path'])) for k, v in previous['scopes'].items()}
    experiment = validate_experiment(make_experiment(args.out, specs))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in [*specs.items(), ('experiment', experiment)]:
        with (args.out / (name + '.json')).open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(gpu_executed=False, experiment=experiment)))


if __name__ == '__main__':
    main()
