"""Seal-bound CPU-only comparison of exactly three current R9-X cell audits.

This wrapper consumes independently executed raw cell audits, not producer
ratios. It reopens their captures, attempts, source copies and every recorded
evidence seal before/after reduction. It does not replace the cell auditors or
infer their physical observations from a standalone qualified Boolean.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fleet_common import capture, digest, identity, seal, verify, write_json
from small_matched import run as launch
from small_matched.reduce import ARMS, SCOPE, complete_block


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return launch.read(path)


def _actual_path(value, parent):
    require(isinstance(value, (str, Path)) and bool(str(value)), 'missing capture path')
    path = Path(value)
    require(not path.is_symlink() and path.absolute() == path.resolve(), 'symlink/noncanonical capture path')
    path = path.resolve()
    require(path.parent == parent.resolve() and path.is_dir(), 'capture outside selected R9-X root')
    return path


def reduce_audit_captures(audit_paths, *, selected_root, expected_frozen):
    """Read-only filesystem reducer; fresh output/copy custody belongs to CLI.

    ``expected_frozen`` comes from launch.freeze(), never from an audit being
    checked. Explicit injection permits small CPU provenance controls; those
    synthetic manifests are not GPU qualification or an actual experiment.
    """
    result = dict(schema='r9x-sealed-comparison/1', valid=False, qualified=False,
        scientific_verdict='NARROW', ratios=None, errors=[], cells=[], attempts=[],
        source_manifests_verified=False, audit_receipts=[], scope=SCOPE)
    observed = {}

    def checked(root):
        root = Path(root)
        verify(root)
        sha = digest(root / 'manifest.json')
        key = str(root.resolve())
        require(key not in observed or observed[key] == sha, 'capture changed during verification')
        observed[key] = sha
        return sha

    try:
        require(type(audit_paths) in (tuple, list) and len(audit_paths) == 3, 'exactly three ordered audits required')
        require(type(expected_frozen) is dict and bool(expected_frozen), 'nonempty independently frozen sources required')
        selected_root = Path(selected_root).resolve()
        seen_sources, seen_audits = set(), set()
        for arm, supplied in zip(ARMS, audit_paths, strict=True):
            audit = _actual_path(supplied, selected_root)
            require(str(audit) not in seen_audits, 'reused audit path')
            seen_audits.add(str(audit))
            audit_sha = checked(audit)
            reduced = read(audit / 'reduction.json')
            require(reduced.get('schema') == 'r9x-cell-audit/1' and reduced.get('arm') == arm,
                    'wrong audit schema or prospective arm order')
            require(reduced.get('qualified') is True and reduced.get('source_manifests_verified') is True
                    and reduced.get('failures') == [] and not (audit / 'failure.json').exists(), 'failed/incomplete audit')
            require(reduced.get('frozen_sources') == expected_frozen
                    and reduced.get('source_lock_sha256') == identity(expected_frozen), 'stale audit source freeze')
            launch.source_bound(audit, expected_frozen)
            parts = reduced.get('parts')
            required = {'monitor', 'output', 'processes', 'endpoints'} | (
                {'lifecycle', 'execution', 'shutdown', 'owner_files'} if arm == 'djinn_park' else {'resources'})
            require(type(parts) is dict and set(parts) == required and all(type(p) is dict
                and p.get('valid', p.get('monitor_valid', False)) is True for p in parts.values()),
                'missing/failed independent audit components')
            source = _actual_path(reduced.get('source_capture'), selected_root)
            require(str(source) not in seen_sources and source != audit, 'reused or self-referential source capture')
            seen_sources.add(str(source))
            source_sha = checked(source)
            require(source_sha == reduced.get('source_manifest_sha256') == reduced.get('capture_manifest_sha256'),
                    'audit no longer binds source capture seal')
            acquisition = source / 'acquisition'
            acquisition_sha = checked(acquisition)
            original = read(source / 'result.json')
            require(original.get('stage') == original.get('arm') == arm,
                    'source acquisition changed arm')
            acquisition_frozen = original.get('frozen_sources')
            compatibility = launch.source_compatibility(acquisition_frozen, expected_frozen,
                                                        acquisition_arm=arm)
            require(reduced.get('acquisition_frozen_sources') == acquisition_frozen
                and reduced.get('source_compatibility') == compatibility,
                'audit does not bind original acquisition and current reader compatibility')
            # The serving capture keeps the exact bytes that actually ran.
            # Corrected readers have a distinct, explicitly qualified freeze;
            # never relabel the old acquisition with the newer reader identity.
            launch.source_bound(source, acquisition_frozen)
            if str(launch.HERE / 'run.py') in compatibility['changed_verification_paths']:
                launch.runner_body_unchanged(source)
            attempt = read(source / 'attempt.json')
            require(read(source / 'source_check.json') == {'unchanged': True, 'changed': []}
                and not (source / 'failure.json').exists() and not (acquisition / 'failure.json').exists(),
                'source acquisition failed, drifted, or changed arm')
            require(attempt == reduced.get('attempt') and attempt.get('arm') == arm
                and attempt.get('capture_id') == attempt.get('run_id') == source.name == reduced.get('capture_id')
                and attempt.get('run_id') == reduced.get('run_id')
                and attempt.get('source_lock_sha256') == identity(acquisition_frozen)
                and attempt.get('command') == original.get('command')
                and attempt.get('timings_reused_from', 'missing') is None, 'raw attempt/capture/source binding differs')
            bindings = reduced.get('source_manifests')
            require(type(bindings) is dict and bindings.get(str(source)) == source_sha
                    and bindings.get(str(acquisition)) == acquisition_sha, 'missing acquisition evidence bindings')
            for location, sha in bindings.items():
                path = Path(location)
                require(not path.is_symlink() and path.absolute() == path.resolve()
                    and path.resolve().is_relative_to(selected_root.parent), 'unsafe historical evidence path')
                require(checked(path) == sha, 'bound evidence manifest differs')
            cell = deepcopy(reduced)
            # An audit cannot seal its own manifest hash inside its reduction.
            # Only this later comparison adds that immutable external binding.
            require('audit_manifest_sha256' not in cell, 'self-reported audit manifest is not accepted')
            cell['audit_manifest_sha256'] = audit_sha
            result['cells'].append(cell)
            result['attempts'].append(attempt)
            result['audit_receipts'].append(dict(audit=str(audit), audit_manifest_sha256=audit_sha,
                source_capture=str(source), source_manifest_sha256=source_sha,
                source_compatibility=compatibility))
        comparison = complete_block(result['cells'], result['attempts'])
        result['comparison'] = comparison
        require(comparison['valid'], 'complete-block reduction rejected: ' + repr(comparison['errors']))
        for location, sha in list(observed.items()):
            verify(Path(location))
            require(digest(Path(location) / 'manifest.json') == sha, 'evidence changed during comparison')
        for audit in audit_paths:
            launch.source_bound(Path(audit), expected_frozen)
        result.update(valid=True, qualified=True, ratios=comparison['ratios'],
                      source_manifests_verified=True, verified_manifests=observed)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        result['errors'].append(str(exc))
        result.update(valid=False, qualified=False, ratios=None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audits', nargs=3, type=Path, required=True,
        metavar=('DJINN_AUDIT', 'LMCACHE_AUDIT', 'NONE_AUDIT'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    require(args.out.resolve().parent == launch.ROOT and not args.out.is_symlink(), 'fresh selected R9-X output root required')
    frozen = launch.freeze()
    out = capture(args.out.resolve(), extra=launch.sources())
    result = reduce_audit_captures(args.audits, selected_root=launch.ROOT, expected_frozen=frozen)
    try:
        require(launch.freeze() == frozen, 'current source changed during comparison')
        launch.source_bound(out, frozen)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result['errors'].append(str(exc))
        result.update(valid=False, qualified=False, ratios=None, source_manifests_verified=False)
    write_json(out / 'comparison.json', result)
    seal(out)
    print(json.dumps({'qualified': result['qualified'], 'ratios': result['ratios'], 'errors': result['errors']}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
