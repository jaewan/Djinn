#!/usr/bin/env python3
"""Strict output-set check for interactions on the fixed 200-frame bedroom clip."""
import argparse
import json
from pathlib import Path
import statistics

WORKLOAD_KEYS = ('sam2_revision', 'model_config', 'checkpoint', 'video',
                 'device', 'offload_video_to_cpu', 'initial_frame', 'initial_points',
                 'correction_frame', 'correction_points', 'frame_count_per_pass',
                 'object_id', 'vos_optimized', 'synchronize_offload_consolidation')
ARMS = {'resident': (False, False, False), 'offload': (True, False, False),
        'phase': (False, True, False), 'offload_phase': (True, True, False),
        'offload_drop_cache': (True, False, True)}


def compare(record, reference):
    for key in WORKLOAD_KEYS:
        if record['config'][key] != reference['config'][key]:
            raise ValueError(f'workload configuration differs: {key}')
    observed, expected = outputs(record), outputs(reference)
    if observed.keys() != expected.keys():
        raise ValueError('output key sets differ')
    return observed, [key for key in expected if observed[key] != expected[key]]


def campaign_paths(runs, arms, repeat):
    if repeat < 1 or not arms or len(set(arms)) != len(arms):
        raise ValueError('positive repeat count and distinct arms required')
    expected = {f'{rep:02d}_{arm}' for rep in range(repeat) for arm in arms}
    actual = {p.stem for p in runs.glob('[0-9][0-9]_*.json')
              if not p.name.endswith('.command.json')}
    if actual != expected:
        raise ValueError(f'acquisition matrix differs: missing={expected-actual}, extra={actual-expected}')
    for name in sorted(expected):
        command = json.loads((runs / f'{name}.command.json').read_text())
        if command.get('returncode') != 0:
            raise ValueError(f'unsuccessful acquisition: {name}')
        yield runs / f'{name}.json'


def outputs(record):
    result = {}
    config = record['config']
    starts = [config['initial_frame'], config['correction_frame']]
    count = config['frame_count_per_pass']
    for stage, start in zip(['first_propagation', 'second_propagation'], starts):
        frames = range(start, min(start + count, 200))
        values = record['outputs'][stage]
        if [v['frame_idx'] for v in values] != list(frames):
            raise ValueError(f'{stage}: missing, reordered or extra frames')
        for v in values:
            result[f'{stage}/{v["frame_idx"]}'] = (v['object_ids'], v['shape'], v['binary_mask_sha256'])
    for stage, frame in zip(['initial_annotation', 'correction_annotation'], starts):
        v = record['outputs'][stage]
        if v['frame_idx'] != frame:
            raise ValueError(f'{stage}: wrong frame')
        result[stage] = (v['object_ids'], v['shape'], v['binary_mask_sha256'])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arms', nargs='+', choices=ARMS, required=True)
    p.add_argument('--repeat', type=int, required=True)
    a = p.parse_args()
    reference = json.loads(a.reference.read_text())
    groups, checks = {}, []
    for path in campaign_paths(a.runs, a.arms, a.repeat):
        record = json.loads(path.read_text())
        arm = path.stem.split('_',1)[1]
        policy = tuple(record['config'][key] for key in
                       ('offload_state_to_cpu', 'phase_park', 'drop_idle_cache'))
        if policy != ARMS[arm]:
            raise ValueError(f'policy does not match arm: {path}')
        observed, mismatches = compare(record, reference)
        checks.append({'file': str(path), 'mask_count': len(observed), 'mismatches': mismatches})
        times = {v['label']:v['completed_ms'] for v in record['phases']}
        times['resume_to_correction'] = times.get('resume_restore', 0) + times['correction_annotation']
        times['park_plus_restore'] = times.get('idle_park',0) + times.get('resume_restore',0)
        arm = path.stem.split('_',1)[1]
        groups.setdefault(arm, []).append(times)
    summary = {}
    for arm, episodes in groups.items():
        summary[arm] = {label:{'min_ms':min(v[label] for v in episodes),
                               'median_ms':statistics.median(v[label] for v in episodes),
                               'max_ms':max(v[label] for v in episodes)}
                        for label in episodes[0]}
    result = {'reference':str(a.reference), 'scope':'exact requested frame sets on fixed 200-frame bedroom clip and binary masks; no full-logit or ground-truth quality gate',
              'episodes':len(checks), 'masks_checked':sum(c['mask_count'] for c in checks),
              'all_equal':bool(checks) and all(not c['mismatches'] for c in checks),
              'checks':checks, 'timings':summary}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'episodes':result['episodes'],'masks_checked':result['masks_checked'],'all_equal':result['all_equal']}))
    if not result['all_equal']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
