"""Prepare a bounded diagnostic from the accepted H100 replay; no GPU use."""
import argparse
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support, protocol
from .run import validate


def make_spec(root, arm):
    root = Path(root).resolve(strict=True)
    qualified, audit, reference = (root / ('qualify_' + arm), root / ('qualify_' + arm + '_audit'),
                                   root / 'allcuts_native')
    if not support.read_json(audit/'completion.json').get('accepted'):
        raise ValueError('accepted H100 arm qualification required')
    spec = {'schema':'h100-comparative-profile/1', 'arm':arm,
        'ag_spec':support.read_json(root/'timing_specs/pilot.json'),
        'selected_cuts':[1,39], 'warmup_cuts':[10], 'diagnostic_mode':'spans',
        'qualification_capture':str(qualified), 'qualification_manifest_sha256':protocol.digest(qualified/'manifest.json'),
        'qualification_audit':str(audit), 'qualification_audit_manifest_sha256':protocol.digest(audit/'manifest.json'),
        'reference_capture':str(reference), 'reference_manifest_sha256':protocol.digest(reference/'manifest.json')}
    return validate(spec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for arm in protocol.ARMS:
        support.write_json(args.out/(arm+'.json'), make_spec(args.replay_root, arm))
