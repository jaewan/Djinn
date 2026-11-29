"""Use existing image/service logic, with explicit owned-response evidence."""
from pathlib import Path
from unittest.mock import patch
from ..retirement import service as old
from ..retirement.owned_capture import owned_responses
from . import protocol

MODULE = 'OSDI_Evaluation.resubmission_replay.campaign_readiness.retirement_owned.service'
_sources = old.source_files


def source_files(root=old.REPO):
    root = Path(root)
    lane = root / 'OSDI_Evaluation/resubmission_replay/campaign_readiness'
    return sorted(set(_sources(root)) | set((lane / 'retirement_owned').glob('*.py'))
                  | set((lane / 'retirement_owned').glob('*.md'))
                  | {lane / 'retirement/owned_capture.py', lane / 'retirement/test_owned_capture.py'})


def main(argv=None):
    with patch.object(old, 'p', protocol), patch.object(old, 'MODULE', MODULE), \
         patch.object(old, 'source_files', source_files), patch.object(old, 'raw_responses', owned_responses):
        return old.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
