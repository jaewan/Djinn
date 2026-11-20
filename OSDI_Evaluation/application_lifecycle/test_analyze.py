import copy
import json
from pathlib import Path

import pytest

from OSDI_Evaluation.application_lifecycle.analyze import compare, campaign_paths


@pytest.fixture
def record():
    path = Path(__file__).resolve().parents[2] / 'artifacts/application_lifecycle_20260921/same_frame_v1/00_offload.json'
    return json.loads(path.read_text())


def test_reject_extra_frames_with_changed_configuration(record):
    changed = copy.deepcopy(record)
    changed['config']['frame_count_per_pass'] = 2
    for stage in ('first_propagation', 'second_propagation'):
        extra = copy.deepcopy(changed['outputs'][stage][0])
        extra['frame_idx'] = 1
        changed['outputs'][stage].append(extra)
    with pytest.raises(ValueError, match='configuration'):
        compare(changed, record)


def test_mask_mismatch_is_reported(record):
    changed = copy.deepcopy(record)
    changed['outputs']['correction_annotation']['binary_mask_sha256'] = 'incorrect'
    assert compare(changed, record)[1] == ['correction_annotation']


def test_missing_and_failed_acquisition(tmp_path):
    with pytest.raises(ValueError, match='matrix'):
        list(campaign_paths(tmp_path, ['offload'], 1))
    (tmp_path / '00_offload.json').write_text('{}')
    command = tmp_path / '00_offload.command.json'
    command.write_text('{"returncode": 1}')
    with pytest.raises(ValueError, match='unsuccessful'):
        list(campaign_paths(tmp_path, ['offload'], 1))
    command.write_text('{"returncode": 0}')
    assert len(list(campaign_paths(tmp_path, ['offload'], 1))) == 1
