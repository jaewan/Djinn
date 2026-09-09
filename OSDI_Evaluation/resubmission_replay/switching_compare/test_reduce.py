"""Saved GPU evidence reduced on CPU; never a new GPU acquisition.

Absent captures are an explicit skip, not a qualification. Set
R9AB_CAPTURE_ROOT to the parent of the three immutable r9ab_*_v1 directories.
Each mutation starts from the independently qualified positive JSON fixture.
"""
import copy
import importlib

import pytest

from OSDI_Evaluation.resubmission_replay.switching_compare import mutation_audit as m


@pytest.fixture(scope='module')
def captured():
    paths = m.capture_paths()
    if not all((path / 'manifest.json').is_file() for path in paths):
        pytest.skip('R9AB saved native/baseline/public captures are unavailable')
    reducer = importlib.import_module('OSDI_Evaluation.resubmission_replay.switching_compare.reduce')
    positive = reducer.evaluate(*paths, check_seals=True)
    assert positive['qualified'] is True, positive
    assert positive['checks'] and all(row['passed'] for row in positive['checks'])
    return paths, m.load_records(paths), reducer


def test_original_sealed_captures_qualify_without_gpu(captured):
    import torch
    _, _, _ = captured
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('name,mutate', m.mutation_cases(), ids=[name for name, _ in m.mutation_cases()])
def test_one_bad_observation_does_not_remain_a_pass(captured, name, mutate):
    paths, originals, reducer = captured
    records = copy.deepcopy(originals)
    mutate(records)
    result = reducer.audit_records(*records, *paths)
    failures = [row for row in result['checks'] if row['passed'] is False]
    assert result['qualified'] is False and failures, (name, result)


def test_mutations_never_changed_the_in_memory_positive_or_artifact_files(captured):
    from OSDI_Evaluation.resubmission_continuation.evidence import verify
    paths, originals, reducer = captured
    assert originals == m.load_records(paths)
    for path in paths:
        verify(path)
    assert reducer.audit_records(*originals, *paths)['qualified'] is True


def test_mutations_have_distinct_names():
    names = [name for name, _ in m.mutation_cases()]
    assert len(names) == len(set(names)) == 42
