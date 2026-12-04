"""Comparative evidence must not silently drop a required system or control."""
import importlib.util
from pathlib import Path
import sys

import pytest


STUDY = Path(__file__).resolve().parents[1] / 'experiments/remote_contract_repair_20261204'
sys.path.insert(0, str(STUDY))
spec = importlib.util.spec_from_file_location('handoff_comparison_scorer', STUDY / 'score_handoff.py')
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


@pytest.mark.parametrize('missing', [
    ('dispatch', 'djinn', '24', 'concurrent'),
    ('prototype', 'djinn', '24', '1'),
    ('dispatch', 'hf', '24', 'concurrent'),
    ('prototype', 'hf', '24', '1'),
])
def test_comparative_score_requires_all_four_runs(missing):
    runs = {(kind, arm, '24', variant): object()
            for arm in ('djinn', 'hf')
            for kind, variant in (('dispatch', 'concurrent'), ('prototype', '1'))}
    scorer.require_comparative_runs(runs, 1)
    del runs[missing]
    with pytest.raises(ValueError, match='missing required comparative runs') as error:
        scorer.require_comparative_runs(runs, 1)
    assert repr(missing) in str(error.value)
