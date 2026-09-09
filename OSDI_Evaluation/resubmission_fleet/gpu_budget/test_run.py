"""R9-Z gates must fail closed before any GPU launch."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_budget import run


@pytest.mark.parametrize('path', [None, Path('/tmp/foreign_cpu'), run.ROOT / '../cpu'])
def test_reject_wrong_cpu_location(path):
    with pytest.raises(ValueError, match='canonical'):
        run.cpu_gate(path, {})


def test_reject_different_cpu_packet(monkeypatch):
    monkeypatch.setattr(run.prior.xrun, 'cpu_gate', lambda *_: {'capture': 'x'})
    monkeypatch.setattr(run, 'read', lambda _: {'packet': 'R9-Y'})
    with pytest.raises(ValueError, match='R9-Z CPU packet'):
        run.cpu_gate(run.ROOT / 'cpu_v1', {})


def test_prior_requires_raw_qualification(monkeypatch):
    monkeypatch.setattr(run.prior_audit, 'compare_audits', lambda *_: {'qualified': False})
    monkeypatch.setattr(run.prior, 'freeze', lambda: {})
    with pytest.raises(ValueError, match='qualified unchanged Y'):
        run.prior_y()


def test_reader_and_new_policy_are_frozen():
    names = set(run.sources())
    for name in run.LOCAL:
        assert run.HERE / name in names
    assert run.prior.HERE / 'CLOSURE_R9Y_20260909.json' in names
    assert all(path.exists() for path in names)


def test_fresh_baseline_screen_not_pair():
    assert run.ARM == 'incumbent_lmcache'
    assert run.PACKET == 'R9-Z'
    assert run.ROOT != run.prior.ROOT
