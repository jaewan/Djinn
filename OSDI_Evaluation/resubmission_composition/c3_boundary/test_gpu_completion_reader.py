"""CPU mutations of the independent CUDA observation reader, no CUDA import."""
import copy
import pytest
from . import gpu_completion_probe as probe


def witness():
    row = dict(error=dict(type='RuntimeError', message="shape '[3]' is invalid for input of size 2"),
        pending_before=True, value=[1., 2.], version=0, other=[7.], other_version=0,
        receipts=0, active_borrows=0)
    return dict(schema='c3-completion-probe/1', prework_manifest_sha256=probe.PREWORK_SHA256,
        prefence_source_sha256=probe.PREFENCE_SHA256,
        cycles=probe.CYCLES, cleaned=True, entries_after_close=0,
        mutation_cases=[dict(case=name, error=dict(type='InvalidStateProgram', message='state_program_pure_v1: refused'),
            value=[1., 2.], version=0, receipts=0, subgraphs=0) for name in ('inplace_failure','view_inplace_failure')],
        completion_cases=[dict(row, case='prefence_control', completed_at_return=False),
                          dict(row, case='applied_runtime', completed_at_return=True)])


def test_valid_witness():
    assert probe.assess(witness())['qualified']


@pytest.mark.parametrize('mutation', [
    lambda r:r['completion_cases'].pop(),
    lambda r:r['completion_cases'].reverse(),
    lambda r:r['mutation_cases'].clear(),
    lambda r:r['completion_cases'][0].update(completed_at_return=True),
    lambda r:r['completion_cases'][1].update(completed_at_return=False),
    lambda r:r['completion_cases'][0].update(pending_before=False),
    lambda r:r['completion_cases'][1].update(pending_before=False),
    lambda r:r['completion_cases'][1].update(error=None),
    lambda r:r['completion_cases'][0].update(value=[11.,12.]),
    lambda r:r['completion_cases'][1].update(version=1),
    lambda r:r['completion_cases'][0].update(receipts=1),
    lambda r:r['completion_cases'][1].update(active_borrows=1),
    lambda r:r['completion_cases'][0].update(other_version=1),
    lambda r:r['mutation_cases'][0].update(error=None),
    lambda r:r['mutation_cases'][1].update(subgraphs=1),
    lambda r:r.update(entries_after_close=1),
    lambda r:r.update(cleaned=False),
    lambda r:r.update(prework_manifest_sha256='bad'),
    lambda r:r.update(prefence_source_sha256='bad'),
    lambda r:r.update(cycles=1),
])
def test_counterexamples_refuse(mutation):
    value=copy.deepcopy(witness())
    mutation(value)
    assert not probe.assess(value)['qualified']
