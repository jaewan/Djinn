"""A peak correction must change the actual gate, not just a final table."""
import pytest
import torch

from comparison_reduce import OUTPUTS, UPDATES, row_checks


def fixture():
    phases = {'park_initial'} | {'park_' + u for u in UPDATES} | {'compute_' + u for u in UPDATES}
    steps = set(OUTPUTS) | phases | {'close_A', 'close_B'}
    values = {name: torch.ones(1) for name in OUTPUTS}
    reference = {'reference': {u: torch.ones(1) for u in UPDATES},
                 'native_initial': torch.ones(1), 'native_B': torch.ones(1)}
    row = {'cut': 0, 'execution': {name: {
        'visits': [1] if name in UPDATES else [0, 1],
        'weight_bytes': 0, 'cuda_peak_allocated': 1} for name in OUTPUTS},
        'close_responses': {k: {'status': 'success'} for k in ('closed', 'B_closed')},
        'phase_responses': {k: True for k in phases},
        'client_ms': {k: 1. for k in steps}, 'episode_ms': 100.,
        'resources': {'cuda_peak_allocated': 1, 'VmHWM': 1},
        'client_resources': {'VmHWM': 1}}
    args = {'arm': 'djinn', 'layers': 2, 'resource': {
        'gpu_ceiling_gib': 10 / 1024**3, 'host_ceiling_gib': 10 / 1024**3}, 'placement': {}}
    return row, values, reference, args


def test_early_peak_changes_independent_qualification_verdict():
    row, values, reference, args = fixture()
    assert all(row_checks(row, values, reference, **args).values())
    row['execution']['donor']['cuda_peak_allocated'] = 11
    checks = row_checks(row, values, reference, **args)
    assert not checks['gpu_budget'] and not all(checks.values())


@pytest.mark.parametrize('invalid', [None, -1, float('nan'), True, '1'])
def test_invalid_operation_peak_cannot_qualify(invalid):
    row, values, reference, args = fixture()
    assert all(row_checks(row, values, reference, **args).values())
    row['execution']['capture']['cuda_peak_allocated'] = invalid
    with pytest.raises((KeyError, TypeError, ValueError)):
        row_checks(row, values, reference, **args)


def test_missing_operation_peak_cannot_qualify():
    row, values, reference, args = fixture()
    del row['execution']['B']['cuda_peak_allocated']
    with pytest.raises((KeyError, ValueError)):
        row_checks(row, values, reference, **args)
