"""Actual CPU controls and adversarial diagnostic reduction, not GPU tests."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location('c3_boundary_probe', Path(__file__).with_name('probe.py'))
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


@pytest.fixture(scope='module')
def observed():
    probe.require_cpu_environment()
    return probe.collect()


def test_real_store_executor_controls_and_counterexamples(observed):
    verdict = probe.assess(observed)
    assert verdict['diagnostic_confirmed'], verdict['errors']
    assert verdict['runtime_correctness_qualified'] is False
    assert verdict['c3_value_established'] is False


def test_actual_child_json_boundary_preserves_numeric_map_keys(observed):
    verdict = probe.assess(json.loads(json.dumps(observed, allow_nan=False)))
    assert verdict['diagnostic_confirmed'], verdict['errors']


@pytest.mark.parametrize('case', probe.CASES)
def test_missing_case_cannot_confirm(observed, case):
    data = copy.deepcopy(observed)
    del data['cases'][case]
    assert not probe.assess(data)['diagnostic_confirmed']


@pytest.mark.parametrize('case,key,value', [
    ('pure_failure', 'stored', [11.0, 12.0]),
    ('inplace_failure', 'stored', [1.0, 2.0]),
    ('view_inplace_failure', 'stored', [1.0, 2.0]),
    ('inplace_failure', 'version', 1),
    ('inplace_failure', 'transition_receipts', 1),
    ('inplace_failure', 'validator_accepted', False),
    ('inplace_failure', 'production_methods_replaced', True),
    ('inplace_failure', 'mode', 'strict'),
    ('inplace_failure', 'error', None),
    ('inplace_failure', 'error', {'type': 'RuntimeError', 'message': 'earlier unrelated failure'}),
    ('inplace_failure', 'active_borrows', 1),
    ('inplace_failure', 'unrelated', [17.0]),
    ('inplace_failure', 'entries_after_close', 1),
    ('inplace_failure', 'cuda_initialized', True),
    ('pure_success', 'receipt', None),
    ('pure_success', 'completed_subgraphs', 0),
    ('pure_success', 'version', 0),
    ('inplace_failure', 'request', {}),
])
def test_fabricated_obligation_cannot_confirm(observed, case, key, value):
    data = copy.deepcopy(observed)
    data['cases'][case][key] = value
    assert not probe.assess(data)['diagnostic_confirmed']


def test_metadata_distinguishes_writes_aliases_and_other_effects(observed):
    rows = observed['schemas']
    assert rows['add.Tensor']['is_mutable'] is False
    assert rows['add_.Tensor']['is_mutable'] is True
    assert rows['add.out']['is_mutable'] is True
    assert rows['view.default']['is_mutable'] is False
    assert rows['view.default']['arguments'][0]['alias']['is_write'] is False
    assert 'Tag.nondeterministic_seeded' in rows['rand_like.default']['tags']
    assert rows['batch_norm.default']['is_mutable'] is False
    assert 'Tag.maybe_aliasing_or_mutating' in rows['batch_norm.default']['tags']


def test_existing_workloads_require_read_only_views_not_just_pointwise_ops(observed):
    rows = observed['existing_app_operators']
    assert rows['gru'] == ['aten::gru_cell']
    assert {'aten::t', 'aten::squeeze', 'aten::unsqueeze', 'aten::linalg_inv'} <= set(rows['kalman'])
    assert {'aten::t', 'aten::dot', 'aten::matmul', 'aten::div'} <= set(rows['conjugate_gradient'])


def test_visible_cuda_refuses_before_runtime_import(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with pytest.raises(RuntimeError, match='explicitly empty'):
        probe.require_cpu_environment()


def test_unknown_case_refuses():
    with pytest.raises(ValueError, match='unknown case'):
        probe.request_for('invented')
