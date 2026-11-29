"""Shared helpers preserve effect binding and client-safe identity imports."""
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from djinn.core.operator_semantics import schema_argument_values
from djinn.core import operator_identity as canonical
from djinn.frontend.core import operator_identity as compatibility


def test_compatibility_identity_is_one_implementation_and_handoff():
    for name in canonical.__all__:
        assert getattr(compatibility, name) is getattr(canonical, name)
    identity = canonical.identity_from_callable(torch.ops.aten.add.Tensor)
    compatibility.record_capture_identity('aten::add', identity)
    assert canonical.consume_capture_identity('aten::add') is identity
    assert compatibility.consume_capture_identity('aten::add') is None


def test_new_core_helpers_do_not_import_worker_or_initialize_cuda():
    code = '''
import sys
import torch
assert not torch.cuda.is_initialized()
from djinn.core.operator_identity import identity_from_callable, resolve
from djinn.core.operator_semantics import schema_argument_values
assert resolve(identity_from_callable(torch.ops.aten.add.Tensor)) is torch.ops.aten.add.Tensor
assert not torch.cuda.is_initialized()
assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_effect_binding_preserves_values_kwonly_and_omitted_defaults():
    schema = torch.ops.aten.add.Tensor._schema
    x, y = torch.ones(2), torch.zeros(2)
    supplied = list(schema_argument_values(schema, (x, y), {}))
    assert [arg.name for arg, value in supplied] == ['self', 'other']
    assert supplied[0][1] is x and supplied[1][1] is y
    supplied = list(schema_argument_values(schema, (x,), {'other': y, 'alpha': 3}))
    assert [arg.name for arg, value in supplied] == ['self', 'other', 'alpha']
    assert supplied[-1][1] == 3


def test_binding_retains_argument_alias_annotations_for_out_effect():
    schema = torch.ops.aten.add.out._schema
    x, y, target = torch.ones(2), torch.zeros(2), torch.empty(2)
    supplied = dict((arg.name, (arg, value)) for arg, value in
                    schema_argument_values(schema, (x, y), {'out': target}))
    argument, value = supplied['out']
    assert argument.alias_info.is_write
    assert value is target
    assert 'alpha' not in supplied


def test_binder_enumerates_supplied_arguments_without_call_validation():
    # The original helper intentionally is not a Python signature binder.
    # Invalid duplicate arguments still belong to the route/native validator.
    schema = SimpleNamespace(arguments=[
        SimpleNamespace(name='a', kwarg_only=False),
        SimpleNamespace(name='flag', kwarg_only=True),
        SimpleNamespace(name='b', kwarg_only=False),
    ])
    assert [(a.name, value) for a, value in schema_argument_values(
        schema, (10, 20), {'a': 99})] == [('a', 99), ('b', 10)]


def test_migrated_effect_monitors_share_binder_identity():
    from djinn.frontend.core import remote_tensor_v2
    from djinn.server import storage_graph_m0, guarded_semantic_capsule
    for module in (remote_tensor_v2, storage_graph_m0, guarded_semantic_capsule):
        assert module._schema_argument_values is schema_argument_values
