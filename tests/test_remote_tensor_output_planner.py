"""Server-side metadata safety, independently of frontend capture refusal."""
from types import SimpleNamespace

import pytest
import torch

from djinn.core.operator_identity import identity_from_callable
from djinn.core.remote_tensor_region import REGION_SCHEMA
from djinn.server.remote_tensor_groups import plan_output


def node(function, inputs, output, **kwargs):
    return dict(operator=identity_from_callable(function).to_dict(),
                args={'tuple': [{'tensor': name} for name in inputs]},
                kwargs={'dict': {key: {'tensor': value} for key, value in kwargs.items()}},
                outputs=[output])


def plan(values, nodes, export, payload_bytes=32):
    versions = {sid: 0 for sid, _ in values.values()}
    record = SimpleNamespace(handles=dict(values), versions=versions)
    runtime = SimpleNamespace(max_handles=256, max_bytes=16 << 20, worker_epoch='planner-test')
    request = dict(op='observe', nodes=nodes, expected_versions=dict(versions),
                   materialize_bytes=payload_bytes,
                   region=dict(schema=REGION_SCHEMA, exports=[export]))
    return record, plan_output(runtime, record, request)


def test_duplicate_arguments_and_distinct_views_keep_alias_geometry():
    base = torch.empty((2, 4), device='meta')
    transposed = base.t()
    values = {'x': ('shared', base), 'same': ('shared', base),
              'view': ('shared', transposed)}
    record, result = plan(values, [
        node(torch.ops.aten.add_.Tensor, ['x', 'same'], 'group:write'),
        node(torch.ops.aten.clone.default, ['view'], 'group:result'),
    ], 'group:result')
    assert record.handles['x'][1] is record.handles['same'][1]
    assert transposed.shape == (4, 2) and transposed.stride() == (1, 4)
    assert result['geometry'] == ((((4, 2), 'torch.float32'),),)
    assert result['payload_bytes'] == 32


def test_keyword_out_preserves_existing_geometry():
    x = torch.empty((2, 4), device='meta')
    out = torch.empty((4, 2), device='meta').t()
    record, result = plan({'x': ('x', x), 'out': ('out', out)}, [
        node(torch.ops.aten.add.out, ['x', 'x'], 'group:result', out='out'),
    ], 'group:result')
    assert record.handles['group:result'][1] is out
    assert out.stride() == (1, 2)
    assert result['payload_bytes'] == 32


def test_keyword_out_resize_is_refused_by_server_planner():
    x = torch.empty(8, device='meta')
    out = torch.empty(2, device='meta')
    with pytest.raises(ValueError, match='metadata mutation/resize unsupported'):
        plan({'x': ('x', x), 'out': ('out', out)}, [
            node(torch.ops.aten.add.out, ['x', 'x'], 'group:result', out='out'),
        ], 'group:result')


def test_high_rank_strided_output_uses_logical_payload_geometry():
    x = torch.empty((2,) * 8, device='meta').transpose(0, 7)
    _, result = plan({'x': ('x', x)}, [
        node(torch.ops.aten.clone.default, ['x'], 'group:result'),
    ], 'group:result', payload_bytes=1024)
    assert result['geometry'] == ((((2,) * 8, 'torch.float32'),),)
    assert result['payload_bytes'] == 1024
