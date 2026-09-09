"""Client-boundary and fail-closed oracle for tensor materialization.

`tests/test_gpu_free_client.py` proves that `import djinn` loads zero server
modules, but the ASPLOS plan requires the boundary to hold *through*
`materialize()`, which is where the client actually needs graph-building and
cache code.  The import-linter contract exempts the frontend->server edges in
`lazy_tensor` on the grounds that they belong to an optional local-executor path
that "never fires on a pure client"; those two edges are in fact on the remote
materialization path, which is the pure-client path.

This oracle pins both properties that M0 requires of materialization:

1. materializing a captured tensor against a connected worker attempts no
   `djinn.server` import;
2. when the remote path cannot complete, materialization raises instead of
   quietly returning a locally computed tensor.

Property 2 matters more than it looks.  A CPU-only client that silently
computes the answer itself still matches a fully resident local reference, so
every correctness check in the M0 matrix would pass while nothing ran on the
worker.

Scope: the worker double deliberately does not implement subgraph execution, so
this oracle proves the boundary and the failure contract.  End-to-end remote
materialization over the wire is not claimed here.
"""

from tests.asplos_client_harness import (
    CLIENT_PRELUDE as _CLIENT_PRELUDE,
    CLIENT_PRELUDE_SERVER_VISIBLE as _CLIENT_PRELUDE_SERVER_VISIBLE,
    run_client_subprocess as _run_client_subprocess,
)


def test_materialization_holds_the_client_boundary_and_fails_closed():
    """Materialization must stay client-safe and must not degrade to local."""

    body = r'''
# The worker double answers initialization but intentionally has no handler for
# subgraph execution, so the remote materialization path cannot succeed.
worker = WorkerDouble(reserve_band_socket())
worker.start()

init_result = djinn.init(server_address=worker.address, auto_connect=True)

# Ordinary PyTorch on the Djinn device: factory interception captures this.
captured = torch.randn(2, 3, device="remote_accelerator:0")
doubled = captured * 2
captured_type = type(captured).__name__

# Imports attempted before materialization, so the delta is attributable.
blocked_before_materialize = list(attempted_server_imports)
server_modules_before_materialize = server_modules_imported()

materialized = None
failure = None
try:
    materialized = doubled.materialize()
except BaseException as exc:
    failure = "%s: %s" % (type(exc).__name__, exc)

blocked_during_materialize = [
    name for name in attempted_server_imports if name not in blocked_before_materialize
]
server_modules_after_materialize = server_modules_imported()

asyncio.run(shutdown_runtime())
worker.stop()

print("init_status=", init_result.get("status"))
print("init_gpu_count=", init_result.get("gpu_count"))
print("captured_type=", captured_type)
print("blocked_before_materialize=", blocked_before_materialize)
print("blocked_during_materialize=", blocked_during_materialize)
print("server_modules_before_materialize=", server_modules_before_materialize)
print("server_modules_after_materialize=", server_modules_after_materialize)
print("materialized_type=", type(materialized).__name__)
print("materialized_value=", materialized)
print("failure=", failure)
print("observed_message_types=", worker.observed_message_types())
print("handler_errors=", worker.handler_errors)

assert init_result.get("status") == "success", init_result
assert init_result.get("gpu_count") == SENTINEL_GPU_COUNT, init_result
assert captured_type == "LazyTensor", captured_type

# 1. The client boundary must hold through materialize().
assert blocked_during_materialize == [], blocked_during_materialize
assert server_modules_after_materialize == [], server_modules_after_materialize

# 2. A requested remote materialization that cannot complete must fail loudly.
assert failure is not None, (
    "materialize() returned a locally computed tensor instead of failing: %r"
    % (materialized,)
)
assert materialized is None, materialized
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "materialization crossed the client boundary or degraded to local\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_captured_tensor_materializes_from_the_worker_over_the_wire():
    """A captured program must materialize from worker bytes, not local compute.

    The worker double applies a transform no client path performs, so the
    returned values can only have come off the wire.
    """

    body = r'''
from djinn.wire.fast_serialization import FastSerializer

# A worker-only transform. The client submitted `* 2`, so a local fallback
# would produce visibly different values.
WORKER_SCALE = 100.0
WORKER_BIAS = 7.0

worker = WorkerDouble(reserve_band_socket())
received_subgraphs = []
received_inputs = []


@worker.handle(EXECUTE_SUBGRAPH_REQUEST)
def handle_subgraph(payload):
    message, tensors = FastSerializer.deserialize_subgraph(payload)
    received_subgraphs.append(
        {
            "operations": len(getattr(message, "operations", []) or []),
            "tensor_ids": sorted(tensors),
        }
    )
    assert tensors, "worker received a subgraph with no input tensors"
    inbound = next(iter(tensors.values()))
    assert not type(inbound).__name__ == "LazyTensor", "input arrived unmaterialized"
    received_inputs.append(inbound.clone())
    return subgraph_result_frame(inbound * WORKER_SCALE + WORKER_BIAS)


worker.start()

init_result = djinn.init(server_address=worker.address, auto_connect=True)

captured = torch.randn(2, 3, device="remote_accelerator:0")
doubled = captured * 2

materialized = None
failure = None
try:
    materialized = doubled.materialize()
except BaseException as exc:
    import traceback
    failure = "%s: %s" % (type(exc).__name__, exc)
    traceback.print_exc()

server_modules = server_modules_imported()
asyncio.run(shutdown_runtime())
worker.stop()

expected = None
if received_inputs:
    expected = received_inputs[0] * WORKER_SCALE + WORKER_BIAS

print("init_status=", init_result.get("status"))
print("failure=", failure)
print("observed_message_types=", worker.observed_message_types())
print("handler_errors=", worker.handler_errors)
print("received_subgraphs=", received_subgraphs)
print("materialized_type=", type(materialized).__name__)
print("materialized=", materialized)
print("expected_from_worker=", expected)
print("attempted_server_imports=", attempted_server_imports)
print("server_modules=", server_modules)

assert init_result.get("status") == "success", init_result
assert worker.handler_errors == [], worker.handler_errors
assert failure is None, failure
assert EXECUTE_SUBGRAPH_REQUEST in worker.observed_message_types(), (
    worker.observed_message_types()
)
assert len(received_subgraphs) == 1, received_subgraphs
assert received_subgraphs[0]["operations"] >= 1, received_subgraphs

# The values can only have come from the worker: the client asked for `* 2`.
assert isinstance(materialized, torch.Tensor), type(materialized)
assert not type(materialized).__name__ == "LazyTensor", type(materialized)
assert torch.allclose(materialized, expected), (materialized, expected)

# And the boundary held throughout.
assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "captured tensor did not materialize from worker bytes\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_server_subgraph_shims_still_reexport_relocated_symbols():
    """Worker-side callers of the pre-relocation paths must keep working."""

    import djinn
    from djinn.frontend.graph.smart_subgraph_builder import (
        SmartSubgraphBuilder as GraphSmartBuilder,
    )
    from djinn.frontend.graph.subgraph_builder import RemoteSubgraph as GraphRemoteSubgraph
    from djinn.frontend.graph.subgraph_builder import SubgraphBuilder as GraphBuilder
    from djinn.frontend.graph.subgraph_cache import get_subgraph_cache as graph_get_cache
    from djinn.server.optimizations.smart_subgraph_builder import (
        SmartSubgraphBuilder as ShimSmartBuilder,
    )
    from djinn.server.subgraph_builder import RemoteSubgraph as ShimRemoteSubgraph
    from djinn.server.subgraph_builder import SubgraphBuilder as ShimBuilder
    from djinn.server.subgraph_cache import get_subgraph_cache as shim_get_cache

    assert ShimBuilder is GraphBuilder
    assert ShimRemoteSubgraph is GraphRemoteSubgraph
    assert ShimSmartBuilder is GraphSmartBuilder
    assert shim_get_cache is graph_get_cache
    # The lazy top-level exports must resolve to the client-safe modules now.
    assert djinn.SubgraphBuilder is GraphBuilder
    assert djinn.SmartSubgraphBuilder is GraphSmartBuilder
    assert djinn.SmartSubgraphBuilder.__module__ == (
        "djinn.frontend.graph.smart_subgraph_builder"
    )


def test_materialization_does_not_compute_locally_when_remote_fails():
    """With the server package installed, a remote failure must still raise.

    A pure client cannot even import the local executor, so the silent fallback
    only reproduces where ``djinn.server`` is importable -- which is exactly the
    machine every correctness comparison in the M0 matrix runs on.
    """

    body = r'''
worker = WorkerDouble(reserve_band_socket())
worker.start()

init_result = djinn.init(server_address=worker.address, auto_connect=True)

captured = torch.randn(2, 3, device="remote_accelerator:0")
doubled = captured * 2

materialized = None
failure = None
try:
    materialized = doubled.materialize()
except BaseException as exc:
    failure = "%s: %s" % (type(exc).__name__, exc)

asyncio.run(shutdown_runtime())
worker.stop()

print("init_status=", init_result.get("status"))
print("server_visible=", BLOCK_SERVER_IMPORTS is False)
print("materialized_type=", type(materialized).__name__)
print("materialized_value=", materialized)
print("failure=", failure)
print("observed_message_types=", worker.observed_message_types())
print("handler_errors=", worker.handler_errors)
print("attempted_server_imports=", sorted(set(attempted_server_imports))[:8])

assert init_result.get("status") == "success", init_result
assert BLOCK_SERVER_IMPORTS is False, "this oracle needs the server package visible"
# The whole point: no locally computed tensor may be returned here.
assert failure is not None, (
    "materialize() silently computed the result locally: %r" % (materialized,)
)
assert materialized is None, materialized
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE_SERVER_VISIBLE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "materialization silently degraded to local execution\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
