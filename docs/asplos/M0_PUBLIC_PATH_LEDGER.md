# M0 public-path call ledger

Date: 2026-08-02
Bootstrap commit: `3c82b4cc736d21dbe74c65c125481f49eda15a3d`
Scope: ordinary initialization/`from_pretrained` through output materialization

## Falsification oracle

After at most one public call, `djinn.init(...)`, an ordinary
`AutoModelForCausalLM.from_pretrained(...)` must enter Djinn's remote model path
without importing `djinn.server`. The deterministic offline test in
`tests/test_asplos_m0_public_path.py` stops at the first violated dependency.

The loader sub-oracle **PASSES** with the explicit one-call contract
`djinn.init(..., intercept_huggingface=True)`: the original loader is not called,
a metadata-bearing `nn.Module` ghost wrapper is returned, configuration/ghost
failures and unsupported loader semantics do not fall back to a local weight
load, and no manager or server module is imported. Exact loader descriptors are
restored on shutdown or failed initialization.

The offline invocation sub-oracle in
`tests/test_asplos_m0_wrapper_invocation.py` now also **PASSES**. Its
application-shaped body uses only public initialization, ordinary loading, and
ordinary model calls. The harness supplies an offline coordinator, but executes
the production ghost/fingerprint/manager auto-registration and
`DjinnCoordinator.register_remote_model` code. Registration serializes a ghost
descriptor, calls a fatal `state_dict()` sentinel zero times, and is awaited
before deterministic execution. M0 remains red because production client TCP,
worker execution/output reconstruction, and the later north-star requirements
are not exercised.

## Ordinary production path

| Stage | Production caller and callee | Evidence | State |
|---|---|---|---|
| Package import | `djinn/__init__.py:92-121` calls `_initialize()` at import time. | It wraps torch factories (`:99-101`), installs the `nn.Module.to` device shim (`:104-105`), initializes the graph builder (`:107-108`), and warms shape inference (`:111-112`). It does not install model-loader hooks. | VERIFIED statically; import gate passed. |
| Public enablement | `djinn/__init__.py:250-299` delegates `djinn.init(..., intercept_huggingface=True)` to `djinn/backend/runtime/initialization.py:110-374`. | `init_async()` validates before mutation and installs hooks transactionally. Missing `transformers`, later runtime failure, and creating-caller cancellation remove a newly owned hook. Compatible repeated init is idempotent; conflicting settings fail explicitly; a missing coordinator can retry a requested remote connection. | VERIFIED with offline subprocess: success, dependency failure, forced post-install failure/rollback/retry, retry-teardown cancellation rollback, compatible reuse, conflicting reconfiguration, and a controlled remote-retry branch. |
| Public remote connection | `_genie_init_async_impl()` constructs and starts `DjinnCoordinator` in `initialization.py:472-590`; client startup imports `djinn.wire.transport.tcp_transport` at `coordinator.py:285-299`. | The neutral TCP transport, base, and connection-pool implementations are absent; `djinn.server.transport.*` contains only backward shims to those missing modules. The successful-retry loader test doubles `_genie_init_async_impl`, and the invocation oracle injects a coordinator outside its public application body. | **FALSIFIED statically; next unsupported boundary before live model submission.** |
| Ordinary model load | Application calls `AutoModelForCausalLM.from_pretrained(...)`. | `ModelLoaderInterceptor.install_hooks()` is `djinn/frontend/core/model_loader_interceptor.py:172-228`; its hook starts at `:230`. It constructs the metadata-only model through `djinn/core/ghost_loader.py:52-123`. The ghost carries `_djinn_ghost_metadata`, which `EnhancedModelManager.register_model()` reads at `djinn/core/enhanced_model_manager.py:141-164`. | VERIFIED: the causal loader produced a zero-parameter inference-mode `nn.Module` ghost with the expected model class/task and performed no original/from-config load. Generic `AutoModel` is intercepted but fails closed because the server does not honor that exact class yet. |
| Loader failure and registration side effects | `DjinnModelWrapper` is `model_loader_interceptor.py:30-121`; unsupported loader-option filtering starts at `:345`. | Configuration/descriptor errors; explicit configs; revisions; positional model arguments; local-only, remote-code, and token options; generic `AutoModel`; training mode; extra positional forward inputs; and `generate()` raise `ModelInterceptionError`. The dormant fire-and-forget registration branch was removed. | VERIFIED: all listed cases stayed fail-closed with `local_loads=0`; a token sentinel was absent from stdout/stderr; no enhanced-manager or server import was attempted. |
| Loader lifecycle | `install_model_loader_hooks_with_status()` and `uninstall_model_loader_hooks()` are `model_loader_interceptor.py:422-445`; internal resource cleanup is `initialization.py:377-405` and `:784-848`. | Installation is serialized and rolls back owned partial/failed transitions. Uninstall (`model_loader_interceptor.py:399-414`) restores raw descriptors only while Djinn still owns them. Internal cleanup clears closed resources/tasks for tests and future lifecycle design; it is not a public shutdown contract. | VERIFIED: 32 parallel install calls, exact descriptor identity after uninstall, repeated-init executor identity, fresh executor after internal cleanup, forced init failure rollback/successful retry, and retry-teardown async cancellation rollback. |
| Ghost-wrapper invocation | `DjinnModelWrapper.forward()` at `model_loader_interceptor.py:56-91` validates narrow input binding and submits `manager.execute_model(...)` through `blocking_async_bridge.py:41-71`. | The manager is constructed and executed on one private loop thread rather than nesting `run_until_complete` in the application loop. The synchronous `nn.Module` call still blocks its caller. One positional `input_ids` plus keyword inputs is verified; duplicate/excess positional binding fails closed. | VERIFIED offline from both synchronous and already-running-loop callers. Concurrent first registration and live cancellation remain unproven. |
| Invocation-loop lifecycle | `BlockingAsyncBridge` is `blocking_async_bridge.py:29-177`; internal cleanup is `initialization.py:784-848`. | Accepted coroutines are queued before a stop callback can overtake them. Shutdown cancels pending work, joins the loop thread, and permits restart. Process exit has a best-effort cleanup hook. | VERIFIED with 32 parallel submitters, exception propagation, reentry rejection, pending-work cancellation, restart, and zero live bridge threads after runtime shutdown. |
| Ghost registration | `EnhancedModelManager.execute_model()` auto-registers at `enhanced_model_manager.py:174-207`; `register_model()` forwards metadata at `:141-172`; the descriptor/weights branch is `coordinator.py:1448-1566`. | The oracle runs all of those production decisions through real secure request serialization. The decoded request has `ghost=True`, the expected model identity/descriptor, empty `weight_ids`, no `weights_binary`, and `state_dict_calls=0`. The network send itself is doubled. | VERIFIED offline through serialized request construction; live transport/worker handling unproven. |
| Model message contract | Production coordinator imports `djinn.wire.transport.protocol.MessageType`; the intended neutral module was absent after the earlier wire relocation. It is restored at `djinn/wire/transport/protocol.py:1-35`. | Exact byte assignments are pinned by `tests/test_wire_transport_protocol.py`, including register `0x05`, execute `0x06`, and error `0xFF`. | VERIFIED compatibility restoration; no new protocol version. |
| Explicit remote-device alternative | `nn.Module.to('remote_accelerator:0')` is patched in `djinn/core/device_compatibility.py:76-200` and replaces parameters/buffers with `LazyTensor`s at `:95-176`. Operations then enter `LazyTensor.__torch_dispatch__` at `djinn/frontend/core/lazy_tensor.py:808-1082`. | This requires an extra non-ordinary device conversion after locally loading weights and is not connected to `from_pretrained`. Mixed concrete/LazyTensor inputs outside capture force eager materialization at `lazy_tensor.py:935-970`. | Latent/manual path, not the required ordinary loader path. |
| Materialization trigger | `LazyTensor.__torch_dispatch__` materializes value-demanding ops at `lazy_tensor.py:850-933`; explicit `materialize()` is `:2258-2303`; scalar/list/numpy triggers are `:3605-3731`. | `materialize()` selects remote only when both coordinator and server address are already visible at `:2272-2290`. Runtime initialization is asynchronous, and this method does not await its completion. | Latent; not reached from ordinary load. |
| Remote graph build | `_materialize_remote()` is `lazy_tensor.py:2364-2560`. | It imports `djinn.server.optimizations.smart_subgraph_builder` and `djinn.server.subgraph_cache` before checking the coordinator (`:2371-2381`). | FALSIFIED client/server boundary; later than wrapper invocation. |
| Model submission | `EnhancedModelManager._execute_via_cache()` calls `coordinator.execute_remote_model(...)` at `enhanced_model_manager.py:220-258`; production serialization/framing is `coordinator.py:1726-1854`. | The offline invocation oracle replaces this method with a deterministic double. It therefore proves manager routing and structured result passthrough, not the client TCP framing or output decoder. | Unsupported after the earlier public-connection boundary. |
| Subgraph submission | `_materialize_remote()` calls `coordinator.execute_remote_subgraph(...)` at `lazy_tensor.py:2527-2538`. The coordinator method is `djinn/core/coordinator.py:789-1169`; it serializes with client-safe `djinn.wire.fast_serialization` at `:956-980` and sends message type `0x03` at `:1002-1029`. | The client-side serialization dependency is neutral, but this separate route has not been reached through the ordinary model path. | Partially supported statically only. |
| Output reconstruction | The coordinator reads a result frame at `coordinator.py:1031-1124`, calls `djinn.wire.serialization.deserialize_tensor` at `:1126-1134`, and returns the CPU tensor at `:1155-1164`. | Only a single tensor is reconstructed on this subgraph path; Hugging Face structured-output preservation is not demonstrated here. | Partially supported statically only. |
| Async caller behavior | `_materialize_remote()` creates a loop only for synchronous callers at `lazy_tensor.py:2540-2551`. With a running loop it falls back to local execution at `:2552-2556`. | The normal async path is not remote. | FALSIFIED statically; later than wrapper invocation. |

## Deterministic artifact

Command:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q -s \
  tests/test_asplos_m0_wrapper_invocation.py
```

The subprocess blocks every `djinn.server` import and uses an offline fake
`transformers` module. It is CPU-executed with CUDA hidden, but the host wheel is
`torch 2.5.1+cu121`; therefore this is a lower-rung boundary artifact, not the
decisive CPU-only-wheel/no-driver M0 result. Historical nested-loop and missing-
protocol failures plus the passing result are stored under
`artifacts/asplos/m0_wrapper_invocation_20260802/`. The full non-GPU regression
artifact records 404 passed and 13 deselected tests.

## Claim state

- **Supported:** one explicit public initialization call intercepts supported
  ordinary Hugging Face auto-model loading without local weights, eager manager
  registration, or server imports.
- **Supported:** requested interception fails closed when its dependency or
  ghost construction is unavailable or when caller semantics cannot yet be
  preserved remotely.
- **Supported:** loader hooks are process-lifecycle safe for the tested
  install/repeat/shutdown/failure/retry matrix and restore exact descriptors.
- **Supported at the offline boundary:** ordinary sync and active-loop calls
  reach awaited production manager registration without local weights or
  client-side server imports and preserve the coordinator's tensor mapping.
- **Partially supported:** the inner ghost reaches production descriptor request
  serialization, but the actual client socket, worker, and production output
  decoder have not run.
- **Falsified:** the latent remote materialization method is client-safe.
- **Partially supported:** a client-safe subgraph serializer and CPU tensor
  deserializer exist behind the unsupported boundaries.
- **Falsified statically:** public remote initialization has its intended neutral
  protocol enum again, but its neutral TCP transport implementation is absent.
- **Proposed:** a strict public loopback-init oracle and neutral transport repair,
  followed by production client framing/output reconstruction and then a
  decisive CPU-only client/live-worker run.
