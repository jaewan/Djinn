# Boundary argument for the narrowed ASPLOS paper

Status: revised for the authoritative A40 evidence, 2026-08-13.

## Where the remote seam sits

A remote GPU system must choose where local program intent becomes a remote
request. Three broad cut points expose different information.

- A CUDA/runtime seam receives allocations, copies, and kernel launches. It can
  preserve a CUDA-shaped execution interface, but framework-level distinctions
  such as model identity, an activation module path, or an explicitly owned
  persistent tensor are not intrinsic to that seam.
- An application or serving seam receives a predeclared request such as a
  completion, embedding, or application RPC. It can have a small CPU client,
  but behavior outside that request schema requires a new server-side endpoint.
- Djinn places its seam at framework model/tensor operations. The client carries
  metadata-only model/tensor objects and sends negotiated operations to a CUDA
  worker. This placement can express a declared subset of ordinary model and
  tensor interactions without turning each application into a model-specific
  serving endpoint.

The argument is about the capability enabled by this placement, not universal
coverage. The implementation must still negotiate, validate, and fail closed on
each supported operation.

## The current declared subset

The A40 evidence supports the following public behavior:

- pinned `AutoModelForCausalLM` metadata-only loading and remote invocation for
  the validated causal-model classes and argument forms;
- structured causal-LM logits with declared withheld worker-owned fields;
- lazy tensor subgraphs that materialize remotely;
- explicit persistent tensor ownership, read/write/close, leases, phase-directed
  park/restore, and worker-side lazy consumption;
- output activation capture and patch at one named module boundary; and
- session fencing, supervised worker generations, finite admission, typed
  overload, and idempotent close.

The implementation refuses unsupported semantics instead of loading weights or
computing a substitute locally. The Job 5 CLIP cell demonstrates that boundary:
the local `CLIPModel` reference is reproducible, while intercepted generic
`AutoModel` raises `ModelInterceptionError` before worker registration.

This paper therefore does not say “arbitrary PyTorch,” “unmodified PyTorch,” or
“general transparency.” Multiple positional model inputs, duplicate
`input_ids`, `generate()`, training, generic `AutoModel`, arbitrary Python
effects, custom native code, and unsupported structured outputs remain outside
the contract.

## Why the boundary is consequential

The boundary is useful only if it preserves behavior that a model-specific
serving request does not naturally expose. The current evidence contains two
examples.

First, the activation-intervention application names DistilGPT-2 block 3,
captures its output into worker-owned persistent state, and patches a later
forward. Capture and identity substitution perturb logits by 0.0; the
cross-prompt result matches the resident fp32 oracle within the declared fp16
tolerance with identical top-5 output. The patch has a measured effect, a
foreign session is refused, and the handle closes. The intermediate activation
does not need to become a client tensor.

Second, the explicit-state application persists a 64 MiB tensor once, carries
it through five idle/restore/transform rounds, and consumes it through a lazy
worker-side subgraph. All fifteen remote-arm results are correct. A phase signal
changes measured idle residency from 64 MiB to zero; this establishes that the
declared state mechanism controls the measured path.

These are two applications from different classes, not evidence for every
framework program. CLIP is the counterexample that keeps the denominator
visible.

## The GPU-free consequence

Because the client represents remote objects without installing the CUDA
runtime used by the worker, the client can run with CPU-only PyTorch. On the A40
host, the restored client environment contains 1,047,279,528 bytes of
site-packages (0.975 GiB), versus 7,066,923,082 bytes (6.582 GiB) for the
CUDA/server environment, a measured 6.748x ratio. The client reports zero CUDA
devices and imports no `djinn.server` module.

Twenty fresh CPU-only processes join one warm GPT-2-XL worker and complete a
real forward in 1,220.454 ms median and 1,236.559 ms interpolated p95. This is a
warm-fleet client-join result. The anchor’s one-time registration is not a
matched GPU-worker cold-start baseline, so the paper makes no GPU cold-start
speedup claim.

## Explicit semantics, not inferred lifecycle

The state result comes from an explicit persistent-state contract and explicit
`IO_WAIT`/`COMPUTE` barriers. It does not come from automatic lifecycle
inference, the Text/Data/Stack taxonomy, or reactive paging. Those mechanisms
must not receive an evaluation bar.

Similarly, the A40 fleet result establishes one conservative supported point
under a frozen workload. It does not establish that framework interposition
improves maximum density or economics. The contribution is the combination of
a GPU-free declared surface, consequential below-serving-API operations,
explicit state semantics, and bounded failure behavior.

## Figure caption

**Framework-operation interposition.** CUDA remoting cuts below framework
semantics; application/serving RPC cuts above them at a fixed request schema;
Djinn cuts at a negotiated model/tensor-operation boundary. The placement lets a
CPU-only client express the declared operations evaluated in this paper. It does
not imply support for arbitrary PyTorch behavior.
