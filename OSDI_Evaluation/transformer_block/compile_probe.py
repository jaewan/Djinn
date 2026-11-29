"""A40 feasibility probe for an address-independent compiled GPT-2 MLP block.

This does not integrate a compiler into Djinn. It asks whether explicit tensor
state can be rebound at new addresses while amortizing eager per-node dispatch.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time


def digest(torch, value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=2)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument(
        "--backend", choices=("inductor", "aot_eager", "eager"), required=True
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import torch
    from OSDI_Evaluation.transformer_block.program import stacked_mlp_residual

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    names = tuple(
        f"block{index}.{name}"
        for index in range(args.blocks)
        for name in ("c_fc.weight", "c_fc.bias", "c_proj.weight", "c_proj.bias")
    )
    inputs = [fixture["x0"].to("cuda:0"), fixture["x1"].to("cuda:0")]
    state = [fixture[name].to("cuda:0") for name in names]

    def explicit(x, *values):
        return stacked_mlp_residual(torch, x, *values)

    # Export is an independent structural check: every state tensor must remain
    # a placeholder and the graph may not hide tensor-valued get_attr constants.
    graph, guards = torch._dynamo.export(explicit, aten_graph=True)(inputs[0], *state)
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    hidden = [node for node in graph.graph.nodes if node.op == "get_attr"]
    if len(placeholders) != 1 + len(state) or hidden:
        raise AssertionError("compiled candidate does not have explicit tensor state")

    torch.cuda.reset_peak_memory_stats()
    compile_started = time.perf_counter_ns()
    compiled = torch.compile(
        explicit, backend=args.backend, fullgraph=True, dynamic=False
    )
    first = compiled(inputs[0], *state)
    torch.cuda.synchronize()
    compile_ms = (time.perf_counter_ns() - compile_started) / 1e6
    eager_first = explicit(inputs[0], *state)
    cold_max_abs_error = float((first - eager_first).abs().max().item())
    cold_allclose = bool(torch.allclose(first, eager_first, rtol=1e-4, atol=1e-5))
    if not cold_allclose:
        failure = dict(
            schema="djinn.compiled-explicit-state-probe/1", passed=False,
            scope="native A40 compiler feasibility; no Djinn runtime integration",
            reason="compiled cold output exceeded predeclared tolerance",
            backend=args.backend, blocks=args.blocks,
            cold_max_abs_error=cold_max_abs_error, cold_allclose=False,
            compile_and_first_ms=compile_ms,
            placeholders=len(placeholders), hidden_tensor_constants=len(hidden),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
            torch=str(torch.__version__), cuda_initialized=torch.cuda.is_initialized(),
        )
        (args.output / "RESULT.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise AssertionError("compiled cold output mismatch")

    def measure(function, values):
        samples = []
        outputs = []
        with torch.inference_mode():
            for index in range(args.warmup + args.iterations):
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                output = function(inputs[index % 2], *values)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - started) / 1e6
                if index >= args.warmup:
                    samples.append(elapsed)
                    outputs.append(output)
        return samples, outputs

    eager_times, eager_outputs = measure(explicit, state)
    compiled_times, compiled_outputs = measure(compiled, state)
    if any(not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5)
           for actual, expected in zip(compiled_outputs, eager_outputs)):
        raise AssertionError("compiled warm output mismatch")

    # New allocations force different physical addresses with unchanged logical
    # metadata. The compiled object must consume arguments, not captured backing.
    rebound = [value.clone() for value in state]
    if any(a.data_ptr() == b.data_ptr() for a, b in zip(state, rebound)):
        raise AssertionError("rebound state did not change addresses")
    rebound_times, rebound_outputs = measure(compiled, rebound)
    eager_rebound = [explicit(inputs[index % 2], *rebound)
                     for index in range(args.iterations)]
    if any(not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5)
           for actual, expected in zip(rebound_outputs, eager_rebound)):
        raise AssertionError("compiled state rebinding mismatch")

    result = dict(
        schema="djinn.compiled-explicit-state-probe/1", passed=True,
        scope="native A40 compiler feasibility; no Djinn runtime integration",
        backend=args.backend,
        blocks=args.blocks, state_tensors=len(state), placeholders=len(placeholders),
        hidden_tensor_constants=len(hidden), guard_count=len(guards),
        compile_and_first_ms=compile_ms,
        cold_max_abs_error=cold_max_abs_error, cold_allclose=cold_allclose,
        eager_median_ms=statistics.median(eager_times),
        compiled_median_ms=statistics.median(compiled_times),
        rebound_compiled_median_ms=statistics.median(rebound_times),
        compiled_max_ms=max(compiled_times), rebound_max_ms=max(rebound_times),
        maximum_allocated_bytes=torch.cuda.max_memory_allocated(),
        output_digests=[digest(torch, value) for value in compiled_outputs[:2]],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        torch=str(torch.__version__), cuda_initialized=torch.cuda.is_initialized(),
    )
    (args.output / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
