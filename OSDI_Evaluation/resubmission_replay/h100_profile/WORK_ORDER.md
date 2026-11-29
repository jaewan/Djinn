# H100 performance attribution

Owner requests detailed design/implementation review and actual profiling of
Djinn versus the retained and recompute baselines after the accepted first H100
pilot. This authorizes profiling, not silently changing the production algorithms
or replacing the complete endpoint. Keep accepted captures immutable.

Use the accepted pinned13B checkpoint, exact2048 inputs, FP16/eager/no-KV,
all complete `[1,2048,32000]` FP32 owning CPU-client outputs and same resource
limits. New diagnostic scopes reference accepted per-arm qualification/audit and
independent native captures. All originally qualified source files must still
match before diagnostic launch; new observer sources receive their own snapshot.

Prospective light diagnostics: sequential recompute, retained, Djinn; each has one
cut10 warmup followed by cut1 and cut39. Keep the existing eight-operation episode
and five complete outputs. Use delegate-only scalar wall/process/thread-CPU spans.
Baseline recv_into chunk timings are aggregated to bound observer event count.
No new tensor copy, value scan, synchronization, hashing or evidence I/O belongs
inside the light observer. Existing production copies/hashes remain measured.

Separate heavy diagnostics: retained and Djinn, same episode layout, but Kineto
captures only the cut39 case's first identity response (ordinal2 after recipient
and donor captures). CPU+CUDA activity, no stack, shape or memory recording.
Profiler traces are exported after the worker finishes; its instrumentation and
stop synchronization mean these request wall times are not light/pilot timings.
Report actual observed CUDA kernels and D2H separately from host-return clocks.

Use the full-GPU UUID-bound exclusive guard, finite900-second role deadline,
fresh output directories and serialized arms. Preserve failures. Downloads,
bulk hashes and unrelated CPU jobs must be absent during profiled episodes.
Run focused observer/audit tests, then independently audit full outputs, source,
guard, ownership/closure, timing scope and exact observer restoration. Do not
weaken a reducer or omit outputs to produce a favorable trace.

Report nested spans and overlapping client/server intervals explicitly. Use a
nonoverlapping critical-path partition only when its observed ordering supports
one. Body reads include wait for server work; writer.write is enqueue/copy,
writer.drain is backpressure; neither alone is network delivery. Host-return model
spans are not CUDA kernel durations. Distinguish measured costs, code-inspection
inferences, architecture-required endpoint work and avoidable implementation work.
The original pilot's losses remain unchanged; no new significance claim follows.
