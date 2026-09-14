"""Backward-compat shim: profiling moved to djinn.wire.profiling_context.

The profiling context is a neutral, CUDA-free utility shared by client and
server; it now lives under djinn.wire so the client wire path does not import
djinn.server. This shim re-exports the SAME objects (including the process-global
profiler singleton) so existing ``djinn.server.profiling_context`` imports --
including those in frozen server modules -- keep working unchanged.
"""
from djinn.wire.profiling_context import (  # noqa: F401
    PhaseTiming,
    ProfilingContext,
    get_profiler,
    set_profiler,
    record_phase,
)
