"""Locate the checked-out code independently of the benchmark inputs and output."""
import os
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BENCH = TOOLS.parent
RUNTIME = BENCH.parent
BASE = Path(os.environ.get("H2_EVIDENCE", Path.cwd() / "runs_h2")).expanduser().resolve()
H2 = Path(os.environ.get("H2_ARCHIVE", BASE)).expanduser().resolve()


def recorded_trace(header, evidence):
    """Find the exact recorded trace, including after an evidence directory moves."""
    from workload.trace import sha256
    original = Path(header["trace"])
    candidates = (evidence / "traces" / original.name, H2 / "traces" / original.name, original)
    for path in candidates:
        if path.is_file() and sha256(path) == header["trace_sha256"]:
            return path
    if any(path.is_file() for path in candidates):
        raise ValueError(f"no matching trace digest for {original.name}")
    return original
