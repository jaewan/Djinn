"""Strict R9-AJ lane binding for the qualified A40 observation/cleanup guard.

The monitor algorithm, resource checks, credential filtering and owned-group
cleanup are reused unchanged. Its sampled functional discipline supports these
exploratory pilots; it is not a publication timing/repetition qualification.
No lane gets authority to run arbitrary commands or to acquire another device.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import importlib
import json
from pathlib import Path
from unittest.mock import patch

from OSDI_Evaluation.resubmission_replay.actual_roster import guard as inherited

BASE = "OSDI_Evaluation.resubmission_replay.campaign_readiness"
LANES = {
    "switching": (BASE + ".switching", frozenset({"reference", "baseline", "public"})),
    "forward": (BASE + ".forward", frozenset({"reference", "native", "public"})),
    "retirement": (BASE + ".retirement", frozenset({"reference", "baseline", "public"})),
    "retirement_owned": (BASE + ".retirement_owned", frozenset({"reference", "baseline", "public"})),
    "selected_switching": (BASE + ".selected_switching", frozenset({"reference", "baseline", "public"})),
}
SCHEMA = inherited.SCHEMA


@contextmanager
def configured(lane):
    """Temporarily replace profile seams, not guard behavior; always restore."""
    if lane not in LANES:
        raise ValueError("unknown declared R9-AJ lane")
    package, roles = LANES[lane]
    protocol = importlib.import_module(package + ".protocol")
    with patch.object(inherited, "p", protocol), \
            patch.object(inherited, "MODULE", package + ".service"), \
            patch.object(inherited, "ROLES", roles):
        yield


def validate_launch(lane, scope_path, command):
    with configured(lane):
        spec, binding = inherited.validate_launch(scope_path, command)
    binding.update(lane=lane, guard_adapter=BASE + ".guard")
    return spec, binding


def execute(lane, spec, binding, command, log_path):
    # Recheck the strict route at the actual launch boundary. A caller cannot
    # swap another scope/role into a previously approved binding.
    checked, expected = validate_launch(lane, binding["scope_path"], command)
    if checked != spec or expected != binding:
        raise ValueError("R9-AJ launch binding changed after validation")
    with configured(lane):
        return inherited.execute(spec, binding, command, log_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=tuple(LANES), required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--lock-dir", type=Path, default=Path("/tmp/djinn-resource-locks"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    spec, binding = validate_launch(args.lane, args.scope, command)
    args.lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for name in ("host-performance.lock", "gpu0.lock", "gpu0-a40.lock"):
            lock = stack.enter_context((args.lock_dir / name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = execute(args.lane, spec, binding, command, args.log)
    print(json.dumps({key: status[key] for key in
                      ("returncode", "failure", "elapsed_s", "final_own")}))
    return 0 if status["returncode"] == 0 and status["failure"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
