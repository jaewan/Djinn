"""Actual startup interruption control; run under the host/GPU resource locks."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


def marked(marker):
    result = []
    for process in psutil.process_iter():
        try:
            if process.environ().get("DJINN_OWNED_QUALIFICATION") == marker:
                result.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    marker = str(root / "cell" / "djinn")
    command = [sys.executable, "-B", "-m", "OSDI_Evaluation.shared_tensor.run",
               "--output", str(root / "cell"), "--clients", "1", "--turns", "3",
               "--gpu-budget-mib", "1024", "--arms", "djinn"]
    with (root / "runner.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            observed = []
            while time.monotonic() < deadline:
                observed = [p.pid for p in marked(marker) if "--worker-child" in p.cmdline()]
                if observed:
                    break
                if process.poll() is not None:
                    raise RuntimeError("runner exited before startup interruption")
                time.sleep(.05)
            assert observed, "no GPU child observed"
            process.send_signal(signal.SIGINT)
            result = process.wait(timeout=45)
            assert result != 0
            remaining = [p.pid for p in marked(marker)]
            assert not remaining, remaining
            compute = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, check=True, timeout=10).stdout.strip()
            assert not compute, compute
            (root / "report.json").write_text(json.dumps(dict(passed=True, command=command,
                interrupted_children=observed, returncode=result, remaining_owned=remaining), indent=2))
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            for child in marked(marker):
                child.kill()


if __name__ == "__main__":
    main()
