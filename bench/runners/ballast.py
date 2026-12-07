"""GPU memory ballast (SPEC 'Memory budget'): a separate process holds (total - B) bytes for the whole run.

Usage (normally started by a runner): python -m runners.ballast BYTES   (prints 'ready', holds until stdin closes)
"""
import subprocess
import sys


def ballast_bytes(total, budget):
    if budget is None:
        return 0
    if budget > total:
        raise ValueError(f"budget {budget} exceeds GPU total {total}")
    return total - budget


def start(nbytes, python=sys.executable, cwd=None):
    """Start the ballast and wait until it holds the memory; returns the Popen (close stdin to stop)."""
    p = subprocess.Popen([python, "-m", "runners.ballast", str(nbytes)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, cwd=cwd)
    line = p.stdout.readline().strip()
    if line != "ready":
        p.kill()
        raise RuntimeError(f"ballast failed: {line!r}")
    return p


def stop(p):
    if p is not None:
        p.stdin.close()
        p.wait(timeout=30)


def main():
    import torch
    buf = torch.empty(int(sys.argv[1]), dtype=torch.uint8, device="cuda")  # noqa: F841 (held until exit)
    torch.cuda.synchronize()
    print("ready", flush=True)
    sys.stdin.read()  # parent closes stdin to stop us


if __name__ == "__main__":
    main()
