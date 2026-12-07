"""MPS control daemon with a short private pipe directory (user-level, no root, no mode change).

Use as a context manager; the daemon is always told to quit in __exit__ (and
the pipe directory removed), also when the run raises. A daemon on the
default /tmp/nvidia-mps would capture the same user's other CUDA jobs, so the
pipe directory is private (mkdtemp under /tmp: the control socket path must
fit a Unix socket, 108 bytes) and the log directory lives in the run dir.
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

CONTROL = "nvidia-cuda-mps-control"


class MpsDaemon:
    def __init__(self, log_dir, control=CONTROL, settle_s=1.0):
        self.control, self.settle_s = control, settle_s
        self.log_dir = Path(log_dir)
        self.pipe_dir = None
        self.started = False
        self.events = []

    def env(self):
        """Environment a client needs to attach to this daemon."""
        return {"CUDA_MPS_PIPE_DIRECTORY": self.pipe_dir, "CUDA_MPS_LOG_DIRECTORY": str(self.log_dir)}

    def __enter__(self):
        self.pipe_dir = tempfile.mkdtemp(prefix="djmps-", dir="/tmp")
        assert len(os.path.join(self.pipe_dir, "control")) < 100, self.pipe_dir
        os.chmod(self.pipe_dir, 0o700)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, **self.env())
        try:
            subprocess.run([self.control, "-d"], env=env, check=True, timeout=60)
        except BaseException:
            self._cleanup_dir()
            raise
        self.started = True
        self.events.append(("start", time.monotonic()))
        time.sleep(self.settle_s)
        return self

    def query(self, command):
        r = subprocess.run([self.control], input=command + "\n", text=True, capture_output=True,
                           env=dict(os.environ, **self.env()), timeout=30)
        return r.stdout.strip()

    def __exit__(self, *exc):
        self.stop()
        return False

    def stop(self):
        if not self.started:
            return
        env = dict(os.environ, **self.env())
        try:
            subprocess.run([self.control], input="quit\n", text=True, env=env, timeout=60)
        finally:
            self.started = False
            self.events.append(("quit", time.monotonic()))
            time.sleep(self.settle_s)
            self._cleanup_dir()

    def _cleanup_dir(self):
        if self.pipe_dir and os.path.isdir(self.pipe_dir):
            shutil.rmtree(self.pipe_dir, ignore_errors=True)


def client_env(daemon_env, mem_limit_bytes=None, thread_pct=None, device_index=0):
    """Per-client MPS limits (Volta+): pinned device memory cap and active-thread percentage."""
    env = dict(daemon_env)
    if mem_limit_bytes:
        env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"{device_index}={int(mem_limit_bytes) >> 20}M"
    if thread_pct:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(thread_pct))
    return env
