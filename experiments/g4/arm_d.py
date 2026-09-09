"""Arm D driver: the client side of Djinn's registered-transition path.

**Arm D shared infrastructure** (G4 v2 §5), reported separately and never folded
into a per-workload figure. It is the counterpart of Arm R's
`ray_transactional.py`: the process boundary, the transport framing, and the
client-side request/receipt loop. Arm D's *workload-specific* code is imported
verbatim into the worker from the F10/F11 gate scripts and is not touched here.

Interface parity with `RayArm` is what lets one harness drive both arms. Where a
semantic property has no mechanism in Arm D, that is reported as a coverage
difference rather than emulated here -- emulating it would be measuring code this
protocol wrote, not code Djinn provides.

One such difference is already visible in the shape of this file. Djinn's version
authority is the in-process `PersistentStateStore`, so it is co-located with the
state it guards. Two worker incarnations therefore hold two independent stores and
**no cross-incarnation fencing is defined at all** -- there is no shared authority
for a stale worker to be fenced by. Arm R's SQLite is external and shared, so it
fences. Row 17 of the guarantee matrix is coverage the baseline has and Djinn does
not, and it is recorded that way.
"""

from __future__ import annotations

import io
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

import refusals

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


class ArmDRefused(Exception):
    def __init__(self, error_name: str, message: str):
        super().__init__(f"{error_name}: {message}")
        self.error_name = error_name
        self.message = message
        self.semantic = refusals.classify(error_name, message)


class DjinnArm:
    """Arm D, as the common harness sees it."""

    name = "djinn"

    def __init__(self, *, workload: str, session: str, continuation: str,
                 interpreter: str | None = None, plant: str | None = None):
        self.plant = plant
        self.workload = workload
        self.session = session
        self.continuation = continuation
        self.interpreter = interpreter or sys.executable
        self.bytes_moved: list[int] = []
        self.capture_bytes: list[int] = []
        self.versions: dict[str, int] = {}
        self.state_ids: dict[str, str] = {}
        self._step_digest: str | None = None
        self.process: subprocess.Popen | None = None
        self._boot()

    # -- transport ---------------------------------------------------------
    def _boot(self) -> None:
        self.process = subprocess.Popen(
            [self.interpreter, str(HERE / "arm_d_worker.py"), self.workload,
             self.plant or "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            cwd=str(REPO), env=None)
        reply = self._call({"op": "boot"})
        self._step_digest = reply["step_digest"]
        self.schema_version = reply["schema_version"]

    def _send(self, message: dict) -> int:
        buffer = io.BytesIO()
        torch.save(message, buffer)
        blob = buffer.getvalue()
        self.process.stdin.write(struct.pack(">I", len(blob)))
        self.process.stdin.write(blob)
        self.process.stdin.flush()
        return len(blob)

    def _receive(self) -> tuple[dict, int]:
        header = self.process.stdout.read(4)
        if not header or len(header) < 4:
            raise ArmDRefused("WorkerLost", "the Arm D worker closed its stream")
        (length,) = struct.unpack(">I", header)
        body = self.process.stdout.read(length)
        return torch.load(io.BytesIO(body), map_location="cpu",
                          weights_only=True), len(body)

    def _call(self, message: dict) -> dict:
        sent = self._send(message)
        reply, received = self._receive()
        self._last_bytes = sent + received
        if not reply.get("ok", False):
            raise ArmDRefused(reply.get("error", "Unknown"), reply.get("message", ""))
        return reply

    # -- setup -------------------------------------------------------------
    def seed(self, blob=None) -> None:
        reply = self._call({"op": "seed", "session": self.session,
                            "continuation": self.continuation, "blob": blob})
        self.state_ids = reply["state_ids"]
        self.versions = {k: int(v) for k, v in reply["versions"].items()}
        self.seed_receipt = {k: reply[k] for k in
                            ("charged_bytes", "storages", "tensors")}

    @property
    def step_digest(self) -> str:
        assert self._step_digest is not None
        return self._step_digest

    # -- one boundary ------------------------------------------------------
    def execute(self, *, op_id: str, inputs: dict, expected_versions=None,
                session=None, continuation=None, step_digest=None,
                expected_producer: str | None = None,
                fail_before_publish: bool = False,
                drop_reply: bool = False) -> dict:
        message = {
            "op": "execute", "op_id": op_id, "inputs": inputs,
            "expected_versions": dict(expected_versions or self.versions),
            "session": session, "continuation": continuation,
            "step_digest": step_digest, "expected_producer": expected_producer,
            "fail_before_publish": fail_before_publish,
        }
        before = dict(self.versions)
        reply = self._call(message)
        self.bytes_moved.append(self._last_bytes)
        self.capture_bytes.append(int(reply["charged_bytes"]))
        self.versions = {k: int(v) for k, v in reply["versions"].items()}
        replayed = self.versions == before
        if drop_reply:
            raise ConnectionError("reply dropped after publication")
        return {"outputs": reply["outputs"], "versions": self.versions,
                "state_digest": reply["state_digest"], "replayed": replayed}

    # -- observation -------------------------------------------------------
    def read_state(self) -> dict:
        return self._call({"op": "read_state"})

    def poison(self) -> None:
        self._call({"op": "poison"})

    def corrupt(self) -> None:
        self._call({"op": "corrupt"})

    def restart_worker(self) -> "DjinnArm":
        """A second incarnation, seeded from the first's published state.

        The two incarnations hold two independent stores. Nothing here can fence
        the first, because Djinn's version authority lives inside each worker.
        See the module docstring; the harness records this as a row-17 coverage
        difference rather than pretending otherwise.
        """
        observation = self.read_state()
        successor = DjinnArm(workload=self.workload, session=self.session,
                             continuation=self.continuation,
                             interpreter=self.interpreter, plant=self.plant)
        successor.seed(blob=observation["wire"])
        return successor

    def stop(self) -> None:
        try:
            self._send({"op": "shutdown"})
            self.process.wait(timeout=30)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass
