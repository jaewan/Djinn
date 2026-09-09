"""Arm R shared infrastructure: a Ray actor plus a transactional metadata service.

This is the baseline named as Djinn's defeater in
`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` §2.4 and
specified by `experiments/djinn_g4_ray_substitution_accounting_v2.md` §2. It is
**not** a straw baseline: it implements every load-bearing row of the frozen
guarantee matrix out of ordinary components.

Components, all chosen before any performance number was seen:

* **Ray actors** for the process boundary and for execution. Real actors, real
  processes -- §9.6 invalidates the run if this file imports `djinn`.
* **SQLite in WAL mode** for the transactional metadata: versions, compare-and-swap,
  worker epochs, request receipts, and producer provenance, all committed in one
  transaction per boundary. WAL with `synchronous=NORMAL` is the ordinary
  production choice; it is durable across process loss for *metadata*, which is
  strictly more than Djinn's in-process store provides, and it costs a commit per
  boundary that Djinn does not pay. Both directions are reported, not corrected
  for.
* **`torch.save` / `torch.load(weights_only=True)`** for state. Measured before
  the baseline was designed (v2 §0.1): one call preserves the alias partition,
  strides and storage offsets exactly, and `weights_only=True` admits only a
  closed type set rather than executing pickle. §4.1 *requires* this mode --
  an Arm R on `weights_only=False` would be weaker than Djinn on row 3 and any
  Djinn win against it would be an artifact.

Two-phase publication is what lets a live actor hold state and still be
transactional: `prepare` advances the live objects and captures a candidate blob,
the driver commits the version in SQLite, and only then does `commit` make the
candidate authoritative. A failed CAS calls `abort`, which restores the live
objects from the last committed blob -- so a refused publication leaves observable
state exactly where it was.

Known and reported coverage limit (v2 §4.1): `torch.load` bounds nothing, so this
file can cap total bytes *before* decoding and check structure *after*. Djinn
enforces eleven limits inside its own decoder. That is a genuine coverage
difference on rows 5 and 6 and is recorded as one.
"""

from __future__ import annotations

import hashlib
import io
import json
import marshal
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

# --------------------------------------------------------------------------
# Refusals. Every guarantee this arm provides fails closed through one of these.
# --------------------------------------------------------------------------


class Refused(Exception):
    """The operation was refused. Nothing observable changed."""


class VersionConflict(Refused):
    pass


class EpochFenced(Refused):
    pass


class BoundExceeded(Refused):
    pass


class IdentityMismatch(Refused):
    pass


class UnsupportedState(Refused):
    pass


# --------------------------------------------------------------------------
# Bounds (guarantee-matrix rows 5, 6)
# --------------------------------------------------------------------------

MAX_BLOB_BYTES = 4 << 30
MAX_TENSORS = 8192
MAX_STORAGES = 4096
MAX_DEPTH = 32
MAX_NODES = 1_000_000


def _walk(value: Any, depth: int, counts: dict) -> None:
    counts["nodes"] += 1
    if counts["nodes"] > MAX_NODES:
        raise BoundExceeded(f"more than {MAX_NODES} nodes in state")
    if depth > MAX_DEPTH:
        raise BoundExceeded(f"state nests deeper than {MAX_DEPTH}")
    if isinstance(value, torch.Tensor):
        counts["tensors"] += 1
        counts["storages"].add(value.untyped_storage().data_ptr())
        if counts["tensors"] > MAX_TENSORS:
            raise BoundExceeded(f"more than {MAX_TENSORS} tensors in state")
        if len(counts["storages"]) > MAX_STORAGES:
            raise BoundExceeded(f"more than {MAX_STORAGES} storages in state")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _walk(item, depth + 1, counts)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnsupportedState(f"non-string state key {type(key)!r}")
            _walk(item, depth + 1, counts)
        return
    if isinstance(value, float) and value != value:
        raise UnsupportedState("non-finite metadata")
    if isinstance(value, float) and value in (float("inf"), float("-inf")):
        raise UnsupportedState("non-finite metadata")
    if value is not None and not isinstance(value, (bool, int, float, str, bytes)):
        raise UnsupportedState(f"state contains {type(value)!r}")


def check_structure(value: Any) -> dict:
    counts = {"nodes": 0, "tensors": 0, "storages": set()}
    _walk(value, 0, counts)
    return {"nodes": counts["nodes"], "tensors": counts["tensors"],
            "storages": len(counts["storages"])}


def encode_state(value: Any) -> bytes:
    """Serialise state, preserving the alias partition, after checking bounds."""
    check_structure(value)
    buffer = io.BytesIO()
    torch.save(value, buffer)
    blob = buffer.getvalue()
    if len(blob) > MAX_BLOB_BYTES:
        raise BoundExceeded(f"state blob {len(blob)} exceeds {MAX_BLOB_BYTES}")
    return blob


def decode_state(blob: bytes, device: torch.device) -> Any:
    """Decode with a closed type set. Bytes are bounded before the decoder runs.

    Structure is checked *after* decoding because `torch.load` exposes no hook to
    bound it earlier. That ordering is the coverage difference against Djinn's
    decoder, and it is reported rather than papered over.
    """
    if len(blob) > MAX_BLOB_BYTES:
        raise BoundExceeded(f"state blob {len(blob)} exceeds {MAX_BLOB_BYTES}")
    value = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    check_structure(value)
    return value


def blob_digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# Identity (rows 8, 9, 20)
# --------------------------------------------------------------------------


def step_identity(fn: Callable, *, dependencies: dict, binds: dict,
                  generators_consumed: tuple = ()) -> str:
    """Identity over the deployed step: its code, its module bytes, deps, binds.

    Fails closed on declared RNG consumption (row 20): this baseline does not
    carry generator state either, so a step that samples must be refused at
    registration rather than run and silently diverge.
    """
    if generators_consumed:
        raise UnsupportedState(
            f"step declares generators_consumed={generators_consumed!r}; RNG state "
            "is not carried by this baseline"
        )
    module_file = getattr(fn, "__module__", None)
    source = b""
    try:
        path = Path(__import__(module_file, fromlist=["_"]).__file__)
        source = path.read_bytes()
    except Exception:
        pass
    preimage = json.dumps(
        {
            "qualname": fn.__qualname__,
            "module": module_file,
            "code": marshal.dumps(fn.__code__).hex(),
            "module_sha256": hashlib.sha256(source).hexdigest(),
            "dependencies": dict(sorted(dependencies.items())),
            "binds": dict(sorted(binds.items())),
        },
        sort_keys=True,
    )
    return hashlib.sha256(preimage.encode()).hexdigest()


def request_key(*, session: str, continuation: str, op_id: str, step_digest: str,
                schema_version: int, state_keys: dict, expected_versions: dict,
                inputs: dict, generators_consumed: tuple = ()) -> str:
    """Content-derived identity covering the complete request (row 9).

    Same preimage fields as Djinn's `canonical_request_digest`, with tensors
    folded in by their exact bytes -- so the same `op_id` with a different input
    is a different request and cannot be answered from the receipt table.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(
        {
            "session": session, "continuation": continuation, "op_id": op_id,
            "step_digest": step_digest, "schema_version": schema_version,
            "state_keys": dict(sorted(state_keys.items())),
            "expected_versions": dict(sorted(expected_versions.items())),
            "generators_consumed": list(generators_consumed),
        }, sort_keys=True).encode())
    for name in sorted(inputs):
        value = inputs[name]
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            contiguous = value.detach().contiguous().cpu()
            digest.update(str(contiguous.dtype).encode())
            digest.update(str(tuple(contiguous.shape)).encode())
            digest.update(contiguous.numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------
# The transactional metadata service (rows 4, 7, 10, 11, 12, 13, 14, 15, 16, 17)
# --------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS states (
    state_key    TEXT PRIMARY KEY,
    session      TEXT NOT NULL,
    continuation TEXT NOT NULL,
    version      INTEGER NOT NULL,
    digest       TEXT NOT NULL,
    produced_by  TEXT
);
CREATE TABLE IF NOT EXISTS receipts (
    request_key TEXT PRIMARY KEY,
    reply       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS workers (
    worker TEXT PRIMARY KEY,
    epoch  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS op_index (
    op_key      TEXT PRIMARY KEY,
    request_key TEXT NOT NULL
);
"""


@dataclass
class StateRow:
    version: int
    digest: str
    produced_by: str | None
    session: str
    continuation: str


class MetadataService:
    """Versions, CAS, epochs, receipts and provenance in one SQLite transaction."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.connection = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.executescript(_SCHEMA)
        self.commit_ns: list[int] = []

    def close(self) -> None:
        self.connection.close()

    # -- worker epochs -----------------------------------------------------
    def new_epoch(self, worker: str) -> int:
        cursor = self.connection.execute(
            "SELECT epoch FROM workers WHERE worker=?", (worker,))
        row = cursor.fetchone()
        epoch = (row[0] + 1) if row else 1
        self.connection.execute(
            "INSERT INTO workers(worker,epoch) VALUES(?,?) "
            "ON CONFLICT(worker) DO UPDATE SET epoch=excluded.epoch",
            (worker, epoch))
        return epoch

    def current_epoch(self, worker: str) -> int | None:
        row = self.connection.execute(
            "SELECT epoch FROM workers WHERE worker=?", (worker,)).fetchone()
        return row[0] if row else None

    # -- state rows --------------------------------------------------------
    def seed(self, *, state_key: str, session: str, continuation: str,
             digest: str, produced_by: str | None = None) -> int:
        self.connection.execute(
            "INSERT INTO states(state_key,session,continuation,version,digest,"
            "produced_by) VALUES(?,?,?,1,?,?)",
            (state_key, session, continuation, digest, produced_by))
        return 1

    def read(self, state_key: str) -> StateRow:
        row = self.connection.execute(
            "SELECT version,digest,produced_by,session,continuation FROM states "
            "WHERE state_key=?", (state_key,)).fetchone()
        if row is None:
            raise Refused(f"no such state {state_key!r}")
        return StateRow(*row)

    def check_op_id(self, op_key: str, request_key: str) -> None:
        """Reusing an operation id with different content is a client bug.

        Djinn refuses it (`StateTransitionCollision`). A content-derived request
        key alone would merely re-execute correctly rather than answer with the
        wrong stored result -- which is already stronger than the composed
        baseline G3 measured -- but refusing is fail-closed and cheap, so the
        baseline does it too and row 9 reaches strict parity.
        """
        row = self.connection.execute(
            "SELECT request_key FROM op_index WHERE op_key=?", (op_key,)).fetchone()
        if row is not None and row[0] != request_key:
            raise IdentityMismatch(
                f"operation {op_key!r} was reused with different content: "
                f"{row[0][:12]} then {request_key[:12]}")

    def receipt(self, request_key: str) -> dict | None:
        row = self.connection.execute(
            "SELECT reply FROM receipts WHERE request_key=?", (request_key,)).fetchone()
        return json.loads(row[0]) if row else None

    # -- the one mutation point -------------------------------------------
    def publish(self, *, request_key: str, worker: str, epoch: int,
                session: str, continuation: str,
                expected_versions: dict[str, int],
                updates: dict[str, tuple[str, str | None]],
                expected_producer: str | None,
                reply: dict, op_key: str | None = None) -> dict[str, int]:
        """Fence the epoch, check every version, write all rows, store the receipt.

        All of it in one transaction: a refusal at any step leaves every row and
        the receipt table untouched (rows 11, 12, 17, 18).
        """
        t0 = time.perf_counter_ns()
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            live = self.current_epoch(worker)
            if live != epoch:
                raise EpochFenced(
                    f"worker {worker!r} epoch {epoch} is fenced by live epoch {live}")
            for state_key, expected in expected_versions.items():
                row = self.read(state_key)
                if row.session != session or row.continuation != continuation:
                    raise IdentityMismatch(
                        f"{state_key!r} belongs to {row.session}/{row.continuation}, "
                        f"request declared {session}/{continuation}")
                if row.version != expected:
                    raise VersionConflict(
                        f"{state_key!r} is at version {row.version}, request "
                        f"expected {expected}")
                if expected_producer is not None:
                    if row.produced_by is None:
                        raise IdentityMismatch(
                            f"{state_key!r} has no recorded producer, so "
                            f"expected_producer={expected_producer!r} cannot be checked")
                    if row.produced_by != expected_producer:
                        raise IdentityMismatch(
                            f"{state_key!r} was produced by {row.produced_by}, "
                            f"request expected {expected_producer}")
            versions = {}
            for state_key, (digest, produced_by) in updates.items():
                new_version = expected_versions[state_key] + 1
                self.connection.execute(
                    "UPDATE states SET version=?,digest=?,produced_by=? WHERE state_key=?",
                    (new_version, digest, produced_by, state_key))
                versions[state_key] = new_version
            self.connection.execute(
                "INSERT INTO receipts(request_key,reply) VALUES(?,?)",
                (request_key, json.dumps({**reply, "versions": versions},
                                         sort_keys=True)))
            if op_key is not None:
                self.connection.execute(
                    "INSERT OR REPLACE INTO op_index(op_key,request_key) VALUES(?,?)",
                    (op_key, request_key))
            self.connection.execute("COMMIT")
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        finally:
            self.commit_ns.append(time.perf_counter_ns() - t0)
        return versions

    def verify(self, state_key: str, blob: bytes) -> None:
        """Row 4: the stored digest must match the bytes presented as that state."""
        row = self.read(state_key)
        if blob_digest(blob) != row.digest:
            raise IdentityMismatch(
                f"{state_key!r} digest {row.digest[:12]} does not match the "
                f"presented bytes {blob_digest(blob)[:12]}")


# --------------------------------------------------------------------------
# The actor
# --------------------------------------------------------------------------


def published_state(actor) -> Any:
    """Decode the committed blob. A module function, not a method, so a planted
    defect can replace it inside a Ray actor -- Ray's generated actor class does
    not resolve patched class attributes, but module lookups still work."""
    assert actor.committed is not None
    return decode_state(actor.committed, actor.device)


class StateActorBody:
    """The actor's logic, as a plain class so it can be unit-tested locally.

    `ray.remote` wraps it below. It holds the live workload and the last
    *committed* blob, which is what makes `abort` able to undo a prepared step.
    """

    def __init__(self, module_path: str, workload: str, device: str = "cuda:0",
                 plant: str | None = None):
        import importlib.util
        import sys as _sys
        directory = str(Path(module_path).parent)
        if directory not in _sys.path:
            _sys.path.insert(0, directory)
        if plant:
            import plants
            plants.apply(plant, "actor")
        self.plant = plant
        spec = importlib.util.spec_from_file_location(
            f"g4_arm_r_{workload}", module_path)
        self.adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.adapter)
        self.device = torch.device(device)
        self.live = self.adapter.build(self.device)
        self.committed: bytes | None = None
        self.pending: tuple[str, bytes] | None = None

    # -- lifecycle ---------------------------------------------------------
    def seed(self, blob: bytes | None) -> dict:
        if blob is None:
            blob = encode_state(self.adapter.capture(self.live))
        else:
            self.adapter.restore(self.live, decode_state(blob, self.device))
        self.committed = blob
        return {"digest": blob_digest(blob), "nbytes": len(blob)}

    def read_blob(self) -> bytes:
        assert self.committed is not None
        return self.committed

    def poison(self) -> None:
        """Harness hook (row 2): overwrite the LIVE objects after publication.

        Published state must be unaffected, because capture copied the bytes out.
        """
        import oracle

        with torch.no_grad():
            for tensor in oracle.flatten(self.adapter.capture(self.live)).values():
                if tensor.dtype.is_floating_point:
                    tensor.fill_(-7.0)

    def observe(self, workload: str) -> dict:
        """The oracle observation, computed where the live storages are.

        Both arms compute the alias partition in their own worker process; doing
        it in the driver for one arm and the worker for the other would compare
        copies against originals.
        """
        import oracle

        value = published_state(self)
        observation = oracle.observe(workload, value)
        flat = oracle.normalise(workload, oracle.flatten(value))
        observation["tensors_cpu"] = {k: v.detach().cpu() for k, v in flat.items()}
        return observation

    def step_digest(self) -> str:
        return self.adapter.step_digest(self.live)

    def djinn_modules(self) -> list:
        """Dynamic half of protocol section 9.6, asked of the actor itself.

        The static source check in tests/test_g4_arm_symmetry.py cannot see a
        transitive import; this can.
        """
        import sys as _sys
        return sorted(m for m in _sys.modules if m.split(".")[0] == "djinn")

    # -- two-phase execution ----------------------------------------------
    def prepare(self, request_key: str, inputs: dict) -> dict:
        """Run the step on live state and capture a candidate blob."""
        outputs = self.adapter.step(self.live, inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()          # row 19
        blob = encode_state(self.adapter.capture(self.live))
        self.pending = (request_key, blob)
        return {"outputs": outputs, "digest": blob_digest(blob), "nbytes": len(blob)}

    def commit(self, request_key: str) -> None:
        if self.pending is None or self.pending[0] != request_key:
            raise Refused(f"no prepared work for {request_key!r}")
        self.committed = self.pending[1]
        self.pending = None

    def abort(self, request_key: str) -> None:
        """Undo a prepared step: live objects go back to the committed blob."""
        self.pending = None
        assert self.committed is not None
        self.adapter.restore(self.live, decode_state(self.committed, self.device))


def make_actor_class(num_gpus: float = 0.25):
    import ray
    return ray.remote(num_gpus=num_gpus, num_cpus=1)(StateActorBody)


def init_ray(*, num_cpus: int = 8, num_gpus: int = 1):
    """Start Ray with this directory importable in the actor processes."""
    import os

    import ray
    here = str(Path(__file__).resolve().parent)
    existing = os.environ.get("PYTHONPATH", "")
    if here not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [here, existing]))
    return ray.init(num_cpus=num_cpus, num_gpus=num_gpus, include_dashboard=False,
                    log_to_driver=False, ignore_reinit_error=True)


# --------------------------------------------------------------------------
# The client-side driver
# --------------------------------------------------------------------------


class RayArm:
    """Arm R, as the common harness sees it.

    One boundary is: look for a receipt; if absent, prepare on the actor, publish
    the version transactionally, then commit on the actor. A refused publication
    aborts the actor, so nothing observable moved.
    """

    name = "ray"

    def __init__(self, *, module_path: str, workload: str, db_path: Path,
                 session: str, continuation: str, num_gpus: float = 0.25,
                 plant: str | None = None):
        import ray
        self.ray = ray
        self.plant = plant
        if plant:
            import plants
            plants.apply(plant, "driver")
        self.module_path = module_path
        self.workload = workload
        self.session = session
        self.continuation = continuation
        self.state_key = f"{session}/{continuation}"
        self.metadata = MetadataService(db_path)
        self.actor_class = make_actor_class(num_gpus)
        self.actor = self.actor_class.remote(module_path, workload, "cuda:0", plant)
        self.epoch = self.metadata.new_epoch("actor")
        self.bytes_moved: list[int] = []
        self.capture_bytes: list[int] = []
        self.versions: dict[str, int] = {}
        self._step_digest: str | None = None

    # -- setup -------------------------------------------------------------
    def seed(self, blob: bytes | None = None) -> None:
        info = self.ray.get(self.actor.seed.remote(blob))
        self.metadata.seed(state_key=self.state_key, session=self.session,
                           continuation=self.continuation, digest=info["digest"])
        self.versions = {self.state_key: 1}
        self._step_digest = self.ray.get(self.actor.step_digest.remote())

    @property
    def step_digest(self) -> str:
        assert self._step_digest is not None
        return self._step_digest

    def key_for(self, *, op_id: str, inputs: dict, expected_versions=None,
                session=None, continuation=None, step_digest=None) -> str:
        return request_key(
            session=session or self.session,
            continuation=continuation or self.continuation,
            op_id=op_id, step_digest=step_digest or self.step_digest,
            schema_version=1, state_keys={"state": self.state_key},
            expected_versions=expected_versions or self.versions, inputs=inputs)

    # -- one boundary ------------------------------------------------------
    def execute(self, *, op_id: str, inputs: dict, expected_versions=None,
                session=None, continuation=None, step_digest=None,
                expected_producer: str | None = None,
                fail_before_publish: bool = False,
                drop_reply: bool = False) -> dict:
        session = session or self.session
        continuation = continuation or self.continuation
        step_digest = step_digest or self.step_digest
        expected_versions = dict(expected_versions or self.versions)
        key = self.key_for(op_id=op_id, inputs=inputs,
                           expected_versions=expected_versions, session=session,
                           continuation=continuation, step_digest=step_digest)

        replayed = self.metadata.receipt(key)
        if replayed is not None:
            return {**replayed, "replayed": True}

        op_key = f"{session}/{continuation}/{op_id}"
        self.metadata.check_op_id(op_key, key)
        if step_digest != self.step_digest:
            raise IdentityMismatch(
                f"request declares step {step_digest[:12]}, actor is running "
                f"{self.step_digest[:12]}")

        prepared = self.ray.get(self.actor.prepare.remote(key, inputs))
        # Transport bytes are what crosses the boundary. The captured blob does
        # NOT: it stays in the actor, exactly as Djinn's continuation stays in its
        # worker's store. Capture size is a separate quantity and is reported as
        # `capture_bytes`, so neither arm is charged for bytes it never moved.
        self.bytes_moved.append(
            sum(v.numel() * v.element_size() for v in inputs.values()
                if isinstance(v, torch.Tensor)) + 256)
        self.capture_bytes.append(prepared["nbytes"])
        if fail_before_publish:
            self.ray.get(self.actor.abort.remote(key))
            raise Refused("injected failure before publication")
        try:
            versions = self.metadata.publish(
                request_key=key, worker="actor", epoch=self.epoch,
                session=session, continuation=continuation,
                expected_versions=expected_versions,
                updates={self.state_key: (prepared["digest"], step_digest)},
                expected_producer=expected_producer,
                reply={"outputs": prepared["outputs"],
                       "state_digest": prepared["digest"]},
                op_key=op_key)
        except Refused:
            self.ray.get(self.actor.abort.remote(key))
            raise
        self.ray.get(self.actor.commit.remote(key))
        self.versions = versions
        if drop_reply:
            raise ConnectionError("reply dropped after publication")
        return {"outputs": prepared["outputs"], "versions": versions,
                "state_digest": prepared["digest"], "replayed": False}

    # -- observation -------------------------------------------------------
    def read_state(self) -> dict:
        """Row 4: the presented bytes must match the digest the store recorded."""
        blob = self.ray.get(self.actor.read_blob.remote())
        self.metadata.verify(self.state_key, blob)
        return self.ray.get(self.actor.observe.remote(self.workload))

    def poison(self) -> None:
        self.ray.get(self.actor.poison.remote())

    def corrupt(self) -> None:
        """Harness hook (row 4): rewrite the recorded digest so it no longer binds."""
        self.metadata.connection.execute(
            "UPDATE states SET digest=? WHERE state_key=?", ("0" * 64, self.state_key))

    def restart_worker(self) -> "RayArm":
        """A fresh incarnation with a new epoch; the old handle is now fenced."""
        blob = self.ray.get(self.actor.read_blob.remote())
        successor = RayArm.__new__(RayArm)
        successor.__dict__.update(self.__dict__)
        successor.actor = self.actor_class.remote(
            self.module_path, self.workload, "cuda:0", self.plant)
        self.ray.get(successor.actor.seed.remote(blob))
        successor.epoch = self.metadata.new_epoch("actor")
        successor.bytes_moved = []
        successor.capture_bytes = []
        return successor

    def stop(self) -> None:
        try:
            self.ray.kill(self.actor)
        except Exception:
            pass
        self.metadata.close()
