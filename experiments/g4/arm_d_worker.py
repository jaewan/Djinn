"""Arm D worker: a subprocess holding Djinn's store, registry and live state.

**Arm D shared infrastructure** (G4 v2 §5): reported separately, never folded into
a per-workload figure. It exists because the crash and epoch rows of the guarantee
matrix are only meaningful across a real process boundary, so §2.1 puts both arms
across one.

The workload-specific transitions are **imported verbatim** from the F10/F11 gate
scripts. Nothing about Arm D's counted code is rewritten here -- G4 v2 §9.2
invalidates the run if Arm D changes in response to Arm R's difficulty.

Frames on stdin/stdout are a 4-byte big-endian length followed by a `torch.save`
blob, decoded with `weights_only=True`. That framing is harness transport, is
identical in both arms, and is counted in neither.
"""

from __future__ import annotations

import io
import struct
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for path in (str(REPO), str(REPO / "scripts"), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)


def _read_frame(stream) -> dict | None:
    header = stream.read(4)
    if not header or len(header) < 4:
        return None
    (length,) = struct.unpack(">I", header)
    body = stream.read(length)
    return torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)


def _write_frame(stream, message: dict) -> None:
    buffer = io.BytesIO()
    torch.save(message, buffer)
    blob = buffer.getvalue()
    stream.write(struct.pack(">I", len(blob)))
    stream.write(blob)
    stream.flush()


@contextmanager
def _raise_before_publish():
    raise RuntimeError("injected failure before publication")
    yield  # pragma: no cover


class Worker:
    def __init__(self, workload: str, device: str = "cuda:0"):
        from djinn.core.transition_registry import TransitionRegistry
        from djinn.server.persistent_state_store import PersistentStateStore

        self.device = torch.device(device)
        self.workload = workload
        self.store = PersistentStateStore(device=self.device)
        self.registry = TransitionRegistry()
        self.state_ids: dict[str, str] = {}
        self.session = ""
        self.continuation = ""
        if workload == "rnn_word_lm":
            self._setup_word_lm()
        elif workload == "emformer_online_asr":
            self._setup_emformer()
        else:
            raise SystemExit(f"unknown workload {workload!r}")

    # -- per-workload setup: bound content plus the registration declaration --
    def _setup_word_lm(self):
        import djinn_word_lm_rtt_gate as gate

        from workloads import build_word_lm

        self.live = build_word_lm(self.device, warm_up=True)
        gate._MODEL = self.live.build_model()
        gate._TRAIN_DATA = self.live.train_data
        gate._CRITERION = self.live.criterion
        self.gate = gate
        self.spec = self.registry.register(
            name="word_lm_train_step",
            implementation=gate.word_lm_train_step,
            input_schema=gate.IN_SCHEMA,
            output_schema=gate.OUT_SCHEMA,
            dependencies=["torch"],
            binds=self.live.binds,
        )

    def _setup_emformer(self):
        import djinn_emformer_rtt_gate as gate

        from workloads import build_emformer

        self.live = build_emformer(self.device)
        gate._DECODER = self.live.decoder
        self.gate = gate
        self.spec = self.registry.register(
            name="emformer_stream_step",
            implementation=gate.emformer_stream_step,
            input_schema=gate.IN_SCHEMA,
            output_schema=gate.OUT_SCHEMA,
            dependencies=["torch", "torchaudio"],
            binds=self.live.binds,
        )

    # -- ops ---------------------------------------------------------------
    def seed(self, *, session: str, continuation: str, blob=None):
        from djinn.core.continuation_bundle import (
            build_continuation, decode_continuation)
        from djinn.server.registered_transition import seed_continuation

        self.session, self.continuation = session, continuation
        if blob is not None:
            # A restored incarnation is seeded from the frozen WIRE FORM, per
            # protocol section 2.1 -- not from a reconstructed metadata graph.
            # `restore_continuation` resolves TensorRefs into live tensors, so
            # round-tripping its output would have to guess the names back, and a
            # wrong guess would silently change the storage graph the manifest is
            # supposed to be authoritative about.
            bundle = decode_continuation(blob)
            state_ids, versions = seed_continuation(
                self.store, session_id=session, bundle=bundle)
            self.state_ids = state_ids
            return {"versions": versions, "state_ids": state_ids,
                    "charged_bytes": bundle.charged_bytes,
                    "storages": len(bundle.storages),
                    "tensors": len(bundle.tensors)}
        if self.workload == "rnn_word_lm":
            tensors = self.gate._state_tensors(self.live.model, self.live.hidden)
            from djinn.core.continuation_bundle import TensorRef

            metadata = {
                "step": 1,
                "params": sorted(n for n, _ in self.live.model.named_parameters()),
                "hidden": [TensorRef("hidden.h"), TensorRef("hidden.c")],
            }
        else:
            tensors, metadata = self.gate.encode_continuation_state(
                self.live.state, self.live.hypos)
        bundle = build_continuation(
            session_id=session, continuation_id=continuation,
            tensors=tensors, metadata=metadata)
        state_ids, versions = seed_continuation(
            self.store, session_id=session, bundle=bundle)
        self.state_ids = state_ids
        return {"versions": versions, "state_ids": state_ids,
                "charged_bytes": bundle.charged_bytes,
                "storages": len(bundle.storages), "tensors": len(bundle.tensors)}

    def execute(self, message: dict):
        from djinn.server.registered_transition import execute_registered_transition

        request = {
            "session_id": message.get("session") or self.session,
            "continuation_id": message.get("continuation") or self.continuation,
            "transition_id": message["op_id"],
            "transition_digest": message.get("step_digest") or self.spec.digest,
            "schema_version": self.spec.schema_version,
            "continuation_states": message.get("state_ids") or self.state_ids,
            "expected_versions": message["expected_versions"],
            "inputs": {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                       for k, v in message.get("inputs", {}).items()},
        }
        if message.get("expected_producer") is not None:
            request["expected_producer"] = message["expected_producer"]
        guard = _raise_before_publish if message.get("fail_before_publish") else None
        receipt = execute_registered_transition(
            store=self.store, registry=self.registry, request=request,
            publication_guard=guard)
        return {
            "outputs": dict(receipt.get("outputs", {})),
            "versions": {k: int(v) for k, v in receipt["versions"].items()},
            "state_digest": receipt.get("continuation_digest"),
            "continuation_version": receipt.get("continuation_version"),
            "charged_bytes": receipt["server_resource_receipt"][
                "charged_continuation_bytes"],
            "borrowed_bytes": receipt["server_resource_receipt"][
                "borrowed_state_bytes"],
            "replayed": bool(message.get("_replay_probe", False)),
        }

    def poison(self):
        """Harness hook (row 2): overwrite the LIVE model after publication.

        The store holds bytes copied out at build, so published state must be
        unaffected. Arm R's hook does the same thing to its live objects.
        """
        import oracle

        live = (self.gate._MODEL if self.workload == "rnn_word_lm"
                else self.live.decoder)
        with torch.no_grad():
            for parameter in live.parameters():
                parameter.fill_(-7.0)
        if self.workload == "emformer_online_asr":
            for tensor in oracle.flatten(self.live.state).values():
                if tensor.dtype.is_floating_point:
                    with torch.no_grad():
                        tensor.fill_(-7.0)
        return {}

    def corrupt(self):
        """Harness hook (row 4): flip a byte of the stored payload."""
        state_id = self.state_ids["__payload__"]
        value = self.store.read(state_id=state_id, session_id=self.session).clone()
        value[0] = (int(value[0]) + 1) % 256
        self.store.write(state_id=state_id, session_id=self.session, tensor=value)
        return {}

    def read_state(self):
        from djinn.core.continuation_bundle import (
            encode_continuation, restore_continuation)
        from djinn.server.registered_transition import read_continuation

        import oracle

        bundle = read_continuation(
            self.store, session_id=self.session, state_ids=self.state_ids)
        tensors, metadata = restore_continuation(bundle, device=self.device)
        observation = oracle.observe(self.workload, tensors)
        flat = oracle.normalise(self.workload, oracle.flatten(tensors))
        observation["tensors_cpu"] = {k: v.detach().cpu() for k, v in flat.items()}
        observation["metadata"] = _plain(metadata)
        observation["produced_by"] = bundle.produced_by
        observation["wire"] = encode_continuation(bundle)
        return observation


def _unplain(value):
    """Inverse of `_plain`: rebuild `TensorRef` from its transport marker."""
    from djinn.core.continuation_bundle import TensorRef

    if isinstance(value, dict) and set(value) == {"__tensor_ref__"}:
        return TensorRef(value["__tensor_ref__"])
    if isinstance(value, dict):
        return {k: _unplain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unplain(v) for v in value]
    return value


def _plain(value):
    """Metadata to a torch.save-safe plain structure (TensorRef -> its name)."""
    from djinn.core.continuation_bundle import TensorRef

    if isinstance(value, TensorRef):
        return {"__tensor_ref__": value.name}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def main() -> int:
    workload = sys.argv[1]
    plant = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    if plant:
        import plants

        plants.apply(plant, "worker", sys.modules[__name__])
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    worker = None
    while True:
        message = _read_frame(stdin)
        if message is None or message.get("op") == "shutdown":
            return 0
        try:
            if message["op"] == "boot":
                worker = Worker(workload)
                _write_frame(stdout, {"ok": True,
                                      "step_digest": worker.spec.digest,
                                      "schema_version": worker.spec.schema_version})
            elif message["op"] == "seed":
                _write_frame(stdout, {"ok": True, **worker.seed(
                    session=message["session"], continuation=message["continuation"],
                    blob=message.get("blob"))})
            elif message["op"] == "execute":
                _write_frame(stdout, {"ok": True, **worker.execute(message)})
            elif message["op"] == "read_state":
                _write_frame(stdout, {"ok": True, **worker.read_state()})
            elif message["op"] == "poison":
                _write_frame(stdout, {"ok": True, **worker.poison()})
            elif message["op"] == "corrupt":
                _write_frame(stdout, {"ok": True, **worker.corrupt()})
            else:
                _write_frame(stdout, {"ok": False, "error": "UnknownOp",
                                      "message": message["op"]})
        except BaseException as exc:                     # noqa: BLE001
            _write_frame(stdout, {"ok": False, "error": type(exc).__name__,
                                  "message": str(exc),
                                  "traceback": traceback.format_exc()[-2000:]})


if __name__ == "__main__":
    raise SystemExit(main())
