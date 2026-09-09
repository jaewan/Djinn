"""End-to-end integration test for the REAL Djinn serialization + execution round-trip.

Coverage gap this closes
------------------------
The existing bf16 tests (``test_bf16_roundtrip_real.py``) exercise the serializer's
*private* tensor helpers (``_serialize_tensor`` / ``_deserialize_tensor``) in
isolation. What was NOT covered is the full **public RPC round-trip** that the
server and coordinator actually use on the wire:

    serialize_execute_request  -> bytes -> deserialize_execute_request
    run the model on the *deserialized* inputs
    serialize_execute_response -> bytes -> deserialize_execute_response

This test drives that whole path with a real ``nn.Module`` whose parameters are
bf16, and asserts that every input tensor (including a bf16 tensor and an int64
index tensor) survives the wire format **bit-exact**, that request metadata
(fingerprint / profile / QoS / deadline / extra hints) round-trips, and that the
model output survives the response round-trip bit-exact for tensor, dict, and
tuple result shapes.

Why component-level, not a live DjinnServer
-------------------------------------------
``djinn.server.server.DjinnServer`` pulls in the coordinator, the unified VMU,
the CUDA-oriented backend runtime, and a real TCP control/data transport. That
is neither fast nor CPU-runnable in a unit-test harness, so booting it over
loopback would make this test slow and GPU-bound. The serialization protocol
(``ModelExecutionSerializer``) IS the exact byte format that server <-> client
exchange, so exercising it against a real model gives the round-trip coverage the
review asked for while staying CPU-only and completing in milliseconds.

CPU-only: no ``@pytest.mark.gpu``. Runs anywhere torch is installed.

Note on model construction: importing the serializer transitively installs
Djinn's ``remote_accelerator`` device shim, which monkeypatches
``torch.nn.Module.to``. That patched method mishandles a *dtype-only*
``module.to(torch.bfloat16)`` call, so this test casts parameters to bf16 via the
(unpatched) ``Tensor.to`` on each parameter's ``.data`` instead of ``Module.to``.
"""
import pytest
import torch
import torch.nn as nn

# Importing the serializer also installs the device-compatibility shim that
# patches nn.Module.to -- do it once at module import so the patch state matches
# what the server sees in production.
from djinn.core.model_execution_serializer import ModelExecutionSerializer as MES


FINGERPRINT = "test-model-fingerprint-0001"


class TinyBF16Net(nn.Module):
    """A small but real model: a Linear -> ReLU -> Linear stack.

    Stands in for a 1-2 layer transformer without dragging in the transformers
    optional dependency (which would also trip the patched Module.to).
    """

    def __init__(self, in_dim: int = 8, hidden: int = 16, out_dim: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _make_bf16_model(seed: int = 1234) -> TinyBF16Net:
    torch.manual_seed(seed)
    model = TinyBF16Net().eval()
    # Cast parameters to bf16 WITHOUT nn.Module.to (see module docstring): the
    # device shim's patched Module.to raises on dtype-only conversions. Tensor.to
    # is not patched, so per-parameter .data.to(...) is safe and equivalent here.
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    return model


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-exact tensor comparison that is correct even for bf16 NaN/inf/-0.0.

    torch.equal treats NaN != NaN, so for a true bit-preservation assertion we
    compare the raw bit patterns via a uint16/uint-view of identical dtype.
    """
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.uint16), b.view(torch.uint16))
    # Integer/other exact dtypes: torch.equal is already bit-exact.
    return torch.equal(a, b)


@pytest.fixture(scope="module")
def model() -> TinyBF16Net:
    return _make_bf16_model()


@pytest.fixture
def inputs() -> dict:
    """A realistic input bundle: a bf16 activation tensor + an int64 index tensor.

    The int64 tensor guards against dtype coercion; the bf16 tensor is the one
    the review specifically flagged (no native numpy dtype -> must be bit-preserved).
    """
    torch.manual_seed(7)
    return {
        "x": torch.randn(2, 8, dtype=torch.bfloat16),
        "input_ids": torch.randint(0, 1000, (2, 8), dtype=torch.int64),
    }


def test_execute_request_roundtrip_bit_exact(inputs):
    """serialize_execute_request -> deserialize_execute_request preserves inputs+metadata."""
    blob = MES.serialize_execute_request(
        FINGERPRINT,
        inputs,
        profile_id="profile-A",
        qos_class="premium",
        deadline_ms=500,
        extra_metadata={"execution_phase": "prefill", "priority": 3},
    )
    assert isinstance(blob, (bytes, bytearray)) and len(blob) > 0

    fingerprint, restored, profile_id, extras = MES.deserialize_execute_request(bytes(blob))

    # Metadata round-trips.
    assert fingerprint == FINGERPRINT
    assert profile_id == "profile-A"
    assert extras["qos_class"] == "premium"
    assert extras["deadline_ms"] == 500
    assert extras["execution_phase"] == "prefill"
    assert extras["priority"] == 3

    # Same keys, no extras, no drops.
    assert set(restored.keys()) == set(inputs.keys())

    # bf16 input survives bit-exact (the flagged case) ...
    assert restored["x"].dtype == torch.bfloat16
    assert _bitwise_equal(restored["x"], inputs["x"]), "bf16 input was not bit-exact"

    # ... and the int64 index tensor is not coerced.
    assert restored["input_ids"].dtype == torch.int64
    assert _bitwise_equal(restored["input_ids"], inputs["input_ids"])


def test_bf16_special_values_bit_exact():
    """bf16 NaN / +-inf / -0.0 / denormals must survive the request round-trip bit-exact."""
    special = torch.tensor(
        [[float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.5e-40, 3.389e38, -2.0]],
        dtype=torch.bfloat16,
    )
    blob = MES.serialize_execute_request(FINGERPRINT, {"v": special})
    _, restored, _, _ = MES.deserialize_execute_request(blob)
    assert restored["v"].dtype == torch.bfloat16
    assert _bitwise_equal(restored["v"], special), "special bf16 bit patterns were not preserved"


def test_full_execute_and_result_roundtrip(model, inputs):
    """The real end-to-end path: request -> deserialize -> run model -> response -> deserialize.

    Asserts the model runs on the *deserialized* inputs and that the output matches
    a locally-computed reference bit-exact after the response round-trip.
    """
    # Reference output computed directly from the original inputs.
    with torch.no_grad():
        reference = model(inputs["x"])
    assert reference.dtype == torch.bfloat16

    # --- request leg ---
    req_blob = MES.serialize_execute_request(FINGERPRINT, inputs, profile_id="p")
    fingerprint, restored_inputs, _, _ = MES.deserialize_execute_request(req_blob)
    assert fingerprint == FINGERPRINT

    # Run the real model on the tensors that came off the wire.
    with torch.no_grad():
        server_out = model(restored_inputs["x"])

    # Deserialized inputs are bit-identical, so the server-side output must match
    # the reference bit-for-bit (no numerical drift introduced by serialization).
    assert _bitwise_equal(server_out, reference)

    # --- response leg ---
    resp_blob = MES.serialize_execute_response(
        server_out, metrics={"latency_ms": 1.23}, status="success"
    )
    result, metrics, status, message = MES.deserialize_execute_response(bytes(resp_blob))

    assert status == "success"
    assert message is None
    assert metrics == {"latency_ms": 1.23}
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.bfloat16
    assert _bitwise_equal(result, reference), "result tensor was not bit-exact after response round-trip"


def test_dict_result_roundtrip(model, inputs):
    """Dict-shaped results (e.g. HF-style {'logits': ...}) round-trip bit-exact."""
    with torch.no_grad():
        out = model(inputs["x"])
    payload = {"logits": out, "hidden": out + 1}

    resp_blob = MES.serialize_execute_response(payload, status="success")
    result, _metrics, status, _msg = MES.deserialize_execute_response(bytes(resp_blob))

    assert status == "success"
    assert isinstance(result, dict)
    assert set(result.keys()) == {"logits", "hidden"}
    assert _bitwise_equal(result["logits"], payload["logits"])
    assert _bitwise_equal(result["hidden"], payload["hidden"])


def test_tuple_result_roundtrip(model, inputs):
    """Tuple-shaped results round-trip bit-exact and come back as a tuple."""
    with torch.no_grad():
        out = model(inputs["x"])
    payload = (out, out * 2)

    resp_blob = MES.serialize_execute_response(list(payload), status="success")
    result, _metrics, status, _msg = MES.deserialize_execute_response(bytes(resp_blob))

    assert status == "success"
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert _bitwise_equal(result[0], payload[0])
    assert _bitwise_equal(result[1], payload[1])


def test_unknown_input_dtype_fails_closed():
    """A dtype the registry can't represent must fail closed on deserialize, not misread bytes."""
    import struct
    import json

    # Hand-craft a request whose metadata claims an unsupported dtype (complex64)
    # but whose framing is otherwise valid, to prove deserialize rejects it.
    real = torch.randn(2, 2, dtype=torch.float32)
    blob = bytearray(MES.serialize_execute_request(FINGERPRINT, {"x": real}))

    # Rewrite the JSON metadata's dtype to an unsupported one, keeping lengths sane
    # by rebuilding the whole message via the documented header layout.
    metadata_len = struct.unpack(">I", bytes(blob[1:5]))[0]
    metadata = json.loads(bytes(blob[9:9 + metadata_len]).decode("utf-8"))
    metadata["tensor_dtypes"] = ["torch.complex64"]
    new_meta = json.dumps(metadata).encode("utf-8")

    tail = bytes(blob[9 + metadata_len:])  # framed tensor payload, unchanged
    header = struct.pack(">BII", blob[0], len(new_meta), 1)
    tampered = header + new_meta + tail

    with pytest.raises(ValueError):
        MES.deserialize_execute_request(tampered)
