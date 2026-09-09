"""Live-wire oracle for ordinary model registration and execution.

The prior invocation oracle injected an offline coordinator, so production
`_send_tcp_request`, model-execution serialization, response framing and output
decoding were all replaced by a double.  This oracle removes that shortcut: the
application body calls only `djinn.init(...)`, ordinary `from_pretrained(...)`
and ordinary `model(...)`, and every byte crosses a real loopback socket.

What this makes decidable:

- registration and execution reach the worker as `REGISTER_MODEL` (0x05) and
  `EXECUTE_MODEL` (0x06) frames, in that order, on the production framing;
- the input tensors arrive byte-faithful, checked by echoing them back and
  comparing against the tensors the application passed;
- the returned structured output is decoded from the worker's response through
  `ModelExecutionSerializer` (`PROTOCOL_VERSION = 0x02`), verified by a
  worker-only arithmetic transform plus a signature tensor that no local path
  computes;
- registration stays metadata-only: `state_dict()` is a fatal sentinel and the
  original Hugging Face loader is fatal, so a weight-loading fall-through
  cannot pass quietly.

Scope: no GPU, no real checkpoint, no `djinn.server` import on the client.  The
worker double answers on the wire; it does not run a real model, so this oracle
proves transport and output fidelity, not worker-side execution correctness.
"""

from tests.asplos_client_harness import (
    CLIENT_PRELUDE_WITH_TRANSFORMERS as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)


def test_ordinary_model_call_executes_over_the_wire():
    """`from_pretrained` + `model(...)` must round-trip through a real socket."""

    body = r'''
from djinn.core.ghost_loader import HuggingFaceGhostModel

# A worker-only transform: no local execution path computes these values.
WORKER_SCALE = 3.0
WORKER_BIAS = 0.5
WORKER_SIGNATURE = 424242.0

state_dict_calls = []


def forbidden_state_dict(self, *args, **kwargs):
    state_dict_calls.append(True)
    raise AssertionError("ghost registration attempted weight serialization")


HuggingFaceGhostModel.state_dict = forbidden_state_dict

worker = WorkerDouble(reserve_band_socket())
registered_requests = []
executed_requests = []
received_inputs = []


@worker.handle(MessageType.REGISTER_MODEL)
def handle_register(payload):
    request = SecureSerializer.deserialize_request(payload)
    assert request["type"] == "REGISTER_MODEL", request
    assert request["ghost"] is True, request
    assert request["model_id"] == "offline/tiny", request
    assert request["descriptor"]["ghost"] is True, request
    assert request["weight_ids"] == [], request
    assert "weights_binary" not in request, sorted(request)
    registered_requests.append(request["fingerprint"])
    return SecureSerializer.serialize_response({"status": "success"})


@worker.handle(MessageType.EXECUTE_MODEL)
def handle_execute(payload):
    fingerprint, inputs, profile_id, metadata = (
        ModelExecutionSerializer.deserialize_execute_request(payload)
    )
    executed_requests.append(fingerprint)
    received_inputs.append({name: value.clone() for name, value in inputs.items()})
    result = {
        "logits": inputs["input_ids"].to(torch.float32) * WORKER_SCALE + WORKER_BIAS,
        # Echoed so the client can prove the tensor arrived unaltered.
        "attention_mask": inputs["attention_mask"],
        "worker_signature": torch.tensor([[WORKER_SIGNATURE]], dtype=torch.float32),
    }
    return ModelExecutionSerializer.serialize_execute_response(
        result,
        metrics={"duration_ms": 1.25},
        status="success",
    )


worker.start()

application_input_ids = torch.tensor([[1, 2, 3]])
application_attention_mask = torch.tensor([[1, 1, 1]])


def ordinary_application():
    # One enablement call, then ordinary PyTorch and Hugging Face usage.
    init_result = djinn.init(
        server_address=worker.address,
        auto_connect=True,
        intercept_huggingface=True,
    )
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained("offline/tiny")
    output = model(application_input_ids, attention_mask=application_attention_mask)
    return init_result, output


init_result, output = ordinary_application()

asyncio.run(shutdown_runtime())
worker.stop()
server_modules = server_modules_imported()

expected_logits = application_input_ids.to(torch.float32) * WORKER_SCALE + WORKER_BIAS

print("worker_address=", worker.address)
print("init_status=", init_result.get("status"))
print("init_gpu_count=", init_result.get("gpu_count"))
print("observed_message_types=", worker.observed_message_types())
print("observed_request_types=", worker.observed_request_types)
print("handler_errors=", worker.handler_errors)
print("registered_requests=", registered_requests)
print("executed_requests=", executed_requests)
print("received_inputs=", received_inputs)
print("state_dict_calls=", len(state_dict_calls))
print("local_loads=", FakeAutoModelForCausalLM.local_loads)
print("output_keys=", sorted(output))
print("output_logits=", output["logits"])
print("expected_logits=", expected_logits)
print("output_attention_mask=", output["attention_mask"])
print("output_worker_signature=", output["worker_signature"])
print("accepted_connections=", len(worker.accepted_connections))
print("attempted_server_imports=", attempted_server_imports)
print("server_modules=", server_modules)

assert init_result.get("status") == "success", init_result
assert init_result.get("gpu_count") == SENTINEL_GPU_COUNT, init_result
assert worker.handler_errors == [], worker.handler_errors

# Registration must precede execution, and both must cross the wire.
assert worker.observed_message_types() == [
    int(MessageType.WARMUP_GPU),
    int(MessageType.GET_CAPABILITIES),
    int(MessageType.REGISTER_MODEL),
    int(MessageType.EXECUTE_MODEL),
], worker.observed_message_types()
assert len(registered_requests) == 1, registered_requests
assert executed_requests == registered_requests, (executed_requests, registered_requests)

# Metadata-only registration.
assert len(state_dict_calls) == 0, len(state_dict_calls)
assert FakeAutoModelForCausalLM.local_loads == 0, FakeAutoModelForCausalLM.local_loads

# Inputs arrived byte-faithful.
assert len(received_inputs) == 1, received_inputs
assert sorted(received_inputs[0]) == ["attention_mask", "input_ids"], received_inputs[0]
assert torch.equal(received_inputs[0]["input_ids"], application_input_ids)
assert torch.equal(received_inputs[0]["attention_mask"], application_attention_mask)

# Outputs were decoded from the worker's response, not computed locally.
assert sorted(output) == ["attention_mask", "logits", "worker_signature"], sorted(output)
assert torch.equal(output["logits"], expected_logits), output["logits"]
assert torch.equal(output["attention_mask"], application_attention_mask)
assert float(output["worker_signature"].item()) == WORKER_SIGNATURE

assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "ordinary model execution did not round-trip over the wire\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
