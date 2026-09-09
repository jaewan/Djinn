"""Cross-tenant differential oracle for model content identity.

M0 requirement 8: two loads whose *contents* differ under the same public model
name must not alias.  The plan is explicit that two ordinary loads of one
unchanged revision do not test this -- the collision has to be constructed from
distinct checkpoint revisions, adapters, or modified weights.

A Djinn client holds a ghost: metadata only, weights never leave the worker, so
it cannot hash weight values to tell two checkpoints apart.  The identity it can
carry is the public name, the pinned revision, the resolved config and the
parameter signature.  `FingerprintPolicy` already folds in architecture and
parameter signature, and its own comment names the residual case -- same
architecture, same shapes and dtypes, different weight values under an
unresolved revision -- with "pin a commit revision" as the mitigation.  That
mitigation was unreachable: the loader rejected every explicit `revision`.

These oracles pin the resulting contract:

- two pinned revisions of one public name get different fingerprints and
  different worker registrations, and each client receives output derived from
  its own checkpoint (the differential-weight / output-bleed check);
- two unpinned loads of the same name still share identity, which is the
  intended sharing the paper claims, not a bug.

Scope: content identity and aliasing. Both clients run in one process, so this
is not process-level tenant isolation -- that is the interleaving step. The
worker double keys its store by fingerprint, exactly as a real worker cache
would, so an aliasing fingerprint shows up as one client reading the other's
content.
"""

from tests.asplos_client_harness import (
    CLIENT_PRELUDE_WITH_TRANSFORMERS as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)

# Registration/execution scaffolding shared by both oracles: a worker double
# that stores per-fingerprint content and answers execution from it.
_DIFFERENTIAL_WORKER = r'''
worker = WorkerDouble(reserve_band_socket())

# fingerprint -> what the worker believes it registered.
registry = {}
registrations = []


@worker.handle(MessageType.REGISTER_MODEL)
def handle_register(payload):
    request = SecureSerializer.deserialize_request(payload)
    fingerprint = request["fingerprint"]
    revision = request.get("revision")
    registrations.append(
        {
            "fingerprint": fingerprint,
            "model_id": request["model_id"],
            "revision": revision,
        }
    )
    if fingerprint in registry and registry[fingerprint]["revision"] != revision:
        # A real worker cache would now serve one tenant another's weights.
        return SecureSerializer.serialize_response(
            {
                "status": "error",
                "message": (
                    "fingerprint %s already registered for revision %r, refusing to "
                    "alias revision %r"
                    % (fingerprint, registry[fingerprint]["revision"], revision)
                ),
            }
        )
    registry[fingerprint] = {"model_id": request["model_id"], "revision": revision}
    return SecureSerializer.serialize_response({"status": "success"})


@worker.handle(MessageType.EXECUTE_MODEL)
def handle_execute(payload):
    fingerprint, inputs, profile_id, metadata = (
        ModelExecutionSerializer.deserialize_execute_request(payload)
    )
    entry = registry[fingerprint]
    # Content-derived output: a distinct scale per checkpoint, so serving the
    # wrong entry is visible in the values the client receives.
    scale = REVISION_SCALES[entry["revision"]]
    return ModelExecutionSerializer.serialize_execute_response(
        {"logits": inputs["input_ids"].to(torch.float32) * scale},
        metrics={"duration_ms": 1.0},
        status="success",
    )


worker.start()
'''


def test_pinned_revisions_of_one_public_name_do_not_alias():
    """Different checkpoints under one name must not share identity."""

    body = (
        r'''
REVISION_SCALES = {"rev-aaaaaaa": 10.0, "rev-bbbbbbb": 1000.0, None: -1.0}
'''
        + _DIFFERENTIAL_WORKER
        + r'''
import transformers

init_result = djinn.init(
    server_address=worker.address,
    auto_connect=True,
    intercept_huggingface=True,
)

# Same public name, two pinned checkpoints. Ordinary Hugging Face usage.
model_a = transformers.AutoModelForCausalLM.from_pretrained(
    "shared/name", revision="rev-aaaaaaa"
)
model_b = transformers.AutoModelForCausalLM.from_pretrained(
    "shared/name", revision="rev-bbbbbbb"
)

prompt = torch.tensor([[1, 2, 3]])
out_a = model_a(prompt, attention_mask=torch.tensor([[1, 1, 1]]))
out_b = model_b(prompt, attention_mask=torch.tensor([[1, 1, 1]]))

server_modules = server_modules_imported()
asyncio.run(shutdown_runtime())
worker.stop()

fingerprints = [entry["fingerprint"] for entry in registrations]
revisions = [entry["revision"] for entry in registrations]
model_ids = sorted({entry["model_id"] for entry in registrations})

print("init_status=", init_result.get("status"))
print("handler_errors=", worker.handler_errors)
print("registrations=", registrations)
print("fingerprints=", fingerprints)
print("revisions=", revisions)
print("model_ids=", model_ids)
print("out_a_logits=", out_a["logits"].tolist())
print("out_b_logits=", out_b["logits"].tolist())
print("server_modules=", server_modules)

assert init_result.get("status") == "success", init_result
assert worker.handler_errors == [], worker.handler_errors

# One public name, two checkpoints, two identities.
assert model_ids == ["shared/name"], model_ids
assert sorted(revisions) == ["rev-aaaaaaa", "rev-bbbbbbb"], revisions
assert len(set(fingerprints)) == 2, (
    "two different checkpoints aliased onto one fingerprint: %r" % (fingerprints,)
)

# The differential check: each client got ITS OWN checkpoint's output.
assert out_a["logits"].tolist() == [[10.0, 20.0, 30.0]], out_a["logits"]
assert out_b["logits"].tolist() == [[1000.0, 2000.0, 3000.0]], out_b["logits"]

assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''
    )

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "two checkpoints under one public name aliased\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_unpinned_loads_of_one_name_share_identity():
    """Identical unpinned loads must still share, which is the intended reuse."""

    body = (
        r'''
REVISION_SCALES = {None: 5.0}
'''
        + _DIFFERENTIAL_WORKER
        + r'''
import transformers

init_result = djinn.init(
    server_address=worker.address,
    auto_connect=True,
    intercept_huggingface=True,
)

model_a = transformers.AutoModelForCausalLM.from_pretrained("shared/name")
model_b = transformers.AutoModelForCausalLM.from_pretrained("shared/name")

prompt = torch.tensor([[2, 4]])
out_a = model_a(prompt, attention_mask=torch.tensor([[1, 1]]))
out_b = model_b(prompt, attention_mask=torch.tensor([[1, 1]]))

asyncio.run(shutdown_runtime())
worker.stop()

fingerprints = [entry["fingerprint"] for entry in registrations]

print("init_status=", init_result.get("status"))
print("handler_errors=", worker.handler_errors)
print("registration_count=", len(registrations))
print("fingerprints=", fingerprints)
print("out_a_logits=", out_a["logits"].tolist())
print("out_b_logits=", out_b["logits"].tolist())

assert init_result.get("status") == "success", init_result
assert worker.handler_errors == [], worker.handler_errors
# Same name, same (unpinned) checkpoint, same config: one identity, and the
# manager registers it once.
assert len(set(fingerprints)) == 1, fingerprints
assert out_a["logits"].tolist() == out_b["logits"].tolist() == [[10.0, 20.0]], (
    out_a["logits"],
    out_b["logits"],
)
'''
    )

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "identical unpinned loads failed to share identity\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
