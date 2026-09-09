"""Oracle for the explicit persistent-state ownership contract.

The paper claims designated private state, not inferred lifetimes, so the
contract has to be checkable from application code.  This oracle drives
`djinn.persist(...)` against a loopback worker double and pins each rule the
contract states:

- create, read back, write, read again, release -- all over the real wire, as
  `PERSIST_STATE`/`READ_STATE`/`WRITE_STATE`/`RELEASE_STATE`;
- repeated reads are idempotent and return the last written value;
- mutating the local tensor afterwards does not change remote state;
- a released handle raises rather than returning an empty tensor;
- a lost state raises `StateNotFoundError` rather than yielding zeros;
- a handle from another session cannot be used, even knowing its state id;
- no `djinn.server` import happens on the client.

Scope, stated plainly: this is the client half of the contract only.  The double
stores tensors in a dict, so worker-side parking and restoration are NOT proven.
Nor is M0's idle-survival requirement: no time passes here and nothing is
evicted, so the repeated reads show idempotence, not survival across 0 s / 1 s /
60 s / >10 min.  That requires a real worker that actually parks, and is the next
dependency.
"""

from tests.asplos_client_harness import (
    CLIENT_PRELUDE as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)


def test_persistent_state_contract_holds_over_the_wire():
    """Designated state must round-trip, stay owned, and fail loudly."""

    body = r'''
worker = WorkerDouble(reserve_band_socket())

# The worker double's store. Values are held as bytes to force a real
# serialization round trip in both directions.
state_store = {}
state_owner = {}
operations = []


@worker.handle(MessageType.PERSIST_STATE)
def handle_persist(payload):
    request = SecureSerializer.deserialize_request(payload)
    operations.append(("PERSIST", request["state_id"], request.get("name")))
    assert torch.is_tensor(request["tensor"]), type(request["tensor"])
    state_store[request["state_id"]] = request["tensor"].clone()
    state_owner[request["state_id"]] = request["session_id"]
    return SecureSerializer.serialize_response({"status": "success"})


@worker.handle(MessageType.READ_STATE)
def handle_read(payload):
    request = SecureSerializer.deserialize_request(payload)
    state_id = request["state_id"]
    operations.append(("READ", state_id, request["session_id"]))
    if state_id not in state_store:
        return SecureSerializer.serialize_response(
            {"status": "error", "reason": "not_found", "message": "no such state"}
        )
    if state_owner[state_id] != request["session_id"]:
        return SecureSerializer.serialize_response(
            {"status": "error", "message": "state belongs to another session"}
        )
    return SecureSerializer.serialize_response(
        {"status": "success", "tensor": state_store[state_id]}
    )


@worker.handle(MessageType.WRITE_STATE)
def handle_write(payload):
    request = SecureSerializer.deserialize_request(payload)
    state_id = request["state_id"]
    operations.append(("WRITE", state_id, request["session_id"]))
    if state_id not in state_store:
        return SecureSerializer.serialize_response(
            {"status": "error", "reason": "not_found", "message": "no such state"}
        )
    state_store[state_id] = request["tensor"].clone()
    return SecureSerializer.serialize_response({"status": "success"})


@worker.handle(MessageType.RELEASE_STATE)
def handle_release(payload):
    request = SecureSerializer.deserialize_request(payload)
    state_id = request["state_id"]
    operations.append(("RELEASE", state_id, request["session_id"]))
    state_store.pop(state_id, None)
    state_owner.pop(state_id, None)
    return SecureSerializer.serialize_response({"status": "success"})


worker.start()

init_result = djinn.init(server_address=worker.address, auto_connect=True)

original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
handle = djinn.persist(original, name="steering_vector")

# Repeated reads must be idempotent. No time passes and nothing is evicted, so
# this is NOT the M0 idle-survival requirement.
reads = {}
reads["first"] = handle.read()
reads["repeat_1"] = handle.read()
reads["repeat_2"] = handle.read()
reads["repeat_3"] = handle.read()

# Local mutation must not reach remote state.
original.mul_(1000.0)
reads["after_local_mutation"] = handle.read()

# Explicit update is the only way to change it.
handle.write(torch.tensor([[9.0, 8.0], [7.0, 6.0]]))
reads["after_write"] = handle.read()

# A foreign handle must not be usable, even knowing the state id.
foreign = djinn.PersistentTensor(
    state_id=handle.state_id,
    session_id="some-other-tenant",
    name="stolen",
    shape=handle.shape,
    dtype=handle.dtype,
)
try:
    foreign.read()
except djinn.StateHandleClosedError as exc:
    foreign_refused = str(exc)
else:
    foreign_refused = None

# The client-side check above never reaches the wire, so also exercise the
# worker's own ownership check: a handle in THIS session naming state the worker
# records as another tenant's. A real attacker bypasses the client check, so the
# worker's refusal is the one that matters.
state_store["other-tenant-state"] = torch.tensor([[42.0]])
state_owner["other-tenant-state"] = "another-tenant"
cross_tenant = djinn.PersistentTensor(
    state_id="other-tenant-state",
    session_id=handle.session_id,
    name="cross-tenant",
    shape=torch.Size([1, 1]),
    dtype=torch.float32,
)
try:
    cross_tenant.read()
except djinn.DjinnError as exc:
    worker_refused = "%s: %s" % (type(exc).__name__, exc)
else:
    worker_refused = None

# Losing state must raise, never yield zeros.
orphan = djinn.persist(torch.tensor([5.0]), name="orphan")
state_store.pop(orphan.state_id)
try:
    orphan.read()
except djinn.StateNotFoundError as exc:
    missing_refused = type(exc).__name__
else:
    missing_refused = None

# Release destroys, and is distinct from parking.
handle.close()
released_own_state_present = handle.state_id in state_store
# Releasing one tenant's state must leave another tenant's untouched.
other_tenant_survived = state_store.get("other-tenant-state")
handle.close()  # idempotent
try:
    handle.read()
except djinn.StateHandleClosedError as exc:
    closed_refused = str(exc)
else:
    closed_refused = None

server_modules = server_modules_imported()
asyncio.run(shutdown_runtime())
worker.stop()

print("init_status=", init_result.get("status"))
print("handle=", handle)
print("handler_errors=", worker.handler_errors)
print("operation_kinds=", [op[0] for op in operations])
print("observed_message_types=", sorted(set(worker.observed_message_types())))
for label, value in reads.items():
    print("read_%s=" % label, value.tolist())
print("foreign_refused=", foreign_refused)
print("worker_refused=", worker_refused)
print("missing_refused=", missing_refused)
print("closed_refused=", closed_refused)
print("released_own_state_present=", released_own_state_present)
print("other_tenant_survived=", other_tenant_survived)
print("attempted_server_imports=", attempted_server_imports)
print("server_modules=", server_modules)

assert init_result.get("status") == "success", init_result
assert worker.handler_errors == [], worker.handler_errors

# Every state operation crossed the wire under its own message type.
assert int(MessageType.PERSIST_STATE) in worker.observed_message_types()
assert int(MessageType.READ_STATE) in worker.observed_message_types()
assert int(MessageType.WRITE_STATE) in worker.observed_message_types()
assert int(MessageType.RELEASE_STATE) in worker.observed_message_types()

# Reads are idempotent and return what was persisted.
persisted = [[1.0, 2.0], [3.0, 4.0]]
for label in ("first", "repeat_1", "repeat_2", "repeat_3"):
    assert reads[label].tolist() == persisted, (label, reads[label])

# Local mutation of the source tensor did not touch remote state.
assert reads["after_local_mutation"].tolist() == persisted, reads["after_local_mutation"]
assert original.tolist() == [[1000.0, 2000.0], [3000.0, 4000.0]], original

# Explicit write is visible.
assert reads["after_write"].tolist() == [[9.0, 8.0], [7.0, 6.0]], reads["after_write"]

# Ownership, loss and closure all fail loudly.
assert foreign_refused is not None, "a foreign session read another tenant's state"
assert "some-other-tenant" in foreign_refused, foreign_refused
# The worker refused independently of the client-side check.
assert worker_refused is not None, "the worker served another tenant's state"
assert "another session" in worker_refused, worker_refused
assert "42.0" not in worker_refused, worker_refused
assert missing_refused == "StateNotFoundError", missing_refused
assert closed_refused is not None, "a closed handle still served a read"
assert "closed" in closed_refused, closed_refused
assert released_own_state_present is False, "close did not destroy the state"
assert other_tenant_survived is not None, "close destroyed another tenant's state"
assert other_tenant_survived.tolist() == [[42.0]], other_tenant_survived

assert attempted_server_imports == [], attempted_server_imports
assert server_modules == [], server_modules
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "the persistent-state contract did not hold\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_persist_fails_closed_without_a_worker():
    """Persisting into local memory would survive nothing, so it must raise."""

    body = r'''
local_result = djinn.init(auto_connect=False)

try:
    djinn.persist(torch.tensor([1.0, 2.0]), name="no-worker")
except djinn.RemoteConnectionRequiredError as exc:
    refused = str(exc)
else:
    refused = None

asyncio.run(shutdown_runtime())

print("local_status=", local_result.get("status"))
print("refused=", refused)
print("attempted_server_imports=", attempted_server_imports)

assert local_result.get("status") == "success", local_result
assert refused is not None, "djinn.persist silently kept state in local memory"
assert "connected worker" in refused, refused
assert attempted_server_imports == [], attempted_server_imports
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "djinn.persist did not fail closed without a worker\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
