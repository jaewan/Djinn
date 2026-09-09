"""Bounded CPU structural controls; not actual13B or GPU timing evidence."""
from copy import deepcopy
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import threading
import time
import weakref

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from OSDI_Evaluation.resubmission_continuation.reference import full_reference
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import native, protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import retained


@pytest.fixture(scope="module")
def scope():
    value = protocol.small_scope(cuts=protocol.CUTS)
    # Deliberately short CPU fixture; it cannot pass the GPU-scope validator.
    recipient = [1, 3, 10, 17, 24, 31, 38]
    value["inputs"].update(recipient_ids=recipient, donor_ids=recipient[:-1] + [39],
                           attention_mask=[1] * 7, position_ids=list(range(7)))
    value.update(sequence_length=7, expected_output_shape=[1, 7, 128])
    return value


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=4,
        pretraining_tp=1, max_position_embeddings=4096, attention_dropout=0.0,
        use_cache=False, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        result = LlamaForCausalLM(config).eval().to(torch.float16)
    return result


def input_tensors(scope):
    return (torch.tensor([scope["inputs"]["recipient_ids"]]),
            torch.tensor([scope["inputs"]["donor_ids"]]),
            {name: torch.tensor([scope["inputs"][name]])
             for name in ("attention_mask", "position_ids")})


@pytest.mark.parametrize("count", [1, 10, 20, 30, 39])
def test_recompute_full_outputs_equal_independent_intervention_at_all_cuts(scope, model, count):
    recipient, donor, extra = input_tensors(scope)
    ordinary, _ = full_reference(model, recipient, count - 1, inputs=extra)
    donor_output, donor_hidden = full_reference(model, donor, count - 1, inputs=extra)
    intervention, _ = full_reference(model, recipient, count - 1,
        donor=donor_hidden[:, -1:, :], update="donor_all_channels", inputs=extra)
    worker = retained.RecomputeLlama(model, "model", scope)
    calls = []
    hook = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        output, recipient_handle = worker.capture("owner", recipient, count - 1, **extra)
        assert torch.equal(output, ordinary)
        output, donor_handle = worker.capture("owner", donor, count - 1, role="donor", **extra)
        assert torch.equal(output, donor_output)
        assert worker.park_owner("owner")["no_op"] is True
        assert worker.restore_owner("owner")["no_op"] is True
        assert torch.equal(worker.resume("owner", recipient_handle), ordinary)
        assert torch.equal(worker.resume("owner", recipient_handle,
            update="donor_all_channels", donor=donor_handle), intervention)
        assert torch.equal(worker.resume("owner", recipient_handle), ordinary)
        assert not torch.equal(intervention, ordinary)
        assert len(calls) == 5, "every declared output must execute one complete forward"
        assert worker.close("owner")["recipe_entries"] == 0
    finally:
        hook.remove()
        worker.close("owner")


def test_shortcut_refuses_different_prefix_and_partial_intervention(scope, model):
    invalid = deepcopy(scope)
    invalid["inputs"]["donor_ids"][1] += 1
    with pytest.raises(ValueError, match="identical prefix"):
        retained.RecomputeLlama(model, "model", invalid)
    worker = retained.RecomputeLlama(model, "model", scope)
    recipient, _, extra = input_tensors(scope)
    output, handle = worker.capture("owner", recipient, 9, **extra)
    del output
    calls = []
    hook = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        with pytest.raises(ValueError, match="unsupported recipe intervention"):
            worker.resume("owner", handle, update="donor_first_half_channels")
        assert calls == []
    finally:
        hook.remove()
        worker.close("owner")


def test_recompute_does_not_call_clone_oracle_or_retain_output(scope, model, monkeypatch):
    monkeypatch.setattr(native, "full_reference", lambda *_a, **_k: pytest.fail("timed path called oracle"))
    monkeypatch.setattr(native.RetainedLlama, "snapshot", lambda *_a, **_k: pytest.fail("recompute diagnostic snapshot"))
    worker = retained.RecomputeLlama(model, "model", scope)
    output, handle = worker.capture("owner", scope["inputs"]["recipient_ids"], 9)
    ref = weakref.ref(output)
    del output
    assert ref() is None
    first = worker.resume("owner", handle)
    second = worker.resume("owner", handle)
    assert torch.equal(first, second)
    assert first.untyped_storage()._cdata != second.untyped_storage()._cdata
    assert not any(torch.is_tensor(value) for record in worker.states.values()
                   for value in vars(record).values())
    assert worker.stats("owner")["activation_cache_entries"] == 0
    assert worker.stats("owner")["output_cache_entries"] == 0
    assert worker.stats("owner")["device_bytes"] == 0
    worker.close("owner")
    assert not worker.states
    assert not torch.cuda.is_initialized()


def test_recipe_ownership_stale_handle_and_wrong_cut_refuse_before_forward(scope, model):
    worker = retained.RecomputeLlama(model, "model", scope)
    output, recipient = worker.capture("owner", scope["inputs"]["recipient_ids"], 9)
    del output
    output, donor = worker.capture("owner", scope["inputs"]["donor_ids"], 19, role="donor")
    del output
    calls = []
    hook = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        with pytest.raises(PermissionError, match="foreign"):
            worker.resume("foreign", recipient)
        with pytest.raises(ValueError, match="role or cut"):
            worker.resume("owner", recipient, update="donor_all_channels", donor=donor)
        assert worker.close("foreign")["recipe_entries"] == 0
        assert len(worker.states) == 2
        worker.close("owner")
        with pytest.raises(KeyError, match="missing"):
            worker.resume("owner", recipient)
        assert calls == []
    finally:
        hook.remove()
        worker.close("owner")


def test_request_input_and_context_must_match_frozen_cpu_recipe(scope, model):
    worker = retained.RecomputeLlama(model, "model", scope)
    values = list(scope["inputs"]["recipient_ids"])
    values[-1] += 1
    with pytest.raises(ValueError, match="differs from frozen recipe"):
        worker.capture("owner", values, 9)
    with pytest.raises(ValueError, match="capture context differs"):
        worker.capture("owner", scope["inputs"]["recipient_ids"], 9, position_ids=list(range(1, 8)))
    with pytest.raises(ValueError, match="unsupported replay context"):
        worker.capture("owner", scope["inputs"]["recipient_ids"], 9, use_cache=True)
    assert not worker.states


@pytest.mark.parametrize("field,replacement", [
    ("attention_mask", [1, 1, 0, 1, 1, 1, 1]),
    ("position_ids", list(range(1, 8))),
    ("recipient_ids", [True, 3, 10, 17, 24, 31, 38]),
])
def test_recipe_shortcut_rejects_noncanonical_context(scope, field, replacement):
    invalid = deepcopy(scope)
    invalid["inputs"][field] = replacement
    with pytest.raises(ValueError):
        retained.validate_recompute_fixture(invalid)


def service_spec(scope):
    return {"base_scope": scope, "selected_cuts": [1, 10, 20, 30, 39], "warmup_cuts": [10]}


def run_local_episode(service, scope, owner):
    outputs = []
    value, meta = service.execute(owner, ids=scope["inputs"]["recipient_ids"],
        op="capture", cut=9, role="recipient")
    outputs.append(value)
    recipient = meta["continuation"]["handle"]
    value, meta = service.execute(owner, ids=scope["inputs"]["donor_ids"],
        op="capture", cut=9, role="donor")
    outputs.append(value)
    donor = meta["continuation"]["handle"]
    service.phase(owner, "IO_WAIT")
    service.phase(owner, "COMPUTE")
    for update in ("identity", "donor_all_channels", "identity"):
        value, _ = service.execute(owner, op="resume", handle=recipient, update=update,
                                  **({"donor": donor} if update != "identity" else {}))
        outputs.append(value)
    assert service.close(owner)["session_id"] == owner
    return outputs


@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_service_mode_really_removes_diagnostic_hooks(scope, model, arm, monkeypatch):
    service = retained.Service(model, service_spec(scope), arm)
    first = service.diagnostic({"op": "mode", "mode": "qualify"})
    assert first["actual"]["method_is_qualification"]
    qualified = run_local_episode(service, scope, "qualified")
    assert len(service.events) == 5
    full = [f"block:{i}" for i in range(40)] + ["final_norm", "lm_head"]
    tail = [f"block:{i}" for i in range(10, 40)] + ["final_norm", "lm_head"]
    for index, event in enumerate(service.events):
        assert event["visits"] == (tail if arm == "retained" and index > 1 else full)
        assert event["success"] and event["output_produced"]
        assert all(context["use_cache"] is False and not context["grad_enabled"]
                   for context in event["forward_contexts"])
    service.diagnostic({"op": "mode", "mode": "pilot"})
    assert service.execute is service.original
    assert service.actual()["method_is_original"]
    monkeypatch.setattr(native, "_member", lambda *_a, **_k: pytest.fail("pilot invoked content hash"))
    service.diagnostic({"op": "begin_episode", "owner": "pilot"})
    timed = run_local_episode(service, scope, "pilot")
    service.diagnostic({"op": "end_episode", "owner": "pilot"})
    assert len(service.events) == 5
    assert all(torch.equal(a, b) for a, b in zip(qualified, timed))
    assert service.actual()["active_diagnostic_hooks"] == 0
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in model.modules())


def test_episode_refuses_intrusive_mode_stats_fault_and_wrong_owner(scope, model):
    service = retained.Service(model, service_spec(scope))
    service.diagnostic({"op": "begin_episode", "owner": "pilot"})
    for command in ({"op": "mode", "mode": "qualify"}, {"op": "stats", "owner": "pilot"},
                    {"op": "events"}, {"op": "resources"},
                    {"op": "drop_backing", "owner": "pilot", "handle": "fake"}):
        with pytest.raises(ValueError, match="intrusive observation"):
            service.diagnostic(command)
    with pytest.raises(ValueError, match="request owner differs"):
        service.execute("foreign", ids=scope["inputs"]["recipient_ids"], op="capture", cut=9, role="recipient")
    with pytest.raises(ValueError, match="episode close owner"):
        service.diagnostic({"op": "end_episode", "owner": "foreign"})
    service.close("pilot")
    service.diagnostic({"op": "end_episode", "owner": "pilot"})
    with pytest.raises(ValueError, match="reused"):
        service.diagnostic({"op": "begin_episode", "owner": "pilot"})


def test_callable_observation_identifies_real_no_grad_wrapper_and_body(scope, model):
    service = retained.Service(model, service_spec(scope))
    initial = service.actual()
    assert initial["actual_callable"] == initial["original_callable"]
    assert initial["actual_callable"]["process_object_id"] == id(service.original)
    assert initial["actual_callable"]["source_file"].endswith("torch/utils/_contextlib.py")
    assert initial["actual_callable"]["unwrapped_body"]["source_file"].endswith("whitebox_13b_timing/retained.py")
    assert len(initial["actual_callable"]["source_sha256"]) == 64
    service.diagnostic({"op": "mode", "mode": "qualify"})
    qualified = service.actual()
    assert qualified["actual_callable"] == qualified["qualification_callable"]
    assert qualified["actual_callable"]["process_object_id"] != initial["actual_callable"]["process_object_id"]
    # A mode ACK cannot conceal an actual callable replaced afterward.
    service.execute = service.original
    observed = service.actual()
    assert observed["requested_mode"] == "qualification" and observed["method_is_original"]
    with pytest.raises(ValueError, match="callable changed"):
        service.diagnostic({"op": "events"})


def test_pilot_boundary_receipts_reach_independent_mode_reader(scope, model):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import reduce
    service = retained.Service(model, service_spec(scope))
    before = service.diagnostic({"op": "begin_episode", "owner": "owner"})
    service.close("owner")
    after = service.diagnostic({"op": "end_episode", "owner": "owner"})
    reduce.callable_observation(reduce.actual_mode(before), mode="timing", arm="retained")
    reduce.callable_observation(reduce.actual_mode(after), mode="timing", arm="retained")
    assert before["actual"]["open_episode"] == {"owner": "owner"}
    assert after["actual"]["open_episode"] is None


def test_snapshot_and_fault_have_actual_owner_scoped_weak_observations(scope, model):
    service = retained.Service(model, service_spec(scope))
    service.diagnostic({"op": "mode", "mode": "qualify"})
    for role in ("recipient", "donor"):
        value, meta = service.execute("owner", ids=scope["inputs"][role + "_ids"],
                                      op="capture", cut=9, role=role)
        if role == "recipient": handle = meta["continuation"]["handle"]
        del value
    captured = service.diagnostic({"op": "stats", "owner": "owner", "stage": "captured"})
    assert captured["observed_owned_tensor_refs"] > 0
    assert captured["live_owned_tensor_refs"] > 0
    assert captured["observed_output_refs"] == 4 and captured["live_output_refs"] == 0
    park = service.phase("owner", "IO_WAIT")
    assert park["qualification_parking"]["prepark_gpu_tensor_refs_observed"] == 0
    assert park["qualification_parking"]["before"]["cuda_allocated_bytes"] is None
    service.phase("owner", "COMPUTE")
    with pytest.raises(PermissionError):
        service.diagnostic({"op": "drop_backing", "owner": "foreign", "handle": handle})
    assert service.diagnostic({"op": "drop_backing", "owner": "owner", "handle": handle})["released"]
    with pytest.raises(KeyError):
        service.execute("owner", op="resume", handle=handle, update="identity")
    assert service.events[-1]["visits"] == [] and not service.events[-1]["success"]
    service.close("owner")
    closed = service.diagnostic({"op": "stats", "owner": "owner", "stage": "closed"})
    assert closed["records"] == closed["members"] == closed["authoritative_host_members"] == []
    assert closed["live_owned_tensor_refs"] == closed["live_output_refs"] == 0
    assert service.diagnostic({"op": "stats", "owner": "foreign", "stage": "closed"})["observed_output_refs"] == 0


@pytest.mark.parametrize("arm", ["retained", "recompute"])
def test_actual_byte_loop_delivers_independent_cpu_buffer_and_drops_worker_output(scope, model, arm):
    service = retained.Service(model, service_spec(scope), arm)
    server_sock, client_sock = socket.socketpair()
    server_sock.settimeout(10)
    client_sock.settimeout(10)
    transport = retained.Transport(client_sock, service_spec(scope))
    async def client():
        transport.diagnostic({"op": "mode", "mode": "qualify"})
        value, meta = await transport.execute("socket-owner", ids=scope["inputs"]["recipient_ids"],
            op="capture", cut=9, role="recipient")
        original = value.clone()
        handle = meta["continuation"]["handle"]
        assert meta["worker_start_ns"] <= meta["model_returned_ns"] <= meta["cpu_materialized_ns"]
        assert meta["output_d2h_payload_bytes"] == 0
        # Modifying a decoded response cannot corrupt the worker's checkpoint.
        value[0, 0, 0] += 100
        second, _ = await transport.execute("socket-owner", op="resume", handle=handle, update="identity")
        assert torch.equal(second, original)
        assert second.untyped_storage()._cdata != value.untyped_storage()._cdata
        current = transport.diagnostic({"op": "stats", "owner": "socket-owner", "stage": "identity"})
        assert current["live_output_refs"] == 0, "server retained a sent full output"
        await transport.close("socket-owner")
        closed = transport.diagnostic({"op": "stats", "owner": "socket-owner", "stage": "closed"})
        assert closed["live_owned_tensor_refs"] == closed["live_output_refs"] == 0
        assert closed["records"] == []
        transport.diagnostic({"op": "stop"})
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(retained.serve_connection, server_sock, service)
            asyncio.run(client())
            future.result(timeout=10)
    finally:
        transport.disconnect()
        server_sock.close()


def test_partial_send_failure_is_terminal_not_hidden_by_second_packet(scope, model, monkeypatch):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire
    service = retained.Service(model, service_spec(scope), "recompute")
    command = {"command": {"kind": "execute", "owner": "owner", "ids": scope["inputs"]["recipient_ids"],
                           "request": {"op": "capture", "cut": 9, "role": "recipient"}}}
    monkeypatch.setattr(wire, "recv_packet", lambda _sock: (command, None))
    sends = []
    refs = []
    def broken(_sock, metadata, tensor=None):
        sends.append(metadata)
        refs.append(weakref.ref(tensor))
        raise OSError("partial body write")
    monkeypatch.setattr(wire, "send_packet", broken)
    with pytest.raises(OSError, match="partial body write"):
        retained.serve_connection(object(), service)
    assert len(sends) == 1
    assert refs[0]() is None
    service.close("owner")


def test_connect_binds_canonical_scope_receipt_and_cpu_client(scope, tmp_path, monkeypatch):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support
    spec = service_spec(scope)
    spec["launch"] = {"deadline_s": 10}
    receipt = {"b": 2, "a": 1}
    receipt_path = tmp_path / "validation_receipt.json"
    support.write_json(receipt_path, receipt)
    ready = {"scope_sha256": retained._identity(spec), "arm": "retained", "worker_pid": 123,
             "receipt_sha256": retained._identity(receipt), "address": ["127.0.0.1", 15994]}
    support.write_json(tmp_path / "ready.json", ready)
    validations, opened = [], []
    monkeypatch.setattr(support, "validate_child", lambda *args: validations.append(args))
    monkeypatch.setattr(support, "check_resources", lambda *args, **kwargs: None)
    class FakeSocket:
        def setsockopt(self, level, option, value):
            assert (level, option, value) == (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.nodelay = value
        def getsockopt(self, level, option):
            assert (level, option) == (socket.IPPROTO_TCP, socket.TCP_NODELAY)
            return self.nodelay
    sentinel = FakeSocket()
    monkeypatch.setattr(retained.socket, "create_connection",
                        lambda address, timeout: opened.append((address, timeout)) or sentinel)
    transport, setup = asyncio.run(retained.connect(spec, tmp_path, receipt_path))
    assert transport.sock is sentinel and len(validations) == 1
    assert opened == [(("127.0.0.1", 15994), 10)]
    assert setup["client_visible_gpus"] == 0 and setup["client_cuda_initialized"] is False
    assert setup["connection_tcp_nodelay"] == 1
    assert setup["worker"]["receipt_sha256"] == retained._identity(json.loads(receipt_path.read_text()))
    wrong = dict(ready, receipt_sha256="0" * 64)
    monkeypatch.setattr(support, "read_json", lambda path: wrong if path.name == "ready.json" else receipt)
    with pytest.raises(ValueError, match="validation receipt differs"):
        asyncio.run(retained.connect(spec, tmp_path, receipt_path))
    assert len(opened) == 1


def test_service_observer_detects_retained_host_only_mutation(scope, model):
    service = retained.Service(model, service_spec(scope))
    service.diagnostic({"op": "mode", "mode": "qualify"})
    value, meta = service.execute("owner", ids=scope["inputs"]["recipient_ids"],
                                  op="capture", cut=9, role="recipient")
    del value
    handle = meta["continuation"]["handle"]
    service.phase("owner", "IO_WAIT")
    service.phase("owner", "COMPUTE")
    first = service.diagnostic({"op": "stats", "owner": "owner", "stage": "restored"})
    service.policy.host_images[handle]["hidden"][0, 0, 0] += 1
    second = service.diagnostic({"op": "stats", "owner": "owner", "stage": "restored"})
    def hidden(state, key):
        return next(row for row in state[key] if row["name"] == "recipient.hidden")["content_sha256"]
    assert hidden(first, "members") == hidden(second, "members")
    assert hidden(first, "authoritative_host_members") != hidden(second, "authoritative_host_members")
    service.close("owner")


def test_tcp_nodelay_is_observed_at_both_real_endpoints(record_property):
    """CPU-only transport probe, not a GPU/application latency comparison.

    Before selection, the same metadata framing yielded86–88ms round trips on
    default loopback TCP sockets, versus0.28–0.88ms with NODELAY. This bounded
    regression records fresh diagnostic intervals, but does not assert timing
    thresholds or turn that one observation into a performance claim.
    """
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire
    observations, errors = [], []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        retained.configure_tcp_socket(listener)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        def serve():
            try:
                with listener.accept()[0] as conn:
                    server_nodelay = retained.configure_tcp_socket(conn)
                    for _ in range(4):
                        head, body = wire.recv_packet(conn)
                        assert body is None
                        wire.send_packet(conn, {"owner": head["owner"], "server_nodelay": server_nodelay})
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=serve)
        thread.start()
        try:
            with socket.create_connection(listener.getsockname(), timeout=5) as conn:
                assert retained.configure_tcp_socket(conn) == 1
                for index in range(4):
                    started = time.monotonic_ns()
                    wire.send_packet(conn, {"owner": "CPU-probe-" + str(index)})
                    head, tensor = wire.recv_packet(conn)
                    observations.append((time.monotonic_ns() - started) / 1e6)
                    assert tensor is None and head == {"owner": "CPU-probe-" + str(index), "server_nodelay": 1}
        finally:
            thread.join(timeout=5)
        assert not thread.is_alive() and not errors
    record_property("cpu_metadata_roundtrip_ms_no_performance_claim", json.dumps(observations))
