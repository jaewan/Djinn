"""Synthetic evidence adversaries; no synthetic result qualifies a GPU."""
from copy import deepcopy
import pytest

from . import profile_audit as audit
from OSDI_Evaluation.resubmission_replay.h100_profile.test_audit import baseline_fixture as original_fixture
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_reduce import rewrite


def version(report, *traces):
    report["diagnostic_schema"] = "h100-integrated-profile-report/1"
    report["diagnostic_spec"]["schema"] = "h100-integrated-comparative-profile/1"
    for trace in traces:
        trace["schema"] = "h100-integrated-profile-trace/1"


def baseline_fixture(arm="retained"):
    report, client, worker, reference, arrays = original_fixture(arm)
    version(report, client, worker)
    def scale(value):
        if isinstance(value, dict):
            return {key: val*100 if key.endswith("_ns") and type(val) is int else scale(val)
                    for key,val in value.items()}
        if isinstance(value,list): return [scale(val) for val in value]
        return value
    report,client,worker = (scale(value) for value in (report,client,worker))
    for trace in (client,worker):
        by_id = {row["id"]:row for row in trace["events"]}
        for row in trace["events"]: row["_parent"] = by_id.get(row["parent_id"])
    for row in worker["events"]:
        if row["name"] == "baseline_execute_cpu_completed":
            row.update(output_materialization="fresh_pinned_cpu_fp32_current_stream_event", output_cpu_is_pinned=True)
    def mode(value):
        current = audit.ag.actual_mode(value)
        for key in ("actual_callable", "original_callable"):
            current[key]["source_file"] = "/fixture/h100_integrated_repair/profile_tracing.py"
    mode(report["final"]["worker_resources"])
    def add(trace,name,start,end,parent=None,**fields):
        row=dict(role=trace["role"],name=name,start_ns=start,end_ns=end,_parent=parent,
                 process_cpu_start_ns=start,process_cpu_end_ns=end,thread_cpu_start_ns=start,
                 thread_cpu_end_ns=end,thread_id=1,thread_id_end=1,**fields)
        trace["events"].append(row)
        return row
    for ep in report["episodes"]:
        mode(ep["mode_before"]);mode(ep["mode_after"])
        for stage,meta in ep["outputs"].items():
            meta["metrics"].update(output_materialization="fresh_pinned_cpu_fp32_current_stream_event",
                                   output_cpu_is_pinned=True)
            app=next(row for row in client["events"] if row["name"] == "application_execute"
                     and row["owner"] == ep["owner"] and row["stage"] == stage)
            t=app["start_ns"]
            sock=dict(local_host="127.0.0.1",local_port=20000,peer_host="127.0.0.1",peer_port=15994)
            wsock=dict(sock,local_port=15994,peer_port=20000)
            receive=add(client,"client_wire_recv_packet",t+100,t+795,app,tensor_bytes=65536,
                        output_device="cpu",output_dtype="torch.float32",output_contiguous=True,
                        output_owns_storage=True,**sock)
            read=next(row for row in client["events"] if row["name"] == "client_wire_read_into"
                      and row["_parent"] is app)
            read.update(_parent=receive,start_ns=t+730,end_ns=t+790,**sock)
            read.update(process_cpu_start_ns=t+730,process_cpu_end_ns=t+790,thread_cpu_start_ns=t+730,thread_cpu_end_ns=t+790)
            for size,start,end in ((4,t+100,t+711),(1000,t+713,t+724)):
                add(client,"client_wire_read_into",start,end,receive,requested_bytes=size,recv_bytes=size,
                    recv_calls=1,recv_wall_ns=1,recv_process_cpu_ns=0,recv_thread_cpu_ns=0,**sock)
            send=add(worker,"worker_wire_send_packet",t+705,t+780,**wsock)
            for size,start,end in ((4,t+706,t+710),(1000,t+712,t+720),(65536,t+725,t+779)):
                add(worker,"worker_socket_sendall",start,end,send,bytes=size,**wsock)
    for trace in (client,worker):
        for i,row in enumerate(sorted(trace["events"],key=lambda row:(row["start_ns"],-row["end_ns"]))): row["id"]=i+1
        for row in trace["events"]:
            parent=row.pop("_parent");row["parent_id"]=None if parent is None else parent["id"]
        trace["events"].sort(key=lambda row:row["end_ns"])
    return report, client, worker, reference, arrays


def djinn_fixture():
    from OSDI_Evaluation.resubmission_replay.response_attribution.test_service_reduce import fixture
    from OSDI_Evaluation.resubmission_replay.h100_profile.test_audit import diagnostic
    old_report, old_client, old_worker, reference, old_arrays = fixture()
    report = deepcopy(old_report)
    diagnostic(report)
    version(report)
    original = old_report["episodes"][0]
    report["episodes"] = []
    traces = []
    for old in (old_client, old_worker):
        trace = deepcopy(old)
        trace.update(schema="h100-integrated-profile-trace/1", arm="djinn", events=[])
        trace["sources"] = [r for r in trace["sources"] if r.get("instrumentation") in {"source_only", "service_wrapper"}]
        for i, name in enumerate(sorted(audit.ROLE_NAMES[trace["role"]])):
            target, module, qualname, suffix = audit.OWNED[name]
            row = dict(name=name, target=target, module=module, qualname=qualname, source_file="/fixture"+suffix,
                       source_file_sha256="d"*64, first_line=10, instrumentation="owned_response_wrapper")
            for key in ("descriptor_id", "callable_id", "code_id"):
                row["before_"+key] = 100+i
                row["installed_"+key] = 200+i
            trace["sources"].insert(i, row)
        trace["restoration"] = []
        for row in reversed(trace["sources"]):
            if row.get("instrumentation") == "source_only":
                continue
            end = dict(name=row["name"], target=row["target"], foreign_change=False, exact_original_restored=True)
            for key in ("descriptor_id", "callable_id", "code_id"):
                end["before_"+key] = end["restored_"+key] = row["before_"+key]
                end["installed_"+key] = end["observed_exit_"+key] = row["installed_"+key]
            trace["restoration"].append(end)
        traces.append(trace)
    arrays = {}
    def shift(value, delta):
        if isinstance(value, dict):
            return {key: val+delta if key.endswith("_ns") and type(val) is int else shift(val, delta)
                    for key,val in value.items()}
        if isinstance(value, list): return [shift(v, delta) for v in value]
        return value
    def add(role, name, start, end, parent=None, **fields):
        row = dict(role=role, name=name, start_ns=start, end_ns=end, _parent=parent,
                   process_cpu_start_ns=start, process_cpu_end_ns=end, thread_cpu_start_ns=start,
                   thread_cpu_end_ns=end, thread_id=1, thread_id_end=1, **fields)
        traces[0 if role == "client" else 1]["events"].append(row)
        return row
    for index, (cut,warmup,owner) in enumerate(audit.EXPECTED):
        ep = shift(rewrite(deepcopy(original), original["owner"], owner), index*1000000)
        ep.update(cut_count=cut, warmup=warmup)
        report["episodes"].append(ep)
        for ordinal, stage in enumerate(audit.ag.STAGES):
            meta = ep["outputs"][stage]
            arrays[meta["tensor_file"]] = old_arrays[original["outputs"][stage]["tensor_file"]].clone()
            call = next(row for row in ep["calls"] if row["operation"] == stage)
            t, size, frame = call["start_ns"], 65536, 66536
            sock = dict(local_host="127.0.0.1", local_port=20000+5*index+ordinal,
                        peer_host="127.0.0.1", peer_port=15991)
            wsock = dict(connection=1+5*index+ordinal, **sock)
            wsock.update(local_port=15991, peer_port=sock["local_port"])
            app = add("client", "application_execute", t+10, t+8500, owner=owner, stage=stage, ordinal=ordinal)
            request = add("client", "request_owned_model", t+20, t+8400, app, bytes=frame, message_type=6,
                          status="success", hash_frame_requested=False, frame_hash_present=False,
                          receiver_tensor_bytes=size, receiver_allocation_ms=.01, receiver_tensor_receive_ms=.02,
                          receiver_body_receive_and_parse_ms=.04, receiver_metadata_and_publish_ms=.01,
                          receiver_request_through_return_ms=.08)
            add("client", "owned_receive_into", t+100, t+4000, request, requested_bytes=9,
                completed_bytes=9, digest_enabled=False, **sock)
            add("client", "owned_receive_into", t+4001, t+4100, request, requested_bytes=1000,
                completed_bytes=1000, digest_enabled=False, **sock)
            add("client", "owned_allocate_tensor", t+4200, t+4300, request, bytes=size,
                device="cpu", dtype="torch.float32", contiguous=True, owns_storage=True)
            add("client", "owned_receive_into", t+4400, t+7300, request, requested_bytes=size,
                completed_bytes=size, digest_enabled=False, **sock)
            server = add("worker", "server_message", t+40, t+7500, message_type=6, **wsock)
            add("worker", "executor_cpu_completed", t+60, t+2500, server, owner=owner, original_return_completed=True)
            encode = add("worker", "serialize_execute_response_segments", t+2600, t+3400, server,
                         bytes=frame, pieces=8, owners=1)
            add("worker", "tensor_byte_view", t+2700, t+3000, encode, bytes=size, device="cpu",
                dtype="torch.float32", contiguous=True)
            add("worker", "worker_write", t+3900, t+4900, server, bytes=frame+9, **wsock)
            add("worker", "worker_drain", t+5000, t+7000, server, **wsock)
    for trace in traces:
        for i,row in enumerate(sorted(trace["events"], key=lambda row: row["start_ns"])): row["id"] = i+1
        for row in trace["events"]:
            parent=row.pop("_parent"); row["parent_id"] = None if parent is None else parent["id"]
        trace["events"].sort(key=lambda row: row["end_ns"])
    return report, *traces, reference, arrays


@pytest.mark.parametrize("arm", ["djinn", "retained", "recompute"])
def test_complete_independent_full_history_with_new_mechanism(arm):
    report, client, worker, ref, arrays = djinn_fixture() if arm == "djinn" else baseline_fixture(arm)
    result = audit.reduce_report(report, client, worker, ref, lambda m: arrays[m["tensor_file"]])
    assert result["accepted"], [r for r in result["checks"] if not r["passed"]]
    assert result["numerical_full_output_qualified"]
    assert not result["capture_custody_qualified"] and not result["comparative_pilot_qualified"]


@pytest.mark.parametrize("change", ["old_materialization", "not_pinned", "wrong_bytes", "worker_metadata_mismatch"])
def test_prospective_pinned_baseline_refusal(change):
    report, client, worker, ref, arrays = baseline_fixture()
    metrics = report["episodes"][-1]["outputs"]["identity_after"]["metrics"]
    event = max((r for r in worker["events"] if r["name"] == "baseline_execute_cpu_completed"), key=lambda r:r["start_ns"])
    if change == "old_materialization":
        event["output_materialization"] = metrics["output_materialization"] = "blocking_cpu_contiguous_no_dtype_cast"
    elif change == "not_pinned": metrics["output_cpu_is_pinned"] = False
    elif change == "wrong_bytes": event["output_d2h_payload_bytes"] -= 4
    else: metrics["cpu_materialized_ns"] -= 1
    result = audit.reduce_report(report, client, worker, ref, lambda m: arrays[m["tensor_file"]])
    assert not result["accepted"] and result["numerical_full_output_qualified"]


@pytest.mark.parametrize("change", ["missing_episode", "sampled", "last_value", "wrong_dtype", "reference",
    "duplicate_file", "close", "old_schema", "kineto", "foreign_source", "restore", "owner", "socket",
    "partial", "hash", "allocation_owner", "encode_bytes", "missing_write", "metadata_timing"])
def test_owned_history_rejects_contract_or_trace_change(change):
    report, client, worker, ref, arrays = djinn_fixture()
    ep = report["episodes"][-1]
    filename = ep["outputs"]["identity_after"]["tensor_file"]
    def last(trace, name): return max((r for r in trace["events"] if r["name"] == name), key=lambda r:r["start_ns"])
    if change == "missing_episode": report["episodes"].pop()
    elif change == "sampled": arrays[filename] = arrays[filename][:,:1,:]
    elif change == "last_value": arrays[filename].flatten()[-1] += 1
    elif change == "wrong_dtype": arrays[filename] = arrays[filename].half()
    elif change == "reference":
        original = ref
        ref = lambda cut,stage: original(cut,stage)+1 if stage == "native_identity_2" else original(cut,stage)
    elif change == "duplicate_file": ep["outputs"]["identity_after"]["tensor_file"] = ep["outputs"]["identity"]["tensor_file"]
    elif change == "close": ep["calls"][-1]["receipt"]["session_id"] = "foreign"
    elif change == "old_schema": report["diagnostic_spec"]["schema"] = "h100-comparative-profile/1"
    elif change == "kineto": report["diagnostic_spec"]["diagnostic_mode"] = "kineto"
    elif change == "foreign_source": client["sources"][0]["module"] = "foreign"
    elif change == "restore": worker["restoration"][0]["foreign_change"] = True
    elif change == "owner": last(worker,"executor_cpu_completed")["owner"] = "foreign"
    elif change == "socket": last(client,"owned_receive_into")["peer_port"] += 1
    elif change == "partial": last(client,"owned_receive_into")["completed_bytes"] -= 1
    elif change == "hash": last(client,"request_owned_model")["hash_frame_requested"] = True
    elif change == "allocation_owner": last(client,"owned_allocate_tensor")["owns_storage"] = False
    elif change == "encode_bytes": last(worker,"serialize_execute_response_segments")["bytes"] -= 1
    elif change == "missing_write": last(worker,"worker_write")["bytes"] -= 1
    elif change == "metadata_timing": last(client,"request_owned_model").pop("receiver_allocation_ms")
    result = audit.reduce_report(report, client, worker, ref, lambda m: arrays[m["tensor_file"]])
    assert not result["accepted"], change


def test_actual_entrypoint_refuses_mocked_small_history():
    with pytest.raises(ValueError, match="actual 13B"):
        audit.specification(djinn_fixture()[0], actual=True)


@pytest.mark.parametrize("change", ["missing_packet", "send_bytes", "send_socket", "read_socket", "missing_header", "not_owning"])
def test_baseline_symmetric_packet_custody_refuses(change):
    report, client, worker, ref, arrays = baseline_fixture()
    def last(trace,name): return max((row for row in trace["events"] if row["name"] == name),key=lambda row:row["start_ns"])
    if change == "missing_packet": last(worker,"worker_wire_send_packet")["name"] = "worker_wire_recv_packet"
    elif change == "send_bytes": last(worker,"worker_socket_sendall")["bytes"] -= 4
    elif change == "send_socket": last(worker,"worker_socket_sendall")["peer_port"] += 1
    elif change == "read_socket": last(client,"client_wire_recv_packet")["peer_port"] += 1
    elif change == "missing_header":
        row = next(row for row in client["events"] if row["name"] == "client_wire_read_into" and row["requested_bytes"] == 4)
        row["requested_bytes"] = row["recv_bytes"] = 3
    else: last(client,"client_wire_recv_packet")["output_owns_storage"] = False
    result = audit.reduce_report(report,client,worker,ref,lambda m:arrays[m["tensor_file"]])
    assert not result["accepted"] and result["numerical_full_output_qualified"]
