"""Independent synthetic whole-history positives; never GPU-performance evidence."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.response_attribution import service_reduce as reader


def fixture():
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.test_reduce import fixture as old_fixture, rewrite
    from OSDI_Evaluation.resubmission_replay.response_attribution.test_reduce import fixture as codec_fixture
    report, reference, old_arrays = old_fixture("djinn", "pilot")
    original = next(ep for ep in report["episodes"] if ep["cut_count"] == 39)
    report["episodes"] = []
    report.update(diagnostic_schema="r9ah-service-report/1", diagnostic_instrumented=True,
        diagnostic_spec=dict(schema="r9ah-service/1", variant="legacy", ag_spec=deepcopy(report["spec"]),
            selected_cuts=[39], warmup_cuts=[39], qualification_capture="/fixture/qualification",
            qualification_manifest_sha256="7"*64, reference_capture=report["spec"]["reference_identity"]["native_capture"],
            reference_manifest_sha256=report["spec"]["reference_identity"]["native_manifest_sha256"]))
    component_sources = codec_fixture()[0]["rounds"][0]["sources"]
    traces = {}
    for role in ("client", "worker"):
        passive = []
        for i, name in enumerate(sorted(reader.STDLIB)):
            passive.append(dict(name=name, target=name, module="asyncio.streams", qualname=name,
                source_file="/fixture/asyncio/streams.py", source_file_sha256="a"*64, first_line=10+i,
                before_descriptor_id=100+i, before_callable_id=100+i, before_code_id=500+i, instrumentation="source_only"))
        services = []
        for i,name in enumerate(("open_connection",) if role == "client" else ("executor_cpu_completed", "server_message")):
            target, module, qualname, suffix = reader.SERVICE[name]
            row = dict(name=name, target=target, module=module, qualname=qualname, source_file="/fixture"+suffix,
                source_file_sha256="a"*64, first_line=10, instrumentation="service_wrapper")
            for field in ("descriptor_id", "callable_id", "code_id"):
                row["before_"+field] = 10000+i; row["installed_"+field] = 11000+i
            services.append(row)
        sources = passive+services+deepcopy(component_sources)
        restored = []
        for source in reversed(services+component_sources):
            row = dict(name=source["name"], target=source["target"], foreign_change=False, exact_original_restored=True)
            for field in ("descriptor_id", "callable_id", "code_id"):
                row.update({"before_"+field:source["before_"+field], "installed_"+field:source["installed_"+field],
                    "observed_exit_"+field:source["installed_"+field], "restored_"+field:source["before_"+field]})
            restored.append(row)
        traces[role] = dict(schema="r9ah-service-trace/1", role=role, events=[], sources=sources, restoration=restored, completed=True)
    def mode(value):
        current = reader.ag.actual_mode(value)
        for key in ("actual_callable", "original_callable"):
            current[key].update(process_object_id=11000, source_file="/fixture/response_attribution/service_tracing.py")
        return current
    arrays = {}
    def add(role, name, start, end, parent=None, **fields):
        row = dict(role=role, name=name, start_ns=start, end_ns=end, _parent=parent, **fields)
        traces[role]["events"].append(row)
        return row
    for index,label in enumerate(("warmup", "case")):
        owner="r9ag-pilot-"+label+"-cut-39"
        ep=rewrite(deepcopy(original),original["owner"],owner)
        start=1000000+index*1000000
        ep.update(owner=owner,warmup=index==0,start_ns=start,close_completed_ns=start+79000,durable_after_close_ns=start+100000)
        ep["mode_before"]["begin_ns"]=start-100;ep["mode_after"]["end_ns"]=start+80000
        mode(ep["mode_before"]);mode(ep["mode_after"])
        for i,call in enumerate(ep["calls"]):
            call.update(start_ns=start+i*10000,end_ns=start+i*10000+9000)
        for ordinal,stage in enumerate(reader.STAGES):
            call=next(c for c in ep["calls"] if c["operation"]==stage)
            t=call["start_ns"]
            meta=ep["outputs"][stage]
            old=original["outputs"][stage]
            meta.update(start_ns=t,cpu_materialized_ns=call["end_ns"],client_response_ns=call["end_ns"],
                evidence_started_ns=start+81000+ordinal*1000,evidence_durable_ns=start+81500+ordinal*1000)
            arrays[meta["tensor_file"]]=old_arrays[old["tensor_file"]].clone()
            frame=65536+1000+ordinal
            sock=dict(connection=index*5+ordinal+1,local_host="127.0.0.1",local_port=20000+ordinal+index*100,
                peer_host="127.0.0.1",peer_port=15991)
            wsock={**sock,"local_port":sock["peer_port"],"peer_port":sock["local_port"]}
            app=add("client","application_execute",t+10,t+8500,owner=owner,stage=stage,ordinal=ordinal)
            add("client","frame_payload_sha256",t+20,t+30,app,bytes=500,chunks=1)
            add("client","client_readexactly",t+100,t+4000,app,requested_bytes=1,bytes=1,**sock)
            add("client","client_readexactly",t+4001,t+4003,app,requested_bytes=8,bytes=8,**sock)
            add("client","client_readexactly",t+4005,t+7300,app,requested_bytes=frame,bytes=frame,**sock)
            add("client","frame_payload_sha256",t+7350,t+7700,app,bytes=frame,chunks=1)
            decode=add("client","deserialize_execute_response",t+7750,t+8250,app,bytes=frame)
            add("client","deserialize_tensor",t+7800,t+8200,decode,bytes=65536)
            server=add("worker","server_message",t+40,t+7500,message_type=6,**wsock)
            add("worker","executor_cpu_completed",t+60,t+2500,server,owner=owner,original_return_completed=True)
            encode=add("worker","serialize_execute_response",t+2600,t+3400,server,bytes=frame)
            add("worker","serialize_tensor",t+2700,t+3000,encode,bytes=65536)
            add("worker","worker_write",t+3900,t+4900,server,bytes=frame+9,write_buffer_before=0,write_buffer_after=frame-100,**wsock)
            add("worker","worker_drain",t+5000,t+7000,server,write_buffer_before=frame-100,write_buffer_after=0,**wsock)
        report["episodes"].append(ep)
    for trace in traces.values():
        for i,row in enumerate(sorted(trace["events"],key=lambda r:r["start_ns"])):
            row["id"]=i+1
        for row in trace["events"]:
            parent=row.pop("_parent");row["parent_id"]=None if parent is None else parent["id"]
        trace["events"].sort(key=lambda r:r["end_ns"])
    report["final"]["worker_resources"]["instrumentation"]=mode(report["final"]["worker_resources"]["actual"])
    report["final"]["closed_state"].update(authoritative_host_members=[],all_owned_unique_host_bytes=0)
    return report,traces["client"],traces["worker"],reference,arrays


class ServiceReaderTests(unittest.TestCase):
    def positive(self):
        args=fixture()
        r,c,w,reference,arrays=args
        result=reader.reduce_report(r,c,w,reference,lambda m:arrays[m["tensor_file"]])
        self.assertTrue(result["accepted"],[row for row in result["checks"] if not row["passed"]])
        return (*args,result)

    def test_full_two_episode_positive_and_nonadditive_timing(self):
        *_,result=self.positive()
        row=result["episodes"][1]["returns"][-1]
        self.assertAlmostEqual(row["application_ms"],.00849)
        self.assertAlmostEqual(row["worker_selected_span_union_ms"],.00624)
        self.assertAlmostEqual(row["client_selected_span_union_ms"],.008047)
        self.assertGreater(row["worker_selected_span_union_ms"]+row["client_selected_span_union_ms"],row["application_ms"])
        self.assertIsNone(row["optional_worker_payload_hash_ms"])
        self.assertFalse(result["capture_custody_qualified"])
        self.assertFalse(result["five_cut_matrix"])
        self.assertFalse(result["statistical_significance"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_final_case_output_geometry_dtype_nonfinite_and_inexact_controls(self):
        r,c,w,ref,arrays,_=self.positive()
        key=r["episodes"][-1]["outputs"]["identity_after"]["tensor_file"]
        for label,value in (("last element",arrays[key]+1),("dtype",arrays[key].half()),
            ("truncated",arrays[key][...,:-1]),("nonfinite",torch.full_like(arrays[key],float("nan")))):
            with self.subTest(control=label):
                changed=dict(arrays);changed[key]=value
                result=reader.reduce_report(r,c,w,ref,lambda m:changed[m["tensor_file"]])
                self.assertFalse(result["accepted"])
                self.assertFalse(next(row["passed"] for row in result["checks"] if row["name"]=="case.identity_after.complete_output"))

    def test_last_return_alignment_controls_fail_for_intended_reason(self):
        r,c,w,ref,arrays,_=self.positive()
        def selected(trace,name,**kwargs):
            rows=[e for e in trace["events"] if e["name"]==name and all(e.get(k)==v for k,v in kwargs.items())]
            return max(rows,key=lambda e:e["start_ns"])
        cases=[
            ("worker wrong owner",lambda c,w:selected(w,"executor_cpu_completed").__setitem__("owner","someone-else"),"owned worker forward"),
            ("executor only issued",lambda c,w:selected(w,"executor_cpu_completed").__setitem__("original_return_completed",False),"complete executor owner"),
            ("socket mismatch",lambda c,w:selected(c,"client_readexactly").__setitem__("peer_port",15990),"socket mismatch"),
            ("tensor byte mismatch",lambda c,w:selected(w,"serialize_tensor").__setitem__("bytes",65532),"codec byte scope"),
            ("outer framing mismatch",lambda c,w:selected(w,"worker_write").__setitem__("bytes",65536),"worker_write"),
            ("response hash wrong bytes",lambda c,w:selected(c,"frame_payload_sha256").__setitem__("bytes",500),"frame_payload_sha256"),
            ("hash chunks",lambda c,w:selected(c,"frame_payload_sha256").__setitem__("chunks",2),"exactly one complete payload"),
            ("ordinal",lambda c,w:selected(c,"application_execute").__setitem__("ordinal",3),"output order differs"),
        ]
        for label,change,reason in cases:
            with self.subTest(control=label):
                cc,ww=deepcopy(c),deepcopy(w);change(cc,ww)
                result=reader.reduce_report(r,cc,ww,ref,lambda m:arrays[m["tensor_file"]])
                self.assertFalse(result["accepted"])
                failure=next(row for row in result["checks"] if row["name"]=="case.identity_after.aligned_response")
                self.assertFalse(failure["passed"]);self.assertIn(reason,failure["detail"])

    def test_trace_custody_exception_missing_parent_and_restoration_controls(self):
        r,c,w,ref,arrays,_=self.positive()
        cases=[
            ("missing last event",lambda t:t["events"].pop(),"sequence missing"),
            ("error",lambda t:t["events"][-1].__setitem__("error","RuntimeError"),"exception"),
            ("restoration",lambda t:t["restoration"][-1].__setitem__("restored_callable_id",9),"identity changed"),
            ("foreign callable",lambda t:t["restoration"][-1].__setitem__("foreign_change",True),"foreign mutation"),
            ("unknown parent",lambda t:t["events"][0].__setitem__("parent_id",999),"parent absent"),
            ("wrong original",lambda t:next(x for x in t["sources"] if x["name"]=="server_message").__setitem__("module","other"),"original service callable"),
            ("missing stdlib",lambda t:t["sources"].pop(0),"stdlib provenance"),
        ]
        for label,change,reason in cases:
            with self.subTest(control=label):
                ww=deepcopy(w);change(ww)
                result=reader.reduce_report(r,c,ww,ref,lambda m:arrays[m["tensor_file"]])
                self.assertFalse(result["accepted"])
                failure=next(row for row in result["checks"] if row["name"]=="trace_and_original_restoration")
                self.assertFalse(failure["passed"]);self.assertIn(reason,failure["detail"])

    def test_complete_history_mode_close_and_resource_controls(self):
        r,c,w,ref,arrays,_=self.positive()
        cases=[
            ("missing final case",lambda x:x["episodes"].pop(),"scope_and_history","one warmup"),
            ("missing final output",lambda x:x["episodes"][-1]["outputs"].pop("identity_after"),"case.episode_clocks_resources_modes","five-output"),
            ("wrong closed owner",lambda x:x["episodes"][-1]["calls"][-1]["receipt"].__setitem__("session_id","wrong"),"case.episode_clocks_resources_modes","owned close"),
            ("source bypass",lambda x:reader.ag.actual_mode(x["episodes"][-1]["mode_after"])["actual_callable"].__setitem__("process_object_id",11),"case.episode_clocks_resources_modes","selected original"),
            ("durability overlaps",lambda x:x["episodes"][-1]["outputs"]["identity_after"].__setitem__("evidence_started_ns",1),"case.identity_after.complete_output","persistence occurs"),
            ("host cap",lambda x:x["episodes"][-1]["resources"]["after_close"].__setitem__("peak_rss_bytes",5*1024**3),"case.episode_clocks_resources_modes","host"),
            ("host backing counter",lambda x:x["final"]["closed_state"].__setitem__("all_owned_unique_host_bytes",64),"global_closed_resources","closed public"),
        ]
        for label,change,name,reason in cases:
            with self.subTest(control=label):
                rr=deepcopy(r);change(rr)
                result=reader.reduce_report(rr,c,w,ref,lambda m:arrays[m["tensor_file"]])
                self.assertFalse(result["accepted"])
                failure=next(row for row in result["checks"] if row["name"]==name)
                self.assertFalse(failure["passed"]);self.assertIn(reason,failure["detail"])

    def test_unions_do_not_double_count_nested_or_overlapping_spans(self):
        rows=[dict(start_ns=1,end_ns=11),dict(start_ns=3,end_ns=5),dict(start_ns=9,end_ns=20),dict(start_ns=30,end_ns=35)]
        self.assertEqual(reader.span_union(rows),24)
        self.assertEqual(reader.span_union([]),0)

    def test_small_raw_fixture_cannot_pass_actual_gate(self):
        r,*_=self.positive()
        with self.assertRaisesRegex(ValueError,"actual complete 13B"):
            reader.specification(r,actual=True)

    def test_selected_sealed_file_checks_size_content_and_path(self):
        from OSDI_Evaluation.resubmission_continuation.evidence import seal
        with tempfile.TemporaryDirectory(prefix="r9ah_service_reader_") as directory:
            root=Path(directory);(root/"input.bin").write_bytes(b"complete-value")
            seal(root);manifest=reader.component.read_json(root/"manifest.json")
            self.assertEqual(reader.sealed_file(root,manifest,"input.bin").read_bytes(),b"complete-value")
            (root/"input.bin").write_bytes(b"complete-wrong")
            with self.assertRaisesRegex(ValueError,"sealed selected evidence"):
                reader.sealed_file(root,manifest,"input.bin")
            with self.assertRaisesRegex(ValueError,"escaping"):
                reader.sealed_file(root,manifest,"../input.bin")

    def test_guard_relative_arguments_resolve_against_recorded_invocation_root(self):
        with tempfile.TemporaryDirectory(prefix="r9ah_service_guard_") as directory:
            root=Path(directory);out=root/"capture"
            diag={"selected_cuts":[39],"variant":"legacy"}
            (root/"spec.json").write_text(json.dumps(diag))
            tail=["--spec","spec.json","--out","capture","--i-have-gpu-approval"]
            source={"root":str(root),"environment":{"python_executable":"/usr/bin/python3.11"},
                "invocation":["/fixture/service_run.py",*tail]}
            status={"command":["/usr/bin/python3.11","-B","-m",reader.MODULE,*tail],"exclusive_host":True,
                "returncode":0,"failure":None,"final_gpu_census":[],"elapsed_s":2.0}
            census=[{"elapsed_s":1.0,"foreign":[],"processes":[{"pid":42}]}]
            path=root/"guard.status.json";cp=root/"guard.census.jsonl"
            report={"diagnostic_spec":diag,"spec":{"launch":{"deadline_s":30}}}
            def save():
                path.write_text(json.dumps(status));cp.write_text("\n".join(json.dumps(v) for v in census)+"\n")
            save()
            self.assertEqual(reader.guard_custody(path,out,report,source,{"capture":str(out)},42)["samples"],1)
            for name,change,reason in (
                ("wrong target",lambda:status["command"].__setitem__(7,"wrong"),"selected service diagnostic"),
                ("foreign GPU",lambda:census[0]["foreign"].append({"pid":99}),"contamination"),
                ("worker absent",lambda:census[0].__setitem__("processes",[]),"missing worker")):
                with self.subTest(control=name):
                    previous_status,previous_census=deepcopy(status),deepcopy(census)
                    change();save()
                    with self.assertRaisesRegex(ValueError,reason):
                        reader.guard_custody(path,out,report,source,{"capture":str(out)},42)
                    status,census=previous_status,previous_census
            (root/"spec.json").write_text(json.dumps({**diag,"variant":"single_join"}));save()
            with self.assertRaisesRegex(ValueError,"prospective diagnostic specification"):
                reader.guard_custody(path,out,report,source,{"capture":str(out)},42)


if __name__ == "__main__":
    unittest.main()
