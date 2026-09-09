"""CPU-only independent acceptance controls; synthetic data are not GPU evidence."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import reduce as audit


def rewrite(value, old, new):
    if isinstance(value, dict): return {key: rewrite(item, old, new) for key, item in value.items()}
    if isinstance(value, list): return [rewrite(item, old, new) for item in value]
    if isinstance(value, str): return value.replace(old, new)
    return value


def observation(arm, mode, count, owner=None):
    module = "djinn.server.hybrid_executor" if arm == "djinn" else "OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.retained"
    path = "/fixture/djinn/server/hybrid_executor.py" if arm == "djinn" else "/fixture/retained.py"
    original = dict(module=module, qualname="HybridExecutor.execute_with_lazy_outputs" if arm == "djinn" else "Service._execute_timing",
        process_object_id=100, first_line=10, source_file=path, source_sha256="a"*64)
    wrapper = dict(module="qualification_fixture", qualname="qualified", process_object_id=200,
        first_line=30, source_file="/fixture/qualification.py", source_sha256="b"*64)
    return dict(requested_mode=mode, method_is_original=mode=="timing", method_is_qualification=mode=="qualification",
        actual_callable=deepcopy(original if mode=="timing" else wrapper), original_callable=original,
        qualification_callable=wrapper, active_qualification_calls=0, active_diagnostic_hooks=0,
        qualification_event_count=count, open_episode=None if owner is None else {"owner":owner})


def fixture(arm="djinn", mode="qualify"):
    # This older fixture belongs to the independent reader, not either producer.
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.test_reduce import fixture as state_fixture, memory
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.protocol import make_spec
    old_native, old_public, _ = state_fixture(full=True)
    base = deepcopy(old_native["scope"])
    if mode == "pilot":
        base["launch"]["execution_profile"] = base["resources"]["execution_profile"] = "exclusive_functional"
    reference = dict(native_capture="/fixture/native", native_manifest_sha256="1"*64,
        base_scope_sha256=audit.fingerprint(base), audit_capture="/fixture/audit", audit_manifest_sha256="2"*64)
    spec = make_spec(base, reference, mode=mode)
    geom = audit.scope_geometry(spec)
    cpu_memory = {**memory(), "cuda_initialized":False}
    gpu_memory = memory()
    identity = torch.arange(16384,dtype=torch.float32).reshape(1,128,128)/65536
    donor = identity.clone(); donor[:,-1,:] += 1
    arrays, events, episodes, controls = {}, [], [], []
    def references(cut, stage):
        return identity if stage.startswith("native_identity") else donor
    def meta(owner, stage, start, end, saved, handle=None):
        name = owner+"_"+stage+".pt"
        arrays[name] = (donor if stage in {"donor", "donor_capture"} else identity).clone()
        metrics = {"session_id":owner}
        if handle is not None: metrics["continuation"]={"handle":handle}
        return dict(tensor_file=name, sha256="c"*64, file_bytes=65536+100, shape=[1,128,128], dtype="torch.float32",
            bytes=65536, owner=owner, stage=stage, start_ns=start, cpu_materialized_ns=end, client_response_ns=end,
            evidence_started_ns=saved, evidence_durable_ns=saved+2, metrics=metrics)
    def event(owner, request, cut, begin, *, full=False, failed=None):
        first = 0 if full or arm=="recompute" else cut
        row = dict(index=len(events),owner=owner,request=request,mode="qualification",start_ns=begin,end_ns=begin+2,
            success=failed is None,output_produced=failed is None,
            visits=[] if failed else [f"block:{i}" for i in range(first,40)]+["final_norm","lm_head"],
            forward_contexts=[] if failed else [dict(block=i,use_cache=False,grad_enabled=False,inference_mode=False,
                stream=7,hidden_shape=[1,128,32]) for i in range(first,40)])
        if failed: row.update(exception_type="ValueError",error=failed)
        events.append(row)
        return row
    def closed(owner, *, positive=True):
        if arm=="djinn":
            row = rewrite(deepcopy(old_public["rows"][0]["states"]["closed"]), old_public["rows"][0]["owner"],owner)
            row.update(owner=owner,unique_device_storage_bytes=0,unique_host_storage_bytes=0)
            return row
        return dict(owner=owner, records=[],members=[],authoritative_host_members=[],current_storage=[],authoritative_host_storage=[],
            all_owned_storage=[],immutable_host_images=0,parked_handles=[],observed_owned_tensor_refs=21 if positive else 0,
            live_owned_tensor_refs=0,observed_device_tensor_refs=14 if positive else 0,live_device_tensor_refs=0,
            observed_output_refs=10 if positive else 0,live_output_refs=0)
    def recipe(owner, cut, *, empty=False):
        row = closed(owner)
        row.update(representation="CPU_input_recipes_only_no_activation_or_output_cache",
            current_device_bytes=0,current_host_bytes=0,all_owned_device_bytes=0,all_owned_host_bytes=0,authoritative_host_bytes=0,
            records=[] if empty else [dict(owner=owner,cut=cut-1,role=role,handle="recipe-"+role,model_identity=audit.fingerprint(base["model"]))
                for role in ("recipient","donor")],
            recipe=dict(recipe_entries=0 if empty else 2,checkpoints=0 if empty else 2,activation_cache_entries=0,
                output_cache_entries=0,host_bytes=0,device_bytes=0,
                accounting_scope="no_activation_tensor_storage; fixed_CPU_input_recipe_metadata_not_tensor_bytes"))
        return row
    for serial,(cut,warmup,owner) in enumerate(audit.expected_episodes(spec)):
        start = 1000000+serial*100000
        index = list(audit.CUTS).index(cut)
        old = deepcopy(old_public["rows"][index] if arm=="djinn" else old_native["rows"][index])
        old = rewrite(old, old["owner"], owner)
        handles = old["handles"] if arm=="djinn" else {role:old["handles"]["retained_"+role] for role in ("recipient","donor")}
        if arm=="recompute": handles={role:"recipe-"+role for role in ("recipient","donor")}
        ep = dict(cut_count=cut,owner=owner,warmup=warmup,start_ns=start,close_completed_ns=start+78,
            calls=[],outputs={},states={},resources={key:deepcopy(cpu_memory) for key in ("before","after_close","after_evidence")},
            handles=handles,durable_after_close_ns=start+200,completed=True)
        ep["resources"].update(retained_output_count=5,retained_output_tensor_bytes=5*65536)
        before=len(events)
        for i,op in enumerate(audit.OPERATIONS):
            call=dict(operation=op,owner=owner,start_ns=start+i*10,end_ns=start+i*10+8)
            if op in {"park","restore","close"}:
                call["receipt"]={"status":"success","session_id":owner}
                if arm=="recompute" and op in {"park","restore"}:
                    call["receipt"]["state"]={"no_op":True,"reason":"CPU input recipe owns no device activation"}
            ep["calls"].append(call)
            if op in audit.STAGES:
                ep["outputs"][op]=meta(owner,op,call["start_ns"],call["end_ns"],start+100+i*3,
                    handles["donor" if op=="donor_capture" else "recipient"] if op in {"capture","donor_capture"} else None)
                if mode=="qualify":event(owner,audit.request_for_stage(ep,op,arm),cut,call["start_ns"]+2,full=op in {"capture","donor_capture"})
        if mode=="qualify":
            if arm=="djinn":
                ep["states"]=old["states"]
                ep["states"]["closed"].update(unique_host_storage_bytes=0,unique_device_storage_bytes=0)
            elif arm=="retained":
                ep["states"]=old["states"]["retained"]
                ep["states"]["parked"]["qualification_parking"]=old["parking"]
                ep["states"]["closed"]=closed(owner)
            else:ep["states"]={phase:recipe(owner,cut,empty=phase=="closed") for phase in (*audit.STAGES[:0],"captured","parked","restored","identity","donor","identity_after","closed")}
            ep["mode_before"]={"actual":observation(arm,"qualification",before)}
            ep["mode_after"]={"actual":observation(arm,"qualification",len(events))}
        else:
            ep["mode_before"]={"begin_ns":start-5,"begin_actual":observation(arm,"timing",0,owner)}
            ep["mode_after"]={"end_ns":start+80,"end_actual":observation(arm,"timing",0,owner)}
        episodes.append(ep)
    if mode=="qualify":
        for serial,cut in enumerate(audit.CUTS):
            owner=f"r9ag-qualify-control-cut-{cut:02d}";t=3000000+serial*10000
            handle={"schema":"recipient-continuation/1","id":owner+"-handle"} if arm=="djinn" else owner+"-handle"
            request={"op":"capture","cut":cut-1,"role":"recipient"}
            output=meta(owner,"capture",t,t+8,t+10,handle)
            value=dict(cut_count=cut,owner=owner,handle=handle,positive_capture=dict(request=request,metrics=output["metrics"],output=output),controls=[])
            event(owner,{"schema":"recipient-continuation/1",**request} if arm=="djinn" else request,cut,t+2,full=True)
            for i,name in enumerate(("foreign_owner","missing_backing","stale_handle")):
                begin=t+20+i*20;target=owner+"-foreign" if i==0 else owner
                req=dict(op="resume",handle=handle,update="identity")
                reason="foreign checkpoint" if i==0 else ("missing owned-state-id" if arm=="djinn" else "hidden" if arm=="retained" else "missing input recipe") if i==1 else ("missing/released checkpoint" if arm=="djinn" else "missing checkpoint" if arm=="retained" else "missing input recipe")
                before=len(events);ev=event(target,{"schema":"recipient-continuation/1",**req} if arm=="djinn" else req,cut,begin+2,failed=reason)
                value["controls"].append(dict(name=name,owner=owner,requested_owner=target,handle=handle,request=req,
                    start_ns=begin,end_ns=begin+8,before_event_count=before,after_event_count=before+1,
                    output_produced=False,exception_type="RuntimeError",error=reason,worker_events=[ev]))
            value["fault"]={"owner":owner,"handle":handle,"released":True,"state_id":"owned-state-id"}
            primary=next(ep for ep in episodes if ep["cut_count"]==cut)
            if arm=="recompute":
                captured=recipe(owner,cut)
                captured["records"]=captured["records"][:1]
                captured["records"][0]["handle"]=handle
                captured["recipe"]["recipe_entries"]=captured["recipe"]["checkpoints"]=1
            else:
                captured=rewrite(deepcopy(primary["states"]["captured"]),primary["owner"],owner)
                captured["records"]=[r for r in captured["records"] if r["role"]=="recipient"]
                captured["records"][0]["handle"]=handle["id"] if arm=="djinn" else handle
                captured["members"]=[r for r in captured["members"] if r["role"]=="recipient"]
            value["captured_state"]=captured
            for key,target in (("foreign_close",owner+"-foreign"),("close",owner),("stale_close",owner)):
                value[key]={"status":"success","session_id":target}
            value["closed_state"]=recipe(owner,cut,empty=True) if arm=="recompute" else closed(owner)
            controls.append(value)
    final_actual=observation(arm,"qualification" if mode=="qualify" else "timing",len(events))
    resources={"resources":gpu_memory,"actual":final_actual,"active_state_entries":0,"live_output_refs":0}
    final_closed=closed("no-owner",positive=False)
    if arm=="djinn":
        final_closed["store_stats"]={key:0 for key in ("entries","sessions","resident_states","parked_states","resident_bytes","parked_bytes","pinned_parked_bytes","host_reserved_bytes")}
        final_closed["store_stats"]["host_capacity_bytes"]=base["resources"]["host_state_capacity_bytes"]
    final=dict(client_before_disconnect=deepcopy(cpu_memory),client_after_disconnect=deepcopy(cpu_memory),worker_resources=resources,
        closed_state=final_closed,events={"events":events,"event_count":len(events)},stop={"stopped":True,"active_state_entries":0,"live_output_refs":0})
    if arm=="djinn":
        setup={"client_visible_gpus":0,"client_cuda_initialized":False,"resources":deepcopy(cpu_memory),
            "transport":"normal_Djinn_TCP_complete_CPU_tensor", "client_model":deepcopy(old_public["client_model"]),
            "registered":deepcopy(old_public["registered"]),"registration":deepcopy(old_public["registration"])}
    else:
        setup=dict(client_visible_gpus=0,client_cuda_initialized=False,resources=deepcopy(cpu_memory),
            connection_tcp_nodelay=1,
            worker=dict(scope_sha256=audit.fingerprint(spec),arm=arm,djinn_imported=False,address=["127.0.0.1",15994],
                listener_tcp_nodelay=1,
                output_transport="TCP_complete_raw_FP32_bytes_no_shared_memory_tensor_reducer",resources=gpu_memory,
                observed_model=old_native["setup"]["observed_model"],environment=dict(torch="2.8.0+cu128",transformers="4.44.2",cuda_initialized=True),
                policy="qualified_immutable_retained_context" if arm=="retained" else "donor_input_equivalent_full_recompute"))
    report=dict(schema="r9ag-client-report/1",scope_sha256=audit.fingerprint(spec),spec=spec,arm=arm,setup=setup,
        qualification={"controls":controls},episodes=episodes,final=final,completed=True)
    return report,references,arrays


class FullArmTests(unittest.TestCase):
    def check_positive(self,arm="djinn",mode="qualify"):
        report,reference,arrays=fixture(arm,mode)
        result=audit.reduce_report(report,reference,lambda meta:arrays[meta["tensor_file"]])
        self.assertTrue(result["accepted"],[v for v in result["checks"] if not v["passed"]])
        return report,reference,arrays,result

    def test_every_arm_complete_five_cut_and_pilot_warmup_positive(self):
        for arm in audit.ARMS:
            for mode in ("qualify","pilot"):
                with self.subTest(arm=arm,mode=mode):
                    report,_,_,result=self.check_positive(arm,mode)
                    self.assertEqual(len(report["episodes"]),5 if mode=="qualify" else 6)
                    self.assertEqual(len(report["final"]["events"]["events"]),45 if mode=="qualify" else 0)
                    self.assertFalse(result["capture_custody_qualified"])
                    self.assertFalse(result["comparative_pilot_qualified"])

    def test_last_cut_mutations_fail_the_intended_gate_after_positive(self):
        report,reference,arrays,_=self.check_positive()
        cases=(
            ("missing last episode",lambda r,a:r["episodes"].pop(),"complete_episode_history"),
            ("last output absent",lambda r,a:r["episodes"][-1]["outputs"].pop("identity_after"),"case.cut-39.output.identity_after"),
            ("last full output wrong",lambda r,a:a.__setitem__(r["episodes"][-1]["outputs"]["identity_after"]["tensor_file"],torch.zeros(1,128,128)),"case.cut-39.output.identity_after"),
            ("last head omitted",lambda r,a:r["final"]["events"]["events"][24]["visits"].pop(),"case.cut-39.actual_execution"),
            ("last suffix off by one",lambda r,a:r["final"]["events"]["events"][24]["visits"].insert(0,"block:38"),"case.cut-39.actual_execution"),
            ("nonfinite final output",lambda r,a:a.__setitem__(r["episodes"][-1]["outputs"]["identity_after"]["tensor_file"],torch.full((1,128,128),float("nan"))),"case.cut-39.output.identity_after"),
            ("premature output evidence",lambda r,a:r["episodes"][-1]["outputs"]["identity_after"].__setitem__("evidence_started_ns",1),"case.cut-39.output.identity_after"),
            ("wrong final close",lambda r,a:r["episodes"][-1]["calls"][-1]["receipt"].__setitem__("session_id","other"),"case.cut-39.identity"),
            ("physical GPU ref survives",lambda r,a:r["episodes"][-1]["states"]["parked"]["initial_device_tensor_refs"].__setitem__("surviving_count",1),"case.cut-39.physical_state_and_cleanup"),
            ("final control lost",lambda r,a:r["qualification"]["controls"].pop(),"complete_control_history"),
            ("foreign control succeeds",lambda r,a:r["qualification"]["controls"][-1]["controls"][0].__setitem__("output_produced",True),"control.cut-39"),
            ("memory cap exceeded",lambda r,a:r["episodes"][-1]["resources"]["after_close"].__setitem__("peak_rss_bytes",3*1024**3),"case.cut-39.client_resources"),
            ("client initializes CUDA",lambda r,a:r["episodes"][-1]["resources"]["after_close"].__setitem__("cuda_initialized",True),"case.cut-39.client_resources"),
        )
        for name,mutate,key in cases:
            with self.subTest(name=name):
                changed,data=deepcopy(report),dict(arrays);mutate(changed,data)
                result=audit.reduce_report(changed,reference,lambda meta:data[meta["tensor_file"]])
                self.assertFalse(result["accepted"])
                self.assertFalse(next(v["passed"] for v in result["checks"] if v["name"]==key))

    def test_primary_closed_host_and_device_byte_counters_are_consistent(self):
        report,reference,arrays,_=self.check_positive("djinn","qualify")
        for key in ("unique_host_storage_bytes","unique_device_storage_bytes"):
            with self.subTest(counter=key):
                changed=deepcopy(report)
                changed["episodes"][-1]["states"]["closed"][key]=1
                result=audit.reduce_report(changed,reference,lambda meta:arrays[meta["tensor_file"]])
                self.assertFalse(result["accepted"])
                failure=next(v for v in result["checks"] if v["name"]=="case.cut-39.physical_state_and_cleanup")
                self.assertFalse(failure["passed"])
                self.assertIn("closed public owner retains resources",failure["detail"])

    def test_timing_diagnostic_and_restoration_clock_mutations(self):
        report,reference,arrays,_=self.check_positive("retained","pilot")
        cases=(
            (lambda r:r["episodes"][-1]["mode_after"]["end_actual"].__setitem__("qualification_event_count",1),"case.cut-39.mode"),
            (lambda r:r["episodes"][-1]["states"].__setitem__("parked",{}),"case.cut-39.no_intrusive_state_observer"),
            (lambda r:r["episodes"][-1]["calls"][3].__setitem__("start_ns",r["episodes"][-1]["calls"][4]["end_ns"]),"case.cut-39.clocks"),
            (lambda r:r["episodes"][-1]["mode_before"]["begin_actual"].__setitem__("method_is_original",False),"case.cut-39.mode"),
            (lambda r:r["episodes"][-1]["resources"].__setitem__("retained_output_count",1),"case.cut-39.client_resources"),
        )
        for mutation,key in cases:
            with self.subTest(key=key):
                changed=deepcopy(report);mutation(changed)
                result=audit.reduce_report(changed,reference,lambda meta:arrays[meta["tensor_file"]])
                self.assertFalse(result["accepted"])
                self.assertFalse(next(v["passed"] for v in result["checks"] if v["name"]==key))

    def test_default_stream_zero_is_valid_but_missing_stream_is_not(self):
        report,reference,arrays,_=self.check_positive("retained")
        for event in report["final"]["events"]["events"]:
            for context in event["forward_contexts"]:context["stream"]=0
        result=audit.reduce_report(report,reference,lambda meta:arrays[meta["tensor_file"]])
        self.assertTrue(result["accepted"],[v for v in result["checks"] if not v["passed"]])
        report["final"]["events"]["events"][24]["forward_contexts"][0]["stream"]=None
        result=audit.reduce_report(report,reference,lambda meta:arrays[meta["tensor_file"]])
        self.assertFalse(result["accepted"])
        self.assertFalse(next(v["passed"] for v in result["checks"] if v["name"]=="case.cut-39.actual_execution"))


class NumericalPrimitivesTests(unittest.TestCase):
    def setUp(self):
        self.shape = [1, 7, 11]
        self.identity = torch.arange(77, dtype=torch.float32).reshape(self.shape) / 16
        self.donor = self.identity.clone()
        self.donor[:, -1, :] += 2
        self.outputs = {
            "native_identity_1": self.identity.clone(),
            "native_identity_2": self.identity.clone(),
            "native_donor_capture": self.donor.clone(),
            "native_donor_1": self.donor.clone(),
            "native_donor_2": self.donor.clone(),
        }

    def qualified(self, outputs=None):
        values = self.outputs if outputs is None else outputs
        return audit.native_references(lambda cut, stage: values[stage], 39, self.shape)

    def test_complete_stage_oracles_and_fixture_specific_recompute_shortcut(self):
        refs = self.qualified()
        for stage in audit.STAGES:
            value = self.donor if stage in {"donor", "donor_capture"} else self.identity
            audit.compare_output(value.clone(), stage, refs, self.shape)
        self.assertFalse(torch.cuda.is_initialized())

    def test_native_repetition_effect_and_shortcut_have_independent_gates(self):
        self.qualified()
        cases = (
            ("native_identity_2", self.identity + 1, "repetitions differ"),
            ("native_donor_2", self.donor + 1, "repetitions differ"),
            ("native_donor_capture", self.donor + 1, "shortcut differs"),
        )
        for name, value, message in cases:
            with self.subTest(name=name):
                changed = dict(self.outputs)
                changed[name] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.qualified(changed)
        changed = {key: self.identity.clone() for key in self.outputs}
        with self.assertRaisesRegex(ValueError, "no observed effect"):
            self.qualified(changed)

    def test_every_output_requires_complete_finite_fp32_cpu_contents(self):
        refs = self.qualified()
        nan, inf = self.identity.clone(), self.identity.clone()
        nan[0, 0, 0], inf[0, 0, 0] = float("nan"), float("inf")
        cases = (
            (self.identity.half(), "complete finite"),
            (self.identity[:, -1:, :], "complete finite"),
            (torch.empty(0), "complete finite"),
            (self.identity.flatten(), "complete finite"),
            (nan, "complete finite"),
            (inf, "complete finite"),
            (self.identity + 1, "stage oracle"),
            (self.donor, "stage oracle"),
        )
        for value, message in cases:
            with self.subTest(shape=list(value.shape), dtype=str(value.dtype), message=message):
                with self.assertRaisesRegex(ValueError, message):
                    audit.compare_output(value, "identity_after", refs, self.shape)

    def test_clock_cannot_accept_boolean_zero_missing_or_reversed_measurements(self):
        self.assertEqual(audit.ordered_interval(10, 20, name="response"), 10)
        for start, end in ((True, 20), (10, True), (None, 20), (0, 20), (10, 10), (20, 10), (10, float("inf"))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                audit.ordered_interval(start, end, name="response")


class SavedCustodyTests(unittest.TestCase):
    """Real temporary seals/files; synthetic reports are never GPU evidence."""
    def saved_fixture(self, directory):
        from OSDI_Evaluation.resubmission_continuation.evidence import seal,digest
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.test_reduce import fixture as af_fixture
        root=Path(directory);capture=root/"capture";native=root/"native";refaudit=root/"reference_audit"
        for value in (capture,native,refaudit):value.mkdir()
        def write(path,value):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value,allow_nan=False))
        report,reference,arrays=fixture("retained")
        old,_,_=af_fixture(full=True)
        for row in old["rows"]:
            for stage in audit.REFERENCE_STAGES:
                name=f"cut{row['cut_count']}_{stage}.pt"
                torch.save(reference(row["cut_count"],stage),native/name)
                row["outputs"][stage]["tensor_file"]=name
        write(native/"result.json",old);seal(native)
        basehash=audit.fingerprint(old["scope"])
        write(refaudit/"reduction.json",dict(accepted=True,full_matrix_qualified=True,capture_custody_qualified=True))
        write(refaudit/"summary.json",dict(native_manifest_sha256=digest(native/"manifest.json"),scope_sha256=basehash))
        seal(refaudit)
        spec=report["spec"]
        spec["reference_identity"].update(native_capture=str(native),native_manifest_sha256=digest(native/"manifest.json"),
            base_scope_sha256=basehash,audit_capture=str(refaudit),audit_manifest_sha256=digest(refaudit/"manifest.json"))
        report["scope_sha256"]=audit.fingerprint(spec)
        report["setup"]["worker"]["scope_sha256"]=audit.fingerprint(spec)
        source_root=root/"source";scope_path=source_root/"selected_spec.json"
        paths=prior.required_sources()|{"executed_source/OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/"+name
            for name in ("client.py","run.py","protocol.py","support.py","wire.py","djinn_arm.py","retained.py","reduce.py","shared_guard.py")}
        paths|={"executed_source/selected_spec.json","executed_source/retained.py","executed_source/qualification.py"}
        sources=[]
        for name in sorted(paths):
            copied=capture/name;copied.parent.mkdir(parents=True,exist_ok=True)
            data=json.dumps(spec).encode() if name.endswith("selected_spec.json") else b"# synthetic source fixture, not executed GPU code\n"
            copied.write_bytes(data)
            sources.append(dict(file=name,original=str(source_root/name.removeprefix("executed_source/")),bytes=len(data),sha256=digest(copied)))
        lookup={v["original"]:v["sha256"] for v in sources}
        def relocate(value):
            if isinstance(value,dict):
                if "source_file" in value:
                    value["source_file"]=str(source_root/Path(value["source_file"]).name)
                    value["source_sha256"]=lookup[value["source_file"]]
                for v in value.values():relocate(v)
            elif isinstance(value,list):
                for v in value:relocate(v)
        relocate(report)
        invocation=[str(source_root/"OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/run.py"),
            "--spec",str(scope_path),"--out",str(capture),"--arm","retained","--i-have-gpu-approval"]
        source=dict(schema="r9af-source/1",root=str(source_root),head=None,origin={"synthetic_test":True},
            invocation=invocation,files=sources,environment=dict(python_executable="/usr/bin/python3.11",torch="2.8.0+cu128",
                transformers="4.44.2",cuda_initialized=False))
        receipt=dict(schema="r9ag-acquisition-validation/1",scope_sha256=audit.fingerprint(spec),capture=str(capture),
            nonce="f"*64,parent_pid=700,checkpoint_manifest_sha256=audit.fingerprint(spec["base_scope"]["checkpoint_manifest"]),
            files={name:dict(path=str(root/"checkpoint"/name),device=1,inode=i+1,size=row["size"],mtime_ns=1,ctime_ns=1)
                for i,(name,row) in enumerate(spec["base_scope"]["checkpoint_manifest"].items())})
        ready=deepcopy(report["setup"]["worker"])
        ready.update(receipt_sha256=audit.fingerprint(receipt),worker_pid=701)
        report["setup"]["worker"]=deepcopy(ready)
        worker=dict(worker_pid=701,arm="retained",events=report["final"]["events"]["events"],
            actual=report["final"]["worker_resources"]["actual"],resources=report["final"]["worker_resources"]["resources"],
            active_state_entries=0,live_output_refs=0,connection_tcp_nodelay=1,episodes=[])
        for ep in report["episodes"]:
            for meta in ep["outputs"].values():
                path=capture/meta["tensor_file"];torch.save(arrays[meta["tensor_file"]],path)
                meta.update(file_bytes=path.stat().st_size,sha256=digest(path))
        for control in report["qualification"]["controls"]:
            meta=control["positive_capture"]["output"];path=capture/meta["tensor_file"]
            torch.save(arrays[meta["tensor_file"]],path);meta.update(file_bytes=path.stat().st_size,sha256=digest(path))
        values={"report.json":report,"scope.json":spec,"source_manifest.json":source,"validation_receipt.json":receipt,
            "ready.json":ready,"worker_result.json":worker,"source_boundary.json":dict(unchanged=True,rows=[
                dict(original=v["original"],expected=v["sha256"],actual=v["sha256"]) for v in sources]),
            "checkpoint_boundary.json":{"unchanged":True},"summary.json":dict(acquisition_completed=True,completed=True,failure=None,
                client_returncode=0,worker_returncode=0,source_unchanged=True,checkpoint_unchanged=True),
            "capture_bytes.json":dict(within_limit=True,limit_bytes=spec["base_scope"]["resources"]["evidence_limit_bytes"],observed_before_manifest_bytes=3000000)}
        for name,value in values.items():write(capture/name,value)
        seal(capture)
        gpu=dict(uuid="GPU-synthetic-test",free_bytes=12*1024**3,processes=[])
        status=dict(schema="r9ag-shared-functional-guard/1",scope_sha256=audit.fingerprint(spec),returncode=0,failure=None,
            elapsed_s=5,command=["/usr/bin/python3.11","-B","-m","OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run",*invocation[1:]],
            execution_profile="shared_functional",performance_comparison=False,peer_termination_attempts=0,final_own=[],
            group_cleanup=dict(cleanup_complete=True,active_remaining=[]),own_limit_bytes=spec["base_scope"]["resources"]["device_limit_bytes"],
            headroom_bytes=spec["base_scope"]["resources"]["device_headroom_bytes"],initial=gpu,final=gpu)
        process=dict(pid=701,memory_bytes=64*1024**2)
        census=[dict(**{**gpu,"processes":[process]},elapsed_s=1,own=[process],peers=[],own_gpu_bytes=process["memory_bytes"])]
        guard=root/"guard.status.json";write(guard,status)
        guard.with_name("guard.census.jsonl").write_text("\n".join(map(json.dumps,census))+"\n")
        return capture,guard,report,source,receipt,status,census,write

    def test_complete_saved_reader_real_tensor_files_seals_sources_and_guard(self):
        with tempfile.TemporaryDirectory(prefix="r9ag_reader_") as directory:
            capture,guard,*_=self.saved_fixture(directory)
            result=audit.evaluate(capture,guard=guard)
            self.assertTrue(result["accepted"],[v for v in result["checks"] if not v["passed"]])
            self.assertTrue(result["capture_custody_qualified"])
            self.assertFalse(result["actual13b_qualified"])
            self.assertFalse(torch.cuda.is_initialized())

    def test_guard_mutations_fail_after_real_positive_without_resealing_capture(self):
        with tempfile.TemporaryDirectory(prefix="r9ag_guard_") as directory:
            capture,guard,report,source,receipt,status,census,write=self.saved_fixture(directory)
            audit.guard_custody(guard,report["spec"],"retained",source,receipt,701)
            cases=(
                ("wrong driver",lambda s,c:s["command"].__setitem__(3,"unrelated.module"),"guard did not execute"),
                ("missing actor",lambda s,c:c[0]["own"][0].__setitem__("pid",999),"actual worker PID"),
                ("headroom",lambda s,c:c[0].__setitem__("free_bytes",1),"shared memory"),
                ("cleanup",lambda s,c:s["group_cleanup"].__setitem__("active_remaining",[701]),"ownership/cleanup"),
                ("wrong scope",lambda s,c:s.__setitem__("scope_sha256","0"*64),"ownership/cleanup"),
                ("unpartitioned process",lambda s,c:c[0]["processes"].append(dict(pid=800,memory_bytes=1)),"omits/duplicates"),
            )
            for name,mutation,reason in cases:
                with self.subTest(name=name):
                    changed,rows=deepcopy(status),deepcopy(census);mutation(changed,rows)
                    write(guard,changed);guard.with_name("guard.census.jsonl").write_text("\n".join(map(json.dumps,rows))+"\n")
                    with self.assertRaisesRegex(ValueError,reason):audit.guard_custody(guard,report["spec"],"retained",source,receipt,701)

    def test_source_and_worker_mutations_preserve_intended_failures(self):
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as prior
        with tempfile.TemporaryDirectory(prefix="r9ag_source_") as directory:
            capture,guard,report,source,receipt,_,_,write=self.saved_fixture(directory)
            audit.source_custody(capture,report)
            audit.saved_worker_custody(capture,report,source,receipt)
            original_read=prior.read_json
            def changed_file(name,change):
                def read(path):
                    value=original_read(path)
                    if Path(path).name==name:change(value)
                    return value
                return read
            cases=(
                ("source_manifest.json",lambda r:r.__setitem__("files",[]),audit.source_custody,(capture,report),"sources missing"),
                ("source_boundary.json",lambda r:r["rows"].pop(),audit.source_custody,(capture,report),"boundary changed"),
                ("worker_result.json",lambda r:r["events"].pop(),audit.saved_worker_custody,(capture,report,source,receipt),"client ledger"),
                ("worker_result.json",lambda r:r.__setitem__("live_output_refs",1),audit.saved_worker_custody,(capture,report,source,receipt),"leaked state"),
                ("worker_result.json",lambda r:r.__setitem__("connection_tcp_nodelay",0),audit.saved_worker_custody,(capture,report,source,receipt),"transport configuration"),
                ("ready.json",lambda r:r.__setitem__("receipt_sha256","0"*64),audit.saved_worker_custody,(capture,report,source,receipt),"receipt/scope/arm"),
                ("ready.json",lambda r:r.__setitem__("listener_tcp_nodelay",0),audit.saved_worker_custody,(capture,report,source,receipt),"actual sealed worker ready"),
            )
            for name,change,call,args,reason in cases:
                with self.subTest(name=name,reason=reason),patch.object(prior,"read_json",side_effect=changed_file(name,change)):
                    with self.assertRaisesRegex(ValueError,reason):call(*args)

    def test_last_saved_output_tamper_is_rejected_by_unchanged_seal(self):
        with tempfile.TemporaryDirectory(prefix="r9ag_tamper_") as directory:
            capture,guard,report,*_=self.saved_fixture(directory)
            result=audit.evaluate(capture,guard=guard)
            self.assertTrue(result["accepted"],[v for v in result["checks"] if not v["passed"]])
            path=capture/report["episodes"][-1]["outputs"]["identity_after"]["tensor_file"]
            data=bytearray(path.read_bytes());data[len(data)//2]^=1;path.write_bytes(data)
            with self.assertRaisesRegex(ValueError,"artifact drift"):
                audit.evaluate(capture,guard=guard)


if __name__ == "__main__":
    unittest.main()
