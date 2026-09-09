"""Independent synthetic GPU-observation fixtures; no model/executor imports.

The prospective scope is shared, but no observations, outputs, physical
inventories or acceptance labels come from either acquisition implementation.
These tests never claim that their synthetic GPU records were actually run.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import protocol
from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual import reduce as audit


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def memory(allocated=1024**3):
    return {"at_ns": 1, "rss_bytes": 512*1024**2, "peak_rss_bytes": 600*1024**2,
        "cuda_allocated_bytes": allocated, "cuda_reserved_bytes": 2*1024**3,
        "cuda_peak_allocated_bytes": 2*1024**3, "cuda_peak_reserved_bytes": 2*1024**3,
        "driver_free_bytes": 20*1024**3, "driver_total_bytes": 44*1024**3}


def tensor(shape, dtype, device, storage_id, base, *, public=False, storage_bytes=None, offset=0):
    strides, stride = [], 1
    for value in reversed(shape): strides.insert(0, stride); stride *= value
    item = 8 if dtype == "torch.int64" else 2 if dtype == "torch.float16" else 4
    value = {"shape": list(shape), "stride": strides, "dtype": dtype, "device": device,
        "bytes": item*math.prod(shape), "storage_id": storage_id, "storage_bytes": storage_bytes or item*math.prod(shape),
        "storage_offset": offset, "pinned": device == "cpu"}
    value.update({("storage_pointer" if public else "storage_data_ptr"): base,
                  ("pointer" if public else "tensor_data_ptr"): base + item*offset})
    return value


def storage(value, public=False):
    return {"storage_id": value["storage_id"], "device": value["device"], "bytes": value["storage_bytes"],
        "data_ptr": value["storage_pointer" if public else "storage_data_ptr"], "pinned": value["pinned"]}


def model_observation(scope):
    model = scope["model"]
    value = {key: model[key] for key in ("architecture", "layers", "hidden_size", "intermediate_size",
        "num_attention_heads", "num_key_value_heads", "vocab_size", "pretraining_tp", "revision")}
    value.update({"class": "LlamaForCausalLM", "attention": "eager", "training_modules": 0,
        "parameter_dtype": "torch.float16", "device": "cuda:0", "parameter_count": 363,
        "parameter_dtypes": ["torch.float16"], "parameter_devices": ["cuda:0"], "parameter_numel": 420384})
    return value


def placement(scope):
    shapes = {"model.embed_tokens.weight": [128, 32], "model.norm.weight": [32], "lm_head.weight": [128, 32]}
    for i in range(40):
        for name, shape in (("self_attn.q_proj.weight", [32,32]), ("self_attn.k_proj.weight", [32,32]),
            ("self_attn.v_proj.weight", [32,32]), ("self_attn.o_proj.weight", [32,32]),
            ("mlp.gate_proj.weight", [64,32]), ("mlp.up_proj.weight", [64,32]), ("mlp.down_proj.weight", [32,64]),
            ("input_layernorm.weight", [32]), ("post_attention_layernorm.weight", [32])):
            shapes[f"model.layers.{i}."+name] = shape
    offset, params = 0, []
    for name, shape in shapes.items():
        value = tensor(shape, "torch.float16", "cuda:0", "Text", 1000000, public=True,
            storage_bytes=128*1024**2, offset=offset//2)
        params.append({"name": name, **value, "text_view": deepcopy(value)})
        offset += ((value["bytes"] + 255)//256)*256
    return {"observed_model": model_observation(scope), "fingerprint": "registered-model-id", "instance": 77,
        "ring_attached": False, "text_key": "owned-Text-key", "text_base_pointer": 1000000,
        "text_allocation": {"base_offset": 0, "bytes": offset}, "parameters": params,
        "buffers": [{"name":name,"device":"cuda:0","shape":[4],"dtype":"torch.float32"} for name in
            ["model.rotary_emb.inv_freq"]+[f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(40)]],
        "unique_parameter_storage_bytes": 128*1024**2,
        "vmu_capacities": {"text":128*1024**2,"data":600*1024**2,"stack":200*1024**2}}


def members(owner, cut, device, *, public=False, authoritative=False):
    entries = [("donor", "hidden", [1,1,32], "torch.float16"),
        ("recipient", "hidden", [1,128,32], "torch.float16"),
        ("recipient", "attention_mask", [1,1,128,128], "torch.float16"),
        ("recipient", "position_ids", [1,128], "torch.int64"),
        ("recipient", "cache_position", [128], "torch.int64"),
        ("recipient", "position_embeddings.0", [1,128,8], "torch.float16"),
        ("recipient", "position_embeddings.1", [1,128,8], "torch.float16")]
    result = []
    for i, (role, field, shape, dtype) in enumerate(entries):
        paths = [role+".hidden"] if field == "hidden" else [f"recipient.context.{n}.1.{field}" for n in range(cut,40)]
        value = tensor(shape, dtype, device, f"{owner}-{device}-{i}", 300000000+i*1000000, public=public)
        logical = {"name": paths[0], "paths": paths, "owner": owner, "role": role,
            "version": 0 if public else None, "residency": "authoritative_host" if authoritative else "parked" if device=="cpu" else "resident",
            "content_sha256": digest([cut,role,field]), **value}
        if public:
            logical.update(state_id=f"{owner}-state-{i}",active_borrows=0,
                device_tensor=deepcopy({**value,"content_sha256":logical["content_sha256"]}) if device=="cuda:0" else None,
                host_tensor=deepcopy({**value,"content_sha256":logical["content_sha256"]}) if device=="cpu" else None)
        result.append(logical)
    return result


def fixture(*, full=False):
    scope = protocol.small_scope("/fixtures/owned-small-checkpoint", shared=True, cuts=[1,10,20,30,39] if full else [10])
    scope["checkpoint_manifest"] = {"config.json":{"size":512,"sha256":"a"*64},"model.safetensors":{"size":840768,"sha256":"b"*64}}
    model = placement(scope)
    native = {"schema":"whitebox13b-gpu-arm/1","arm":"native_retained","scope":scope,"scope_sha256":digest(scope),
        "completed":True,"rows":[],"performance_comparison":False,
        "setup":{"model_source":scope["model"],"checkpoint_manifest":scope["checkpoint_manifest"],"djinn_imported_before_load":False,
            "observed_model":model_observation(scope),"memory_before":memory(),"memory_after":memory()},
        "final":{"djinn_imported":False,"model_ref_observed":True,"model_ref_live":False,
            "parameter_refs_observed":363,"parameter_refs_live":0,"memory":memory()}}
    public = {"schema":"whitebox13b-gpu-arm/1","arm":"public","scope":scope,"scope_sha256":digest(scope),
        "completed":True,"rows":[],"performance_comparison":False,"transport":"real_Djinn_wire",
        "client_visible_gpus":0,"client_cuda_initialized":False,"registration":{"fingerprint":"registered-model-id"},
        "registered":{"registrations":[{"success":True,"before":memory(),"after":memory(),"model":model}]},
        "memory":memory(),"client_model":{"ghost":True,"parameter_count":0,"buffer_count":0,
            **{k:scope["model"][k] for k in ("model_id","revision","identity_kind")}}}
    payload = {}; worker_index = 0
    for cut in scope["launch"]["selected_cuts"]:
        case = f"cut-{cut:02d}"; tick = [cut*100000+100]
        def clock():
            start=tick[0];tick[0]+=10;return start
        nr = {"case_id":case,"cut_count":cut,"cut_zero_based":cut-1,"owner":"whitebox-"+case,
            "observed_model":model_observation(scope),"model_identity":scope["model"],"physical_scope":"cuda_observed",
            "outputs":{},"states":{"retained":{}},"lifecycle":[],"controls":[],
            "handles":{"retained_recipient":"checkpoint-0","retained_donor":"checkpoint-1"}}
        pr = {"case_id":case,"cut_count":cut,"cut_zero_based":cut-1,"owner":"whitebox-public-"+case,
            "completed":True,"outputs":{},"states":{},"lifecycle":[],"controls":[],
            "handles":{"recipient":{"schema":"recipient-continuation/1","id":case+"-recipient"},
                       "donor":{"schema":"recipient-continuation/1","id":case+"-donor"}}}
        base = torch.arange(16384,dtype=torch.float32).reshape(1,128,128)/65536
        donor = base.clone();donor[:,-1,:]+=1
        donor_capture = base+2
        for arm,row,label in (("native_retained",nr,"retained"),("public",pr,"public")):
            for stage in (("native_identity_1","native_identity_2","native_donor_capture","native_donor_1","native_donor_2") if arm=="native_retained" else ()) + tuple(label+"_"+v for v in ("capture","donor_capture","identity","donor","identity_after")):
                operation=stage[len(label)+1:] if stage.startswith(label+"_") else None
                if operation=="identity":
                    for op in ("park","restore"):
                        start=clock();row["lifecycle"].append({"operation":op,"owner":row["owner"],"start_ns":start,"end_ns":start+2})
                start=clock();filename=case+"_"+stage+".pt"
                is_native=stage.startswith("native")
                full_forward=is_native or stage.endswith("capture")
                wanted=donor_capture if stage.endswith("donor_capture") else donor if stage in ("native_donor_1","native_donor_2","retained_donor","public_donor") else base
                payload[(arm,filename)]=wanted.clone()
                visits=[f"block:{i}" for i in range(0 if full_forward else cut,40)]+["final_norm","lm_head"]
                meta={"tensor_file":filename,"shape":[1,128,128],"dtype":"torch.float32","bytes":65536,
                    "visits":visits,"input_kind":"donor" if stage.endswith("donor_capture") else "recipient",
                    "start_ns":start,"output_ready_ns":start+2,"cpu_materialized_ns":start+3,"evidence_durable_ns":start+4}
                if arm=="native_retained":
                    meta.update(grad_enabled=False,client_response_ns=None,transport="in_process_native_or_retained",
                        reference_only=is_native,gpu_event_ms=1.0,output_d2h_payload_bytes=65536,memory_before=memory(),memory_after=memory())
                else:
                    event={"index":worker_index,"owner":row["owner"],"success":True,"visits":visits,"model":model,
                        "start_ns":start,"end_ns":start+2,"resources":memory(),"forward_contexts":[{"block":i,"use_cache":False,
                            "grad_enabled":False,"inference_mode":False,"stream":7,"hidden_shape":[1,128,32]} for i in range(0 if full_forward else cut,40)]}
                    event["request"]={"schema":"recipient-continuation/1",**({"op":"capture","cut":cut-1,
                        "role":"donor" if operation=="donor_capture" else "recipient"} if full_forward else
                        {"op":"resume","handle":pr["handles"]["recipient"],"update":"donor_all_channels" if operation=="donor" else "identity",
                            **({"donor":pr["handles"]["donor"]} if operation=="donor" else {})})}
                    worker_index+=1
                    metrics={"session_id":row["owner"]}
                    if operation=="capture":metrics["continuation"]={"handle":row["handles"]["recipient"]}
                    elif operation=="donor_capture":metrics["continuation"]={"handle":row["handles"]["donor"]}
                    meta.update(owner=row["owner"],metrics=metrics,client_response_ns=start+2,cpu_materialized_ns=start+2,
                                worker_event=event,worker_event_index=event["index"])
                row["outputs"][stage]=meta
                if operation:
                    row["lifecycle"].append({"operation":operation,"owner":row["owner"],"start_ns":start,"end_ns":start+2})
            for phase in ("captured","parked","restored","identity","donor","identity_after"):
                is_public=arm=="public";device="cpu" if phase=="parked" else "cuda:0"
                current=members(row["owner"],cut,device,public=is_public)
                rec=[{"handle":row["handles"][role]["id"] if is_public else row["handles"]["retained_"+role],
                    "role":role,"owner":row["owner"],"cut":cut-1,
                    "model_identity":"registered-model-id" if is_public else digest(scope["model"])} for role in ("recipient","donor")]
                snap={"owner":row["owner"],"records":rec,"members":current}
                size=sum(v["storage_bytes"] for v in current)
                if is_public:
                    snap.update(physical_scope="observed_worker_GPU_backing",session_present=True,arena_present=True,
                        unique_device_storage_bytes=0 if phase=="parked" else size,
                        unique_host_storage_bytes=size if phase=="parked" else 0,
                        initial_device_tensor_refs={"observed_count":7,"surviving_count":7 if phase=="captured" else 0},
                        resources=memory(1024**3+(0 if phase=="parked" else size)))
                    snap["all_owned_unique_host_bytes"]=size if phase=="parked" else 0
                    snap["authoritative_host_members"]=[{**{k:m[k] for k in ("name","paths","owner","role","state_id","version")},
                        **m["host_tensor"]} for m in current if m["host_tensor"] is not None]
                    pr["states"][phase]=snap
                else:
                    host=[] if phase=="captured" else members(row["owner"],cut,"cpu",authoritative=True)
                    current_storage=[storage(v) for v in current];host_storage=[storage(v) for v in host]
                    all_storage={ (v["device"],v["storage_id"]):v for v in current_storage+host_storage}
                    snap.update(physical_scope="cuda_observed",authoritative_host_members=host,
                        immutable_host_images=0 if phase=="captured" else 2,current_storage=current_storage,
                        authoritative_host_storage=host_storage,all_owned_storage=list(all_storage.values()),
                        current_device_bytes=0 if phase=="parked" else size,current_host_bytes=size if phase=="parked" else 0,
                        authoritative_host_bytes=0 if phase=="captured" else size,
                        all_owned_device_bytes=sum(v["bytes"] for v in all_storage.values() if v["device"]=="cuda:0"),
                        all_owned_host_bytes=sum(v["bytes"] for v in all_storage.values() if v["device"]=="cpu"),memory=memory())
                    nr["states"]["retained"][phase]=snap
            if arm=="native_retained":
                nr["parking"]={"prepark_gpu_tensor_refs_observed":7,"postpark_gpu_tensor_refs_alive":0,
                    "before":memory(1024**3+size),"after":memory(1024**3)}
                start=clock();nr["controls"].append({"name":"foreign_owner","owner":row["owner"],"requested_owner":"foreign-"+row["owner"],
                    "handle":"checkpoint-0","output_produced":False,"visits":[],"exception_type":"PermissionError","error":"foreign checkpoint",
                    "start_ns":start,"end_ns":start+2})
            else:
                pr["owned_fault"]={"owner":row["owner"],"released":True,"state_id":row["owner"]+"-state-1"}
                for name in ("foreign_owner","missing_backing"):
                    start=clock();requested=row["owner"]+"-foreign" if name=="foreign_owner" else row["owner"]
                    error="CONTINUATION_REFUSED: foreign checkpoint" if name=="foreign_owner" else "state "+pr["owned_fault"]["state_id"]+" not found"
                    control={"name":name,"owner":row["owner"],"requested_owner":requested,"handle":pr["handles"]["recipient"],
                        "request":{"op":"resume","handle":pr["handles"]["recipient"],"update":"identity"},"output_produced":False,
                        "exception_type":"RuntimeError","error":error,"start_ns":start,"end_ns":start+2,
                        "before_event_count":worker_index,"after_event_count":worker_index,"worker_events":[]}
                    if name=="foreign_owner":control["close_receipt"]={"status":"success","session_id":requested}
                    pr["controls"].append(control)
            start=clock();row["lifecycle"].append({"operation":"close","owner":row["owner"],"start_ns":start,"end_ns":start+2})
            start=clock()
            if arm=="native_retained":
                nr["controls"].append({"name":"stale_handle","owner":row["owner"],"requested_owner":row["owner"],"handle":"checkpoint-0",
                    "output_produced":False,"visits":[],"exception_type":"KeyError","error":"missing checkpoint","start_ns":start,"end_ns":start+2})
                nr["cleanup"]={"owner":row["owner"],"retained_states":0,"retained_host_images":0,"parked_handles":0,
                    "live_tensor_refs":0,"live_output_refs":0,"observed_tensor_refs":14,"observed_output_refs":10}
                for control in nr["controls"]:control["request"]={"op":"resume","handle":"checkpoint-0","update":"identity"}
            else:
                pr["close"]={"status":"success","session_id":row["owner"]}
                pr["controls"].append({"name":"stale_handle","owner":row["owner"],"requested_owner":row["owner"],
                    "handle":pr["handles"]["recipient"],"request":{"op":"resume","handle":pr["handles"]["recipient"],"update":"identity"},
                    "output_produced":False,"exception_type":"RuntimeError","error":"CONTINUATION_REFUSED: missing/released checkpoint",
                    "start_ns":start,"end_ns":start+2,"before_event_count":worker_index,"after_event_count":worker_index,"worker_events":[],
                    "close_receipt":{"status":"success","session_id":row["owner"]}})
                pr["states"]["closed"]={"owner":row["owner"],"members":[],"records":[],"session_present":False,"arena_present":False,
                    "lease":None,"all_observed_tensor_refs":{"observed_count":21,"surviving_count":0},"resources":memory()}
        native["rows"].append(nr);public["rows"].append(pr)
    return native,public,payload


class ReducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native,cls.public,cls.payload=fixture()
        result=audit.reduce_reports(cls.native,cls.public,lambda arm,meta:cls.payload[arm,meta["tensor_file"]])
        if not result["accepted"]:
            raise AssertionError([v for v in result["checks"] if not v["passed"]])

    def mutate(self, fn, intended):
        n,p,data=deepcopy(self.native),deepcopy(self.public),dict(self.payload)
        fn(n,p,data)
        n["scope_sha256"]=digest(n["scope"]);p["scope_sha256"]=digest(p["scope"])
        value=audit.reduce_reports(n,p,lambda arm,meta:data[arm,meta["tensor_file"]])
        self.assertFalse(value["accepted"])
        failures={v["name"] for v in value["checks"] if not v["passed"]}
        self.assertIn(intended,failures,failures)

    def test_complete_one_cut_positive_has_15_full_arrays(self):
        seen=[]
        def load(arm,meta):seen.append((arm,meta["tensor_file"]));return self.payload[arm,meta["tensor_file"]]
        value=audit.reduce_reports(self.native,self.public,load)
        self.assertTrue(value["accepted"]);self.assertEqual(len(set(seen)),15)
        self.assertTrue(value["small_gpu_qualified"]);self.assertFalse(value["full_matrix_qualified"])
        self.assertFalse(value["actual_model_qualified"]);self.assertFalse(value["performance_comparison"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_complete_five_cut_positive_and_missing_final_case(self):
        n,p,data=fixture(full=True)
        self.assertEqual(len(data),75)
        value=audit.reduce_reports(n,p,lambda arm,meta:data[arm,meta["tensor_file"]])
        self.assertTrue(value["accepted"],value);self.assertTrue(value["full_matrix_qualified"])
        p["rows"].pop()
        changed=audit.reduce_reports(n,p,lambda arm,meta:data[arm,meta["tensor_file"]])
        self.assertFalse(changed["accepted"])
        self.assertTrue(any(v["name"]=="public.complete_cases" and not v["passed"] for v in changed["checks"]))

    def test_output_and_execution_mutations(self):
        def meta(p):return p["rows"][0]["outputs"]["public_identity_after"]
        def altered(fn):
            return lambda n,p,d:d.__setitem__(("public",meta(p)["tensor_file"]),fn(d["public",meta(p)["tensor_file"]]))
        cases=[
            ("empty",altered(lambda x:x[:,:0]),"cut-10.public_identity_after"),
            ("last_token_only",altered(lambda x:x[:,-1:]),"cut-10.public_identity_after"),
            ("dtype",altered(lambda x:x.half()),"cut-10.public_identity_after"),
            ("nonfinite",altered(lambda x:x*float('nan')),"cut-10.public_identity_after"),
            ("wrong_last_output",altered(lambda x:x+1),"cut-10.exact_oracles"),
            ("missing_norm",lambda n,p,d:meta(p)["visits"].remove("final_norm"),"cut-10.public_identity_after"),
            ("missing_head",lambda n,p,d:meta(p)["visits"].pop(),"cut-10.public_identity_after"),
            ("prefix_rerun",lambda n,p,d:meta(p)["visits"].insert(0,"block:0"),"cut-10.public_identity_after"),
            ("grad_mode",lambda n,p,d:meta(p)["worker_event"]["forward_contexts"][0].__setitem__("grad_enabled",True),"cut-10.public_identity_after"),
            ("cache_mode",lambda n,p,d:meta(p)["worker_event"]["forward_contexts"][0].__setitem__("use_cache",True),"cut-10.public_identity_after"),
            ("wrong_worker_owner",lambda n,p,d:meta(p)["worker_event"].__setitem__("owner","foreign"),"cut-10.public_identity_after"),
            ("wrong_wire_owner",lambda n,p,d:meta(p)["metrics"].__setitem__("session_id","foreign"),"cut-10.public_identity_after"),
            ("bad_clock",lambda n,p,d:meta(p).__setitem__("evidence_durable_ns",1),"cut-10.public_identity_after"),
        ]
        for name,fn,check in cases:
            with self.subTest(name=name):self.mutate(fn,check)

    def test_backing_and_cleanup_mutations(self):
        def ps(p,phase="identity_after"):return p["rows"][0]["states"][phase]
        def ns(n,phase="identity_after"):return n["rows"][0]["states"]["retained"][phase]
        cases=[
            ("CPU_modeled_backing",lambda n,p,d:ns(n).__setitem__("physical_scope","cpu_unit_fixture"),"retained_backing"),
            ("native_prepark_ref_survives",lambda n,p,d:n["rows"][0]["parking"].__setitem__("postpark_gpu_tensor_refs_alive",1),"retained_backing"),
            ("native_alloc_no_drop",lambda n,p,d:n["rows"][0]["parking"]["after"].update(n["rows"][0]["parking"]["before"]),"retained_backing"),
            ("host_only_changed",lambda n,p,d:ns(n)["authoritative_host_members"][0].__setitem__("content_sha256","f"*64),"retained_backing"),
            ("host_unpinned",lambda n,p,d:ns(n,"parked")["members"][0].__setitem__("pinned",False),"retained_backing"),
            ("storage_bytes_false",lambda n,p,d:ns(n).__setitem__("all_owned_host_bytes",0),"retained_backing"),
            ("public_ref_survives",lambda n,p,d:ps(p,"parked")["initial_device_tensor_refs"].__setitem__("surviving_count",1),"public_backing_and_cleanup"),
            ("public_park_no_backing",lambda n,p,d:ps(p,"parked")["members"].clear(),"public_backing_and_cleanup"),
            ("public_restore_no_backing",lambda n,p,d:ps(p,"restored")["members"][0].__setitem__("device_tensor",None),"public_backing_and_cleanup"),
            ("public_state_mutated",lambda n,p,d:ps(p)["members"][0].__setitem__("content_sha256","f"*64),"public_backing_and_cleanup"),
            ("public_owner_retained",lambda n,p,d:ps(p,"closed").__setitem__("session_present",True),"public_backing_and_cleanup"),
            ("public_ref_retained_afterclose",lambda n,p,d:ps(p,"closed")["all_observed_tensor_refs"].__setitem__("surviving_count",1),"public_backing_and_cleanup"),
            ("native_output_retained",lambda n,p,d:n["rows"][0]["cleanup"].__setitem__("live_output_refs",1),"retained_controls_and_cleanup"),
        ]
        for name,fn,check in cases:
            with self.subTest(name=name):self.mutate(fn,"cut-10."+check)

    def test_scope_placement_and_resource_mutations(self):
        cases=[
            ("foreign_toolchain_model",lambda n,p,d:p["registered"]["registrations"][0]["model"]["observed_model"].__setitem__("revision","a"*40),"public.registration_and_placement"),
            ("ring_instead_of_resident",lambda n,p,d:p["registered"]["registrations"][0]["model"].__setitem__("ring_attached",True),"public.registration_and_placement"),
            ("missing_parameter",lambda n,p,d:p["registered"]["registrations"][0]["model"]["parameters"].pop(),"public.registration_and_placement"),
            ("outside_text",lambda n,p,d:p["registered"]["registrations"][0]["model"]["parameters"][0].__setitem__("pointer",1),"public.registration_and_placement"),
            ("fake_public_transport",lambda n,p,d:p.__setitem__("transport","injected_mock"),"public.registration_and_placement"),
            ("client_GPU",lambda n,p,d:p.__setitem__("client_cuda_initialized",True),"public.registration_and_placement"),
            ("native_Djinn_import",lambda n,p,d:n["final"].__setitem__("djinn_imported",True),"native_retained.setup_and_final"),
            ("native_model_not_released",lambda n,p,d:n["final"].__setitem__("parameter_refs_live",1),"native_retained.setup_and_final"),
            ("GPU_cap_exceeded",lambda n,p,d:p["registered"]["registrations"][0]["after"].__setitem__("cuda_peak_reserved_bytes",5*1024**3),"public.registration_and_placement"),
            ("headroom_lost",lambda n,p,d:n["setup"]["memory_after"].__setitem__("driver_free_bytes",1),"native_retained.setup_and_final"),
            ("scope_mismatch",lambda n,p,d:p["scope"]["model"].__setitem__("snapshot","/other/snapshot"),"scope_and_roles"),
        ]
        for name,fn,check in cases:
            with self.subTest(name=name):self.mutate(fn,check)

    def test_refusal_controls_not_malformed_or_generic(self):
        def c(p,index=2):return p["rows"][0]["controls"][index]
        cases=[
            ("missing_stale",lambda n,p,d:p["rows"][0]["controls"].pop(),"public_controls"),
            ("bad_wire_handle",lambda n,p,d:c(p)["handle"].__setitem__("schema","invalid"),"public_controls"),
            ("foreign_same_owner",lambda n,p,d:c(p,0).__setitem__("requested_owner",p["rows"][0]["owner"]),"public_controls"),
            ("generic_network_failure",lambda n,p,d:c(p).__setitem__("error","network timeout"),"public_controls"),
            ("unrelated_removed_state",lambda n,p,d:p["rows"][0]["owned_fault"].__setitem__("state_id","other"),"public_controls"),
            ("failed_control_produced_output",lambda n,p,d:c(p).__setitem__("output_produced",True),"public_controls"),
            ("control_owner_not_closed",lambda n,p,d:c(p)["close_receipt"].__setitem__("session_id","other"),"public_controls"),
            ("native_invalid_handle",lambda n,p,d:n["rows"][0]["controls"][0].__setitem__("handle","other"),"retained_controls_and_cleanup"),
        ]
        for name,fn,check in cases:
            with self.subTest(name=name):self.mutate(fn,"cut-10."+check)

    def test_actual_geometry_is_not_small_head_dimension(self):
        scope=protocol.actual_scope(cuts=[10]);m=scope["model"]
        m.update(snapshot="/fixtures/snapshots/"+"a"*40,revision="a"*40)
        scope["inputs"].update(recipient_ids=[1]*2048,donor_ids=[1]*2047+[2],attention_mask=[1]*2048,position_ids=list(range(2048)),
            tokenizer_identity={"model_id":m["model_id"],"revision":m["revision"],"files_sha256":{"tokenizer.json":"b"*64}},
            construction={"kind":"explicit_token_ids","description":"frozen synthetic geometry fixture"})
        scope["checkpoint_manifest"]={"config.json":{"size":512,"sha256":"a"*64},"model.safetensors":{"size":26031728640,"sha256":"b"*64}}
        scope["resources"].update(host_state_capacity_bytes=1024**3,worker_host_limit_bytes=64*1024**3,client_host_limit_bytes=2*1024**3,
            device_limit_bytes=40*1024**3,device_headroom_bytes=1024**3,evidence_limit_bytes=10*1024**3,text_capacity_bytes=27*1024**3,
            data_capacity_bytes=1024**3,stack_capacity_bytes=1024**3,ring_capacity_bytes=0,placement="resident",execution_profile="exclusive_functional")
        scope["launch"]["worker_env"]={"GENIE_VMU_TEXT_RATIO":"0.8"}
        value=audit.geometry(scope)
        self.assertEqual(value["head_dim"],128);self.assertEqual(value["numel"],13015864320)
        self.assertEqual(value["output_bytes"],262144000);self.assertFalse(value["small"])
        self.assertEqual(len(audit.parameter_shapes(scope)),363)

    def test_reducer_import_boundary(self):
        import ast
        imports=[]
        for node in ast.walk(ast.parse(Path(audit.__file__).read_text())):
            if isinstance(node,ast.Import):imports.extend(v.name for v in node.names)
            elif isinstance(node,ast.ImportFrom):imports.append(node.module or "")
        self.assertFalse(any(v.startswith("djinn") or v.endswith((".native",".public",".protocol",".support")) for v in imports),imports)

    def test_complete_worker_ledger_positive_and_negative_controls(self):
        report=deepcopy(self.public);scope=report["scope"]
        events=[report["rows"][0]["outputs"][s]["worker_event"] for s in audit.PUBLIC]
        store={k:0 for k in ("entries","sessions","resident_states","parked_states","resident_bytes","parked_bytes","pinned_parked_bytes","host_reserved_bytes")}
        store["host_capacity_bytes"]=scope["resources"]["host_state_capacity_bytes"]
        final={"scope_sha256":digest(scope),"pid":101,"resource_failures":[],"sessions":[],"session_leases":{},"live_sessions":[],"store":store,
            "resources":memory(),"registrations":report["registered"]["registrations"],"events":events,
            "loads":[{"success":True,"model_id":scope["model"]["model_id"],"revision":None}]}
        ready={"scope_sha256":digest(scope),"pid":101,"torch":"2.8.0+cu128","transformers":"4.44.2",
            "ports":scope["launch"]["ports"],"automatic_idle_detection":False,"environment":scope["launch"]["worker_env"],
            "persistent_host_capacity_bytes":store["host_capacity_bytes"],"resources":memory()}
        audit.public_global(report,final,ready,deepcopy(events))
        cases=[("session",lambda f,r,e:f["sessions"].append("foreign")),
            ("store",lambda f,r,e:f["store"].__setitem__("entries",1)),
            ("missing_last",lambda f,r,e:f["events"].pop()),
            ("changed_disk_event",lambda f,r,e:e[-1].__setitem__("success",False)),
            ("scope",lambda f,r,e:r.__setitem__("scope_sha256","f"*64)),
            ("resource",lambda f,r,e:f["resources"].__setitem__("driver_free_bytes",0))]
        for name,fn in cases:
            with self.subTest(name=name):
                f,r,e=deepcopy(final),deepcopy(ready),deepcopy(events);fn(f,r,e)
                with self.assertRaises(ValueError):audit.public_global(report,f,r,e)

    def test_shared_and_exclusive_guard_positive_then_mutations(self):
        scope=self.native["scope"];command=["/usr/bin/python3.11","-B","-m","OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.run",
            "native","--scope","/owned/scope.json","--out","/owned/capture","--i-have-gpu-approval"]
        source={"environment":{"python_executable":command[0]},"invocation":["/owned/run.py"]+command[4:]}
        status={"schema":"r9af-shared-functional-guard/1","execution_profile":"shared_functional","performance_comparison":False,
            "sampled_not_enforced":True,"peer_termination_attempts":0,"final_own":[],"final_census_error":None,
            "group_cleanup":{"cleanup_complete":True,"active_remaining":[]},"command":command,"returncode":0,"failure":None,"elapsed_s":3,
            "scope_binding":{"scope_sha256":digest(scope),"role":"native","scope_path":command[6],"out":command[8],"selected_cuts":[10]},
            "own_limit_bytes":4*1024**3,"headroom_bytes":4*1024**3,"initial":{"uuid":"GPU-fixture","free_bytes":20*1024**3},
            "final":{"uuid":"GPU-fixture"}}
        own=[{"pid":101,"memory_bytes":1024**3}];peers=[{"pid":202,"memory_bytes":8*1024**3}]
        census=[{"elapsed_s":1,"uuid":"GPU-fixture","free_bytes":19*1024**3,"own_gpu_bytes":1024**3,"own":own,"peers":peers,"processes":own+peers}]
        self.assertEqual(audit.guard_custody(status,census,scope,"native",source,101),"GPU-fixture")
        cases=[("failed",lambda s,c:s.__setitem__("returncode",2)),("wrong_module",lambda s,c:s["command"].__setitem__(3,"other")),
            ("scope",lambda s,c:s["scope_binding"].__setitem__("scope_sha256","f"*64)),
            ("live_owned",lambda s,c:s["final_own"].append({"pid":101})),
            ("peer_killed",lambda s,c:s.__setitem__("peer_termination_attempts",1)),
            ("no_census",lambda s,c:c.clear()),("wrong_actor",lambda s,c:c[0]["own"].clear()),
            ("headroom",lambda s,c:c[0].__setitem__("free_bytes",0))]
        for name,fn in cases:
            with self.subTest(name=name):
                s,c=deepcopy(status),deepcopy(census);fn(s,c)
                with self.assertRaises(ValueError):audit.guard_custody(s,c,scope,"native",source,101)
        exclusive=deepcopy(scope);exclusive["launch"]["execution_profile"]="exclusive_functional"
        es={k:deepcopy(status[k]) for k in ("command","returncode","failure","elapsed_s")};es.update(final_gpu_census=[],exclusive_host=False)
        ec=[{"elapsed_s":1,"foreign":[],"processes":[{"pid":101,"memory_mib":"1024"}]}]
        self.assertIsNone(audit.guard_custody(es,ec,exclusive,"native",source,101))
        ec[0]["foreign"].append({"pid":202})
        with self.assertRaises(ValueError):audit.guard_custody(es,ec,exclusive,"native",source,101)

    def test_source_custody_positive_then_missing_drift_mutations(self):
        scope=self.native["scope"]
        with tempfile.TemporaryDirectory(prefix="whitebox_reducer_custody_") as tmp:
            root=Path(tmp);copy=root/"executed_source/only.py";copy.parent.mkdir();copy.write_text("pass\n")
            entry={"file":"executed_source/only.py","original":"/source/only.py","bytes":copy.stat().st_size,"sha256":audit.file_digest(copy)}
            source={"schema":"r9af-source/1","environment":{"torch":"2.8.0+cu128","transformers":"4.44.2","cuda_initialized":False},
                "root":"/source","head":None,"origin":{"kind":"test fixture"},"files":[entry]}
            boundary={"unchanged":True,"rows":[{"original":entry["original"],"expected":entry["sha256"],"actual":entry["sha256"]}]}
            def write(name,value):(root/name).write_text(json.dumps(value))
            write("source_manifest.json",source);write("source_boundary.json",boundary)
            write("checkpoint_boundary.json",{"unchanged":True,"manifest":scope["checkpoint_manifest"]})
            write("scope.json",scope);write("capture_bytes.json",{"within_limit":True,"limit_bytes":scope["resources"]["evidence_limit_bytes"],"observed_before_manifest_bytes":1})
            with patch.object(audit,"required_sources",return_value={entry["file"]}):
                audit.source_custody(root,scope)
                cases=[("missing",lambda s,b:s["files"].clear()),("wrong_original",lambda s,b:s["files"][0].__setitem__("original","/source/other.py")),
                    ("empty_boundary",lambda s,b:b["rows"].clear()),("source_drift",lambda s,b:b["rows"][0].__setitem__("actual","f"*64)),
                    ("wrong_toolchain",lambda s,b:s["environment"].__setitem__("transformers","4.45.0"))]
                for name,fn in cases:
                    with self.subTest(name=name):
                        s,b=deepcopy(source),deepcopy(boundary);fn(s,b);write("source_manifest.json",s);write("source_boundary.json",b)
                        with self.assertRaises(ValueError):audit.source_custody(root,scope)

    def test_loader_consumes_real_native_producer_output_not_public_only_metadata(self):
        # This is a CPU producer/schema test, not synthetic GPU qualification.
        # It deliberately invokes the actual native saved() path; its output
        # metadata does not contain public-only file_bytes/sha256 fields.
        from transformers import LlamaConfig, LlamaForCausalLM
        from OSDI_Evaluation.resubmission_replay.whitebox_13b_actual.native import acquire_cut
        from OSDI_Evaluation.resubmission_continuation.evidence import seal, verify
        scope=protocol.small_scope("/unused-cpu-fixture", shared=True, cuts=[10])
        config=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=40,
            num_attention_heads=4,num_key_value_heads=4,pretraining_tp=1,max_position_embeddings=4096,
            attention_dropout=0.0,use_cache=False,tie_word_embeddings=False)
        config._attn_implementation="eager"
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.manual_seed(7);model=LlamaForCausalLM(config).half().eval()
        with tempfile.TemporaryDirectory(prefix="r9af_actual_native_save_") as tmp:
            root=Path(tmp);row=acquire_cut(scope,model,root,10);seal(root);manifest=verify(root)
            metadata=row["outputs"]["native_identity_1"]
            self.assertNotIn("file_bytes",metadata);self.assertNotIn("sha256",metadata)
            actual=audit.load_sealed_output(root,"native_retained",metadata,manifest)
            self.assertEqual(actual.shape,(1,128,128));self.assertEqual(actual.dtype,torch.float32)
            self.assertTrue(torch.isfinite(actual).all());self.assertFalse(torch.cuda.is_initialized())
            malformed=deepcopy(manifest);malformed["files"]=[]
            with self.assertRaisesRegex(ValueError,"independent seal"):
                audit.load_sealed_output(root,"native_retained",metadata,malformed)
            path=root/metadata["tensor_file"];original=path.read_bytes()
            path.write_bytes(original+b"unsealed trailing bytes")
            with self.assertRaisesRegex(ValueError,"sealed size/digest"):
                audit.load_sealed_output(root,"native_retained",metadata,manifest)
            path.write_bytes(original)
            entry=next(e for e in manifest["files"] if e["file"]==metadata["tensor_file"])
            public_meta={**metadata,"file_bytes":entry["bytes"],"sha256":entry["sha256"]}
            self.assertTrue(torch.equal(audit.load_sealed_output(root,"public",public_meta,manifest),actual))
            public_meta["sha256"]="f"*64
            with self.assertRaisesRegex(ValueError,"public output metadata"):
                audit.load_sealed_output(root,"public",public_meta,manifest)

    def test_cleaned_tombstone_positive_not_dictionary_absence(self):
        n,p,data=deepcopy(self.native),deepcopy(self.public),self.payload
        row=p["rows"][0];closed=row["states"]["closed"]
        lease={"session_id":row["owner"],"state":"cleaned","references":0,"reference_ids":[],
            "reference_count":{},"cleanup_in_progress":False,"epoch":8,"is_alive":False}
        closed.update(session_present=True,lease=lease)
        result=audit.reduce_reports(n,p,lambda arm,meta:data[arm,meta["tensor_file"]])
        self.assertTrue(result["accepted"],result)
        cases=[("active","state","active"),("dead","state","dead"),("reference","references",1),
            ("ref_ids","reference_ids",["owned-state"]),("ref_counts","reference_count",{"state":1}),
            ("cleanup_inprogress","cleanup_in_progress",True),("alive","is_alive",True),("invalid_epoch","epoch",True)]
        for name,key,value in cases:
            with self.subTest(name=name):
                changed=deepcopy(p);changed["rows"][0]["states"]["closed"]["lease"][key]=value
                result=audit.reduce_reports(n,changed,lambda arm,meta:data[arm,meta["tensor_file"]])
                self.assertFalse(result["accepted"])
                self.assertTrue(any(c["name"]=="cut-10.public_backing_and_cleanup" and not c["passed"] for c in result["checks"]))


if __name__=="__main__":
    unittest.main()
