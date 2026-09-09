"""Independent manual-frame positives and negative controls; never GPU evidence."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import torch

from OSDI_Evaluation.resubmission_replay.response_attribution import reduce as reader


def fixture():
    value=torch.tensor([0.0,-0.0,1.0,-2.0,3.5,100.0],dtype=torch.float32).reshape(1,2,3)
    metrics={"session_id":"r9ag-pilot-case-cut-39","duration_ms":55.66}
    spec=dict(schema="r9ah-components/1",scope=reader.SCOPE,rounds=["warmup","observed"],host_limit_bytes=4*1024**3,
        input=dict(capture="/synthetic/selected_capture",manifest_sha256="1"*64,report_sha256="2"*64,
            tensor_file="original_identity.pt",tensor_sha256="3"*64,shape=[1,2,3],dtype="torch.float32",payload_bytes=24,
            owner=metrics["session_id"],stage="identity",metrics=metrics))
    # Deliberately construct the documented frame without calling any producer.
    metadata=json.dumps(dict(status="success",metrics=metrics,result_structure=None)).encode()
    shape=json.dumps([1,2,3]).encode();dtype=b"torch.float32";raw=value.numpy().tobytes()
    frame=struct.pack(">BIB",2,len(metadata),1)+metadata+struct.pack(">I",len(shape))+shape
    frame+=struct.pack(">I",len(dtype))+dtype+struct.pack(">Q",len(raw))+raw
    names=["serialize_execute_response","serialize_tensor","deserialize_execute_response","deserialize_tensor","frame_payload_sha256"]
    sources=[]
    for i,name in enumerate(names):
        method="_serialize_tensor" if name=="serialize_tensor" else "_deserialize_tensor" if name=="deserialize_tensor" else name
        module="djinn.wire.traffic_accounting" if name=="frame_payload_sha256" else "djinn.core.model_execution_serializer"
        qualname=method if name=="frame_payload_sha256" else "ModelExecutionSerializer."+method
        path="/synthetic/"+module.replace(".","/")+".py"
        sources.append(dict(name=name,module=module,qualname=qualname,target=module+"."+qualname,source_file=path,
            source_file_sha256="a"*64,first_line=10+i,before_descriptor_id=1000+i,before_callable_id=2000+i,before_code_id=3000+i,
            installed_descriptor_id=4000+i,installed_callable_id=5000+i,installed_code_id=6000))
    restoration=[]
    for source in reversed(sources):
        row=dict(name=source["name"],target=source["target"],foreign_change=False,exact_original_restored=True)
        for field in ("descriptor_id","callable_id","code_id"):
            row.update({"before_"+field:source["before_"+field],"installed_"+field:source["installed_"+field],
                "observed_exit_"+field:source["installed_"+field],"restored_"+field:source["before_"+field]})
        restoration.append(row)
    events=[
        dict(id=1,parent_id=None,name="component_roundtrip",start_ns=100,end_ns=1000,bytes=24),
        dict(id=2,parent_id=1,name="serialize_execute_response",start_ns=110,end_ns=350,bytes=len(frame)),
        dict(id=3,parent_id=2,name="serialize_tensor",start_ns=120,end_ns=300,bytes=24),
        dict(id=4,parent_id=1,name="frame_payload_sha256",start_ns=400,end_ns=600,bytes=len(frame),chunks=1),
        dict(id=5,parent_id=1,name="deserialize_execute_response",start_ns=650,end_ns=950,bytes=len(frame)),
        dict(id=6,parent_id=5,name="deserialize_tensor",start_ns=700,end_ns=920,bytes=24)]
    frames,outputs,rounds={},{},[]
    for index,name in enumerate(reader.ROUNDS):
        actual=deepcopy(events)
        for event in actual:
            event["role"]="cpu_component_"+name
            event["start_ns"]+=index*2000;event["end_ns"]+=index*2000
        actual.sort(key=lambda row:row["end_ns"])
        frame_file=name+".bin";tensor_file=name+".pt"
        frames[frame_file]=frame;outputs[tensor_file]=value.clone()
        rounds.append(dict(name=name,frame_file=frame_file,tensor_file=tensor_file,
            traffic_digest=hashlib.sha256(len(frame).to_bytes(8,"big")+frame).hexdigest(),
            returned=dict(metrics=deepcopy(metrics),status="success",message=None),events=actual,
            sources=deepcopy(sources),restoration=deepcopy(restoration),
            resources_before=dict(cuda_initialized=False,rss_bytes=500000000,peak_rss_bytes=600000000),
            resources_after=dict(cuda_initialized=False,rss_bytes=550000000,peak_rss_bytes=700000000),
            input_storage_pointer=10000,output_storage_pointer=11000+index,
            evidence_started_ns=1001+index*2000,evidence_completed_ns=1010+index*2000))
    return dict(schema="r9ah-component-report/1",spec=spec,rounds=rounds,completed=True,failure=None,source_unchanged=True),value,frames,outputs


class ReaderTests(unittest.TestCase):
    def positive(self):
        report,value,frames,outputs=fixture()
        result=reader.reduce_report(report,value,frames.__getitem__,outputs.__getitem__)
        self.assertTrue(result["accepted"],[r for r in result["checks"] if not r["passed"]])
        return report,value,frames,outputs,result

    def test_complete_manual_frames_full_values_and_inclusive_time_accounting(self):
        _,_,_,_,result=self.positive()
        observed=result["rounds"][1]
        self.assertAlmostEqual(observed["roundtrip_ms"],.0009)
        self.assertAlmostEqual(sum(observed["disjoint_top_level_ms"].values()),.00074)
        self.assertAlmostEqual(sum(observed["nested_inclusive_ms"].values()),.0004)
        self.assertAlmostEqual(observed["unassigned_inside_root_ms"],.00016)
        self.assertFalse(result["capture_custody_qualified"])
        self.assertFalse(result["full_250MiB_input_qualified"])
        self.assertFalse(result["end_to_end_attribution_established"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_trace_and_restoration_controls_require_intended_failures_after_positive(self):
        report,value,frames,outputs,_=self.positive()
        def event(row,name):return next(v for v in row["events"] if v["name"]==name)
        cases=[
            ("missing leaf",lambda r:r["events"].pop(0),"exclusive_and_nested_spans","missing/extra"),
            ("reordered top level",lambda r:event(r,"frame_payload_sha256").__setitem__("name","other_hash"),"exclusive_and_nested_spans","order differs"),
            ("overlapping siblings",lambda r:event(r,"frame_payload_sha256").__setitem__("start_ns",2300),"exclusive_and_nested_spans","spans overlap"),
            ("escaping child",lambda r:event(r,"deserialize_tensor").__setitem__("start_ns",2620),"exclusive_and_nested_spans","start-allocated"),
            ("wrong tensor bytes",lambda r:event(r,"serialize_tensor").__setitem__("bytes",28),"exclusive_and_nested_spans","codec parent/bytes"),
            ("wrong hash chunk count",lambda r:event(r,"frame_payload_sha256").__setitem__("chunks",2),"exclusive_and_nested_spans","exactly one"),
            ("exception",lambda r:event(r,"serialize_tensor").__setitem__("error","builtins.ValueError"),"exclusive_and_nested_spans","exception"),
            ("empty exception flag",lambda r:event(r,"serialize_tensor").__setitem__("error",""),"exclusive_and_nested_spans","exception"),
            ("wrong restoration",lambda r:r["restoration"][-1].__setitem__("restored_callable_id",42),"original_callable_restoration","identity mismatch"),
            ("foreign mutation",lambda r:r["restoration"][-1].__setitem__("foreign_change",True),"original_callable_restoration","not restored"),
            ("wrong source",lambda r:r["sources"][0].__setitem__("module","replacement.codec"),"original_callable_restoration","original component"),
            ("source changed between rounds",lambda r:r["sources"][0].__setitem__("source_file_sha256","b"*64),"original_callable_restoration","between warmup"),
            ("evidence inside round",lambda r:r.__setitem__("evidence_started_ns",2500),"exclusive_and_nested_spans","inside component"),
            ("host cap",lambda r:r["resources_after"].__setitem__("peak_rss_bytes",4*1024**3+1),"CPU_resource_and_storage","host budget"),
            ("CUDA initialized",lambda r:r["resources_after"].__setitem__("cuda_initialized",True),"CPU_resource_and_storage","initialized CUDA"),
            ("input alias",lambda r:r.__setitem__("output_storage_pointer",r["input_storage_pointer"]),"CPU_resource_and_storage","aliases original"),
        ]
        for label,change,key,reason in cases:
            with self.subTest(control=label):
                changed=deepcopy(report);change(changed["rounds"][-1])
                result=reader.reduce_report(changed,value,frames.__getitem__,outputs.__getitem__)
                self.assertFalse(result["accepted"])
                failure=next(v for v in result["checks"] if v["name"]=="observed."+key)
                self.assertFalse(failure["passed"]);self.assertIn(reason,failure["detail"])

    def test_full_frame_digest_geometry_and_trailing_byte_controls(self):
        report,value,frames,outputs,_=self.positive()
        original=frames["observed.bin"]
        cases=[
            ("truncated",original[:-1],"truncated"),
            ("trailing",original+b"unobserved", "trailing"),
            ("wrong version",bytes([3])+original[1:],"version"),
            ("wrong type",original[:5]+bytes([2])+original[6:],"single-Tensor"),
            ("last byte",original[:-1]+bytes([original[-1]^1]),"full tensor bytes"),
        ]
        for label,frame,reason in cases:
            with self.subTest(control=label):
                changed=dict(frames);changed["observed.bin"]=frame
                result=reader.reduce_report(report,value,changed.__getitem__,outputs.__getitem__)
                self.assertFalse(result["accepted"])
                failure=next(v for v in result["checks"] if v["name"]=="observed.complete_frame_and_hash")
                self.assertIn(reason,failure["detail"])
        changed=deepcopy(report);changed["rounds"][-1]["traffic_digest"]=hashlib.sha256(original).hexdigest()
        result=reader.reduce_report(changed,value,frames.__getitem__,outputs.__getitem__)
        self.assertFalse(result["accepted"])
        self.assertIn("length-prefixed",next(v["detail"] for v in result["checks"] if v["name"]=="observed.complete_frame_and_hash"))

    def test_output_controls_include_signed_zero_not_just_numeric_equality(self):
        report,value,frames,outputs,_=self.positive()
        changed_zero=value.clone();changed_zero[0,0,1]=0.0
        self.assertTrue(torch.equal(changed_zero,value))
        cases=[("signed zero",changed_zero),("wrong last element",value+1),
            ("wrong dtype",value.to(torch.float16)),("truncated",value[:,:,:2]),
            ("nonfinite",torch.full_like(value,float("nan")))]
        for label,changed in cases:
            with self.subTest(control=label):
                altered=dict(outputs);altered["observed.pt"]=changed
                result=reader.reduce_report(report,value,frames.__getitem__,altered.__getitem__)
                self.assertFalse(result["accepted"])
                self.assertFalse(next(v["passed"] for v in result["checks"] if v["name"]=="observed.decoded_output"))

    def test_round_and_actual_size_scope_cannot_be_laundered(self):
        report,value,frames,outputs,_=self.positive()
        for names in (["observed","warmup"],["warmup"]):
            with self.subTest(rounds=names):
                changed=deepcopy(report)
                changed["rounds"]=[next(r for r in changed["rounds"] if r["name"]==name) for name in names]
                result=reader.reduce_report(changed,value,frames.__getitem__,outputs.__getitem__)
                self.assertFalse(result["accepted"])
                self.assertFalse(next(v["passed"] for v in result["checks"] if v["name"]=="round_inventory"))
        with self.assertRaisesRegex(ValueError,"250-MiB"):
            reader.specification(report["spec"],actual=True)

    def test_sealed_source_custody_is_not_only_a_producer_flag(self):
        report,_,_,_,_=self.positive()
        with tempfile.TemporaryDirectory(prefix="r9ah_source_test_") as directory:
            root=Path(directory);entries=[]
            names=["djinn/core/model_execution_serializer.py","djinn/core/dtype_registry.py","djinn/wire/traffic_accounting.py"]
            names += ["OSDI_Evaluation/resubmission_replay/response_attribution/"+name for name in ("protocol.py","tracing.py","run.py","reduce.py")]
            for name in names:
                path=root/"executed_source"/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# synthetic source fixture\n")
                entries.append(dict(file=str(path.relative_to(root)),original="/synthetic/"+name,bytes=path.stat().st_size,sha256=reader.digest(path)))
            hashes={v["original"]:v["sha256"] for v in entries}
            for row in report["rounds"]:
                for original in row["sources"]:original["source_file_sha256"]=hashes[original["source_file"]]
            source=dict(schema="r9af-source/1",root="/synthetic",head=None,origin={"synthetic":True},files=entries,
                environment=dict(cuda_initialized=False,torch="2.8.0+cu128",transformers="4.44.2"))
            boundary=dict(unchanged=True,rows=[dict(original=v["original"],expected=v["sha256"],actual=v["sha256"]) for v in entries])
            (root/"source_manifest.json").write_text(json.dumps(source));(root/"source_boundary.json").write_text(json.dumps(boundary))
            reader.source_custody(root,report)
            (root/entries[0]["file"]).write_text("# drifted actual source\n")
            with self.assertRaisesRegex(ValueError,"source identity differs"):
                reader.source_custody(root,report)


if __name__=="__main__":unittest.main()
