"""One common GPU-free client history, clocks and post-close full evidence."""
import asyncio
import gc
import os
from pathlib import Path
import time
import traceback
from . import protocol, support


def save_output(out,name,value,metadata):
    import torch
    begin = time.monotonic_ns()
    if not torch.is_tensor(value) or value.device.type != "cpu":
        raise ValueError("only returned CPU tensors can be preserved")
    path = Path(out)/(name+".pt")
    with path.open("xb") as stream:
        torch.save(value,stream)
        stream.flush(); os.fsync(stream.fileno())
    directory_fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(directory_fd)
    finally:os.close(directory_fd)
    return {**metadata,"tensor_file":path.name,"shape":list(value.shape),"dtype":str(value.dtype),
        "bytes":value.numel()*value.element_size(),"file_bytes":path.stat().st_size,
        "sha256":protocol.digest(path),"evidence_started_ns":begin,"evidence_durable_ns":time.monotonic_ns()}


def scalar_metadata(value):
    if type(value) is dict: return {str(k):scalar_metadata(v) for k,v in value.items()}
    if type(value) in {list,tuple}: return [scalar_metadata(v) for v in value]
    if value is None or type(value) in {str,int,float,bool}: return value
    raise ValueError("tensor/object not permitted in response metadata")


async def episode(spec,transport,out,cut,warmup=False):
    import torch
    owner = support.owner_name(spec,cut,"warmup" if warmup else "case")
    pilot = spec["mode"] == "pilot"
    held = {}
    row = dict(cut_count=cut,owner=owner,warmup=warmup,start_ns=None,close_completed_ns=None,
        calls=[],outputs={},states={},resources={},mode_before=None,mode_after=None,completed=False)
    row["resources"]["before"] = support.check_resources(spec,support.resource_row(),client=True)
    row["mode_before"] = transport.diagnostic({"op":"begin_episode","owner":owner}) if pilot else transport.diagnostic({"op":"mode","mode":"qualify"})
    def observe(stage):
        if not pilot: row["states"][stage] = transport.diagnostic({"op":"stats","owner":owner,"stage":stage})
    async def execute(stage,ids=None,**request):
        begin=time.monotonic_ns()
        if row["start_ns"] is None: row["start_ns"]=begin
        value,metrics = await transport.execute(owner,ids=ids,**request)
        end=time.monotonic_ns()
        held[stage]=value
        row["calls"].append({"operation":stage,"owner":owner,"start_ns":begin,"end_ns":end})
        # Scalar contract checks only; no array scan, evidence I/O or diagnostic
        # work between pilot calls. All outputs remain alive until owner close.
        if (not torch.is_tensor(value) or value.device.type!="cpu" or value.dtype!=torch.float32
            or list(value.shape)!=spec["base_scope"]["expected_output_shape"] or metrics.get("session_id")!=owner):
            raise ValueError("wire output endpoint/owner differs")
        row["outputs"][stage]={"owner":owner,"stage":stage,"start_ns":begin,"cpu_materialized_ns":end,
            "client_response_ns":end,"metrics":scalar_metadata(metrics)}
        return metrics
    try:
        inputs=spec["base_scope"]["inputs"]
        rec = await execute("capture",inputs["recipient_ids"],op="capture",cut=cut-1,role="recipient")
        donor = await execute("donor_capture",inputs["donor_ids"],op="capture",cut=cut-1,role="donor")
        handles={"recipient":rec["continuation"]["handle"],"donor":donor["continuation"]["handle"]}
        row["handles"]=handles
        observe("captured")
        for operation,phase,stage in (("park","IO_WAIT","parked"),("restore","COMPUTE","restored")):
            begin=time.monotonic_ns(); receipt=await transport.phase(owner,phase); end=time.monotonic_ns()
            row["calls"].append({"operation":operation,"owner":owner,"start_ns":begin,"end_ns":end,"receipt":scalar_metadata(receipt)})
            observe(stage)
        for stage,update in (("identity","identity"),("donor","donor_all_channels"),("identity_after","identity")):
            await execute(stage,op="resume",handle=handles["recipient"],update=update,
                **({"donor":handles["donor"]} if update!="identity" else {}))
            observe(stage)
        begin=time.monotonic_ns(); receipt=await transport.close(owner); end=time.monotonic_ns()
        row["calls"].append({"operation":"close","owner":owner,"start_ns":begin,"end_ns":end,"receipt":scalar_metadata(receipt)})
        row["close_completed_ns"]=end
        if receipt.get("status")!="success" or receipt.get("session_id")!=owner: raise ValueError("owner close failed")
        row["mode_after"] = transport.diagnostic({"op":"end_episode","owner":owner}) if pilot else transport.diagnostic({"op":"mode","mode":"qualify"})
        observe("closed")
        resources=row["resources"]
        resources["after_close"]=support.check_resources(spec,support.resource_row(),client=True)
        resources["retained_output_count"]=len(held)
        resources["retained_output_tensor_bytes"]=sum(v.numel()*v.element_size() for v in held.values())
        # No output aliasing may silently collapse the declared held inventory.
        if len({v.untyped_storage().data_ptr() for v in held.values()}) != len(held):
            raise ValueError("client output buffers alias across requests")
        for stage in protocol.STAGES:
            row["outputs"][stage]=save_output(out,owner+"_"+stage,held[stage],row["outputs"][stage])
        row["durable_after_close_ns"]=time.monotonic_ns()
        resources["after_evidence"]=support.check_resources(spec,support.resource_row(),client=True)
        row["completed"]=True
    except BaseException:
        row["error"]=traceback.format_exc()
        try: await transport.close(owner)
        except Exception: pass
        if pilot:
            try: row["abort_mode"]=transport.diagnostic({"op":"end_episode","owner":owner})
            except Exception: pass
        row["failed_outputs"]={}
        for stage,value in held.items():
            if torch.is_tensor(value) and value.device.type=="cpu":
                try:
                    row["failed_outputs"][stage]=save_output(out,owner+"_FAILED_"+stage,value,
                        {"owner":owner,"stage":stage,"failed_episode":True})
                except Exception as exc: row["failed_outputs"][stage]={"preservation_error":repr(exc)}
        raise
    finally:
        held.clear(); gc.collect()
        support.write_json(Path(out)/(owner+".json"),row)
    return row


async def controls(spec,transport,out,cut):
    owner=support.owner_name(spec,cut,"control")
    row={"cut_count":cut,"owner":owner,"controls":[]}
    try:
        return await _controls(spec,transport,out,cut,row)
    except BaseException:
        row["error"]=traceback.format_exc()
        raise
    finally:
        try: row["finally_close"]=await transport.close(owner)
        finally: support.write_json(Path(out)/(owner+"_controls.json"),row)


async def _controls(spec,transport,out,cut,row):
    import torch
    owner=row["owner"]
    request={"op":"capture","cut":cut-1,"role":"recipient"}
    value,meta=await transport.execute(owner,ids=spec["base_scope"]["inputs"]["recipient_ids"],**request)
    if list(value.shape)!=spec["base_scope"]["expected_output_shape"]: raise ValueError("control capture shape differs")
    row["positive_capture"]={"request":request,"metrics":scalar_metadata(meta),
        "output":save_output(out,owner+"_capture",value,{"owner":owner,"stage":"capture"})}
    del value
    handle=meta["continuation"]["handle"]
    row["handle"]=handle
    row["captured_state"]=transport.diagnostic({"op":"stats","owner":owner,"stage":"control_captured"})
    async def refusal(name,target):
        before=transport.diagnostic({"op":"events","start":0})
        control={"name":name,"owner":owner,"requested_owner":target,"handle":handle,
            "request":{"op":"resume","handle":handle,"update":"identity"},
            "start_ns":time.monotonic_ns(),"before_event_count":before["event_count"],"output_produced":False}
        try:
            value,metrics=await transport.execute(target,op="resume",handle=handle,update="identity")
            control.update(output_produced=True,unexpected_metrics=scalar_metadata(metrics))
            del value
        except Exception as exc: control.update(exception_type=type(exc).__name__,error=str(exc))
        control["end_ns"]=time.monotonic_ns()
        after=transport.diagnostic({"op":"events","start":before["event_count"]})
        control.update(after_event_count=after["event_count"],worker_events=after["events"])
        row["controls"].append(control)
        if control["output_produced"] or not control.get("exception_type"):
            raise ValueError("required refusal produced output: "+name)
        if any(e.get("visits") or e.get("success") for e in control["worker_events"]):
            raise ValueError("refusal executed model work")
    await refusal("foreign_owner",owner+"-foreign")
    row["foreign_close"]=await transport.close(owner+"-foreign")
    row["fault"]=transport.diagnostic({"op":"drop_backing","owner":owner,"handle":handle})
    await refusal("missing_backing",owner)
    row["close"]=await transport.close(owner)
    await refusal("stale_handle",owner)
    row["stale_close"]=await transport.close(owner)
    row["closed_state"]=transport.diagnostic({"op":"stats","owner":owner,"stage":"closed"})
    return row


async def run(spec,out,receipt_path,arm):
    support.validate_child(spec,receipt_path)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="": raise RuntimeError("client CUDA visibility must be hidden")
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_initialized(): raise RuntimeError("client CUDA already initialized")
    if arm=="djinn": from .djinn_arm import connect
    else: from .retained import connect
    report={"schema":"r9ag-client-report/1","scope_sha256":support.fingerprint(spec),"spec":spec,"arm":arm,
        "setup":{},"qualification":{"controls":[]},"episodes":[],"final":{},"completed":False}
    transport=None
    try:
        transport,report["setup"]=await connect(spec,out,receipt_path,arm=arm)
        report["setup"]["mode"]=transport.diagnostic({"op":"mode","mode":spec["mode"]})
        for warmup,cut in [(True,c) for c in spec["warmup_cuts"]]+[(False,c) for c in spec["selected_cuts"]]:
            report["episodes"].append(await episode(spec,transport,out,cut,warmup))
        if spec["mode"]=="qualify":
            for cut in spec["selected_cuts"]:
                report["qualification"]["controls"].append(await controls(spec,transport,out,cut))
        report["final"].update(client_before_disconnect=support.check_resources(spec,support.resource_row(),client=True),
            worker_resources=transport.diagnostic({"op":"resources"}),
            closed_state=transport.diagnostic({"op":"stats","owner":"no-owner","stage":"final"}),
            events=transport.diagnostic({"op":"events","start":0}))
        report["completed"]=True
    except BaseException as exc:
        report["failure"]={"error":repr(exc),"traceback":traceback.format_exc()}
    finally:
        if transport is not None:
            try: report["final"]["stop"]=transport.diagnostic({"op":"stop"})
            except Exception as exc: report["completed"]=False;report["final"]["stop_error"]=repr(exc)
            transport.disconnect()
        report["final"]["client_after_disconnect"]=support.resource_row()
        try: support.check_resources(spec,report["final"]["client_after_disconnect"],client=True)
        except Exception as exc: report["completed"]=False;report["final"]["resource_error"]=repr(exc)
        support.write_json(Path(out)/"report.json",report)
    return 0 if report["completed"] else 2
