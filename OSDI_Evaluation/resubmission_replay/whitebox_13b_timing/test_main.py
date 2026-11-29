"""Main-owned pre-GPU protocol/framing/receipt discrimination tests."""
import copy
import json
import os
from pathlib import Path
import socket
import struct
import tempfile
import threading
from unittest.mock import patch
import pytest
import torch
from . import protocol,support,wire
from .shared_guard import validate_launch


def test_json_publication_is_complete_and_exclusive(tmp_path, monkeypatch):
    path = tmp_path/'ready.json'
    original = json.dump
    def interrupted(value, stream, **kwargs):
        stream.write('{')
        stream.flush()
        assert not path.exists(), 'reader could observe a partially published receipt'
        raise RuntimeError('injected interrupted writer')
    with monkeypatch.context() as context:
        context.setattr(json, 'dump', interrupted)
        with pytest.raises(RuntimeError, match='interrupted writer'):
            support.write_json(path, {'accepted': True})
    assert not list(tmp_path.iterdir())
    support.write_json(path, {'accepted': True})
    assert support.read_json(path) == {'accepted': True}
    with pytest.raises(FileExistsError):
        support.write_json(path, {'accepted': False})
    assert support.read_json(path) == {'accepted': True}
    assert list(tmp_path.iterdir()) == [path]


def small():
    base=protocol.af.small_scope(shared=True,cuts=protocol.CUTS)
    ref={"native_capture":"/reference","native_manifest_sha256":"a"*64,"base_scope_sha256":"b"*64,
        "audit_capture":"/audit","audit_manifest_sha256":"c"*64}
    return protocol.make_spec(base,ref)


def test_fixed_scope_and_shortcut():
    spec=small();assert protocol.validate(spec) is spec
    for key,value in (("mode","unknown"),("warmup_cuts",[10]),("selected_cuts",[10]),("arm_order",list(reversed(protocol.ARMS)))):
        bad=copy.deepcopy(spec);bad[key]=value
        with pytest.raises(ValueError):protocol.validate(bad)
    bad=copy.deepcopy(spec);bad["base_scope"]["inputs"]["donor_ids"][0]+=1
    with pytest.raises(ValueError):protocol.validate(bad)
    with pytest.raises(ValueError):protocol.make_spec(spec["base_scope"],spec["reference_identity"],mode="pilot")


def test_wire_real_socket_independent_final_storage():
    left,right=socket.socketpair()
    values=[torch.arange(96,dtype=torch.float32).reshape(1,3,32)+i for i in range(2)]
    errors=[]
    def send():
        try:
            for i,value in enumerate(values):wire.send_packet(left,{"index":i},value)
        except BaseException as exc:errors.append(exc)
        finally:left.close()
    thread=threading.Thread(target=send);thread.start()
    received=[]
    with right:
        for i,expected in enumerate(values):
            metadata,value=wire.recv_packet(right);assert metadata=={"index":i};assert torch.equal(value,expected)
            received.append(value)
    thread.join(timeout=3);assert not thread.is_alive() and not errors
    assert received[0].untyped_storage().data_ptr()!=received[1].untyped_storage().data_ptr()
    received[1].zero_();assert torch.equal(received[0],values[0])


@pytest.mark.parametrize("header",[
    {"_tensor":{"shape":[1,2],"dtype":"float16","bytes":8}},
    {"_tensor":{"shape":[1,2],"dtype":"float32","bytes":4}},
    {"_tensor":{"shape":[True,2],"dtype":"float32","bytes":8}},
    {"_tensor":{"shape":[1,2],"dtype":"float32","bytes":999999999}},
    [1,2],
])
def test_wire_rejects_bad_geometry_before_body(header):
    left,right=socket.socketpair();data=json.dumps(header).encode()
    left.sendall(struct.pack("!I",len(data))+data);left.close()
    with right,pytest.raises(ValueError):wire.recv_packet(right)


def test_wire_truncation_and_oversize():
    for raw,error in ((b"\x00",EOFError),(struct.pack("!I",wire.MAX_HEADER+1),ValueError),
        (struct.pack("!I",13)+b'{"a":1,"a":2}',ValueError)):
        left,right=socket.socketpair();left.sendall(raw);left.close()
        with right,pytest.raises(error):wire.recv_packet(right)


def test_resource_hwm_not_only_current():
    spec=small();cap=spec["base_scope"]["resources"]["client_host_limit_bytes"]
    with pytest.raises(RuntimeError):support.check_resources(spec,{"rss_bytes":1,"peak_rss_bytes":cap+1},client=True)
    with pytest.raises(RuntimeError):support.check_resources(spec,{"rss_bytes":1,"peak_rss_bytes":1,"cuda_initialized":True},client=True)
    r=spec["base_scope"]["resources"]
    observed={"rss_bytes":1,"peak_rss_bytes":1,"cuda_allocated_bytes":1,"cuda_peak_allocated_bytes":1,
        "cuda_reserved_bytes":r["device_limit_bytes"]+1,"cuda_peak_reserved_bytes":r["device_limit_bytes"]+1,
        "driver_free_bytes":r["device_headroom_bytes"]}
    with pytest.raises(RuntimeError):support.check_resources(spec,observed)


def test_receipt_bound_to_exact_child_env_and_file_stats(tmp_path):
    spec=small();receipt_path=tmp_path/"validation_receipt.json"
    observed={"weights":{"size":2,"mtime_ns":3}}
    with patch.object(support,"full_checkpoint_check",return_value=observed):
        path,row=support.issue_receipt(spec,tmp_path)
    env={"R9AG_RECEIPT_SHA256":support.fingerprint(row),"R9AG_RECEIPT_PATH":str(path)}
    with patch.dict(os.environ,env),patch.object(support,"identities",return_value=observed),patch.object(support.af,"validate_config"):
        assert support.validate_child(spec,path)==row
        with patch.dict(os.environ,{"R9AG_RECEIPT_SHA256":"wrong"}),pytest.raises(ValueError):support.validate_child(spec,path)
        with patch.object(support,"identities",return_value={"weights":{"size":2,"mtime_ns":4}}),pytest.raises(ValueError):support.validate_child(spec,path)


def test_shared_guard_binds_small_qualification_and_fresh_output(tmp_path):
    spec=small();path=tmp_path/"spec.json";support.write_json(path,spec)
    assert validate_launch(path,tmp_path/"fresh","retained",300)==spec
    with pytest.raises(ValueError):validate_launch(path,tmp_path,"retained",300)
    with pytest.raises(ValueError):validate_launch(path,tmp_path/"fresh","retained",301)
    with pytest.raises(ValueError):validate_launch(path,tmp_path/"fresh","foreign",300)
