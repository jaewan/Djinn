import torch
from h2.native_layers import LayerOwner
from runners.hf import tiny_llama
from h2.reference import fired


def test_resident_and_parked_native_read_match_stock_and_preserve_prefix():
    torch.set_num_threads(1)
    m=tiny_llama("layer-native")
    owner=LayerOwner(m,"compact",1<<20,1<<20,1<<15)
    sid="t"
    ids=torch.tensor([[1,7,3,4,8,9]])
    donor=torch.tensor([[4,6]])
    target=torch.tensor([[11,18]])
    cap=dict(session_id=sid,state_id="donor",module="model.layers.1",positions=[0,1],expected_version=-1)
    with torch.inference_mode():
        base=fired(m,ids,None).past_key_values
        if hasattr(base,"to_legacy_cache"):
            base=base.to_legacy_cache()
        rows={}
        clean=fired(m,donor,base,donor=rows).logits
        expect=fired(m,target,base,patch=[(1,rows[1])]).logits
        owner.execute({"input_ids":ids},dict(session_id=sid,epoch=1))
        def send(ids,group,d):
            return owner.execute({"input_ids":ids},dict(session_id=sid,epoch=1,kv_probe=True,activation_directives={group:[d]}))
        seen,_=send(donor,"capture",cap)
        assert torch.equal(seen,clean)
        seen,_=send(target,"patch",dict(cap,expected_version=0))
        assert torch.equal(seen,expect) and owner.work["device_layer_reads"]==2
        p=owner.prefixes[owner.sessions[sid]]
        owner.park_prefix(p)
        for _ in range(2):
            seen,metrics=send(target,"patch",dict(cap,expected_version=0))
            assert torch.equal(seen,expect) and metrics["activation_reads"][0]["version"]==0
            assert p.device is None and p.host[0][0].shape[2]==ids.shape[1]
        assert owner.work["host_layer_reads"]==2 and owner.work["prefix_restores"]==0
        assert owner.read_context is None
