import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from djinn.server.public_prefix import PublicPrefixIndex, ResidentOpening, execution_key, match, protect_opening
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
from djinn.server.state_publication import CompletedState, StateCompletion
from djinn.server.server import _request_private_session_kv


def test_only_exact_declared_clean_opening(tmp_path):
    ids = torch.tensor([[2,3,4]])
    digest = hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest()
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps({"public_openings":[dict(model="m",tokens=3,sha256=digest)]}))
    req = dict(fingerprint="m",inputs={"input_ids":ids},_v1_hold=object(),_execution_phase="prefill",
               _logits_reduction="last_token",_model_step_record=SimpleNamespace(identity=SimpleNamespace(base_version=0)))
    assert match(path,req) == ("m",3,digest)
    for update in ({"inputs":{"input_ids":ids+1}},{"inputs":{"input_ids":ids,"attention_mask":torch.ones_like(ids)}},
                   {"_activation_directives":{"capture":True}},{"_logits_reduction":"full"},
                   {"use_generate":True},{"_model_step_record":None},{"fingerprint":"other"},{"_kv_probe":True}):
        assert match(path,{**req,**update}) is None


def test_placement_changes_and_hooks_exclude_cache():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
                             num_attention_heads=2,num_hidden_layers=1)).eval()
    model._djinn_placement_identity = dict(content_digest="hash",incarnation=1)
    initial = execution_key("p",model,0)
    assert initial is not None
    with torch.no_grad():
        model.model.embed_tokens.weight.add_(1)
    assert initial != execution_key("p",model,0)
    hook=model.model.layers[0].register_forward_hook(lambda *args: None)
    try:
        assert execution_key("p",model,0) is None
    finally:
        hook.remove()
    before=execution_key("p",model,0)
    model._djinn_placement_identity["incarnation"]+=1
    assert before != execution_key("p",model,0)


@pytest.mark.asyncio
async def test_simultaneous_opens_serialize_only_matching_key():
    index=PublicPrefixIndex()
    seen=[]
    async def open_key(key):
        async with index.opening(key):
            seen.append(("start",key))
            await asyncio.sleep(0)
            seen.append(("end",key))
    await asyncio.gather(open_key("p"),open_key("p"),open_key("q"))
    assert seen.index(("start","q")) < seen.index(("end","p"))
    assert seen.index(("end","p")) < max(i for i,x in enumerate(seen) if x==("start","p"))


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse",[True,False])
async def test_private_versions_divergence_and_close(reverse):
    manager=KVSessionManager()
    cache=((torch.ones(1,2,3,4),torch.zeros(1,2,3,4)),)
    result=dict(past_key_values=cache,logits=torch.ones(1,1,8))
    shared=ResidentOpening(("public",),result,None,3)
    sessions=[await manager.get_or_create(name,-1) for name in ("a","b")]
    for sess in sessions:
        identity=await manager.capture_publication_identity(sess.session_id)
        proof=CompletedState.capture(identity,cache,owner=result,completion=StateCompletion.cpu(),store_owned=True)
        await manager.update_kv(sess.session_id,cache,expected_identity=identity,completed_state=proof,public_opening=shared)
    assert shared.owners==2 and manager.stats["kv_bytes_pinned"]==shared.size
    assert [s.content_version for s in sessions]==[1,1]
    assert shared.reply()[0]["logits"].equal(result["logits"])
    changing,other=reversed(sessions) if reverse else sessions
    private=_request_private_session_kv(changing.kv_cache,lend_append=False)
    new=tuple(tuple(torch.cat([v,torch.full_like(v[:,:,:1],7)],dim=2) for v in pair) for pair in private)
    await manager.update_kv(changing.session_id,new)
    assert other.kv_cache[0][0].shape[-2]==3 and other.content_version==1
    assert changing.content_version==2 and shared.owners==1
    assert manager.stats["kv_bytes_pinned"]==shared.size+sum(t.nbytes for t in new[0])
    for s in sessions:
        await manager.close_session(s.session_id)
    assert shared.owners==0 and manager.stats["kv_bytes_pinned"]==0


def test_hit_preserves_next_turn_reservation():
    kw=dict(required_bytes=999,persistent_bytes=120,durable_bytes=0,require_next=True,next_turn=(30,4,10,1))
    assert protect_opening(SimpleNamespace(reservation_kwargs=kw),True,120)
    assert kw["persistent_bytes"]==kw["required_bytes"]==0 and kw["next_turn"]==(30,124,10,1)
