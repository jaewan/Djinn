"""Native fake-capture experiment; not a Djinn compiler or deployment protocol."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
import transformers
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils import _pytree


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pretrained',action='store_true')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(60921)
    if a.pretrained:
        snapshot='/home/anna_yoon/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e'
        model=transformers.AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,
            torch_dtype=torch.float32,attn_implementation='eager').eval()
        tokenizer=transformers.AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        tokens=tokenizer('When Peter and Susan went to the market, Peter handed a book to',return_tensors='pt').input_ids
    else:
        model=transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=2,n_head=2,n_embd=16,
            n_positions=32,vocab_size=64,attn_implementation='eager')).eval()
        tokens=torch.tensor([[1,2,3,4]])
    state={**dict(model.named_parameters()),**dict(model.named_buffers())}
    effects=[]

    def capture(parameters,ids):
        values={}
        with ExitStack() as hooks:
            for layer,block in enumerate(model.transformer.h):
                def hook(_module,args,layer=layer):
                    effects.append(layer)  # deliberate unsupported external effect
                    values[layer]=args[0][:,-1,:].detach().clone()
                hooks.callback(block.attn.c_proj.register_forward_pre_hook(hook).remove)
            output=torch.func.functional_call(model,parameters,(),dict(input_ids=ids,
                attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True))
        return output.logits[:,-1,:],values

    with torch.no_grad():
        graph=make_fx(capture,tracing_mode='fake',_allow_non_fake_inputs=True)(state,tokens)
        trace_effects=list(effects)
        native=capture(state,tokens)
        effects.clear()
        observed=graph(state,tokens)
        after_first=list(effects)
        repeated=graph(state,tokens)
        assert not effects
        native_leaves,native_spec=_pytree.tree_flatten(native)
        result_leaves,result_spec=_pytree.tree_flatten(observed)
        assert native_spec==result_spec
        for x,y,z in zip(native_leaves,result_leaves,_pytree.tree_leaves(repeated)):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
            assert torch.equal(y,z)
        # Modify a real input to exclude a graph that merely returns captured constants.
        changed=tokens.clone(); changed[0,0]=(changed[0,0]+1)%model.config.vocab_size
        changed_result=graph(state,changed)
        changed_native=capture(state,changed)
        for x,y in zip(_pytree.tree_leaves(changed_result),_pytree.tree_leaves(changed_native)):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        assert not torch.equal(changed_result[0],observed[0])

        selected=[(8,10),(8,6),(9,9)] if a.pretrained else [(0,0),(1,1)]
        def intervene(parameters,ids,donor_values):
            with ExitStack() as hooks:
                for layer in sorted({l for l,h in selected}):
                    heads=[h for l,h in selected if l==layer]
                    def patch(_module,args,layer=layer,heads=heads):
                        value=args[0].clone()
                        width=model.config.n_embd//model.config.n_head
                        for head in heads:
                            value[:,-1,head*width:(head+1)*width].copy_(
                                donor_values[layer][:,head*width:(head+1)*width])
                        return (value,)+args[1:]
                    hooks.callback(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(patch).remove)
                output=torch.func.functional_call(model,parameters,(),dict(input_ids=ids,
                    attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True))
            return output.logits[:,-1,:]
        donor_values=changed_native[1]
        original_donors={k:v.clone() for k,v in donor_values.items()}
        versions={k:v._version for k,v in state.items()}
        intervention_graph=make_fx(intervene,tracing_mode='fake',_allow_non_fake_inputs=True)(state,tokens,donor_values)
        intervention_native=intervene(state,tokens,donor_values)
        intervention_result=intervention_graph(state,tokens,donor_values)
        torch.testing.assert_close(intervention_native,intervention_result,rtol=0,atol=0)
        assert all(torch.equal(v,original_donors[k]) for k,v in donor_values.items())
        assert versions=={k:v._version for k,v in state.items()}

        def escaped_view(x):
            temporary=x.clone()
            view=temporary[1:2]
            return view,temporary[:2]
        aliases=make_fx(escaped_view,tracing_mode='fake')(torch.arange(1024.))
        v,w=aliases(torch.arange(1024.))
        assert v.untyped_storage()._cdata==w.untyped_storage()._cdata
        w[1]=42
        assert v.item()==42

        # Data-dependent Python cannot be converted to a static fake graph here.
        branch_error=None
        try:
            make_fx(lambda x:x+1 if x.sum().item()>0 else x-1,tracing_mode='fake')(torch.ones(2))
        except Exception as exc:
            branch_error=dict(type=type(exc).__name__,message=str(exc)[:1200])
        assert branch_error is not None

    devices=[]; attributes=[]
    for node in graph.graph.nodes:
        if node.op=='get_attr':
            value=getattr(graph,node.target)
            attributes.append(dict(name=node.target,tensor=torch.is_tensor(value),
                bytes=value.numel()*value.element_size() if torch.is_tensor(value) else None))
        if 'device' in node.kwargs:
            devices.append(dict(operator=str(node.target),device=str(node.kwargs['device'])))
    assert not torch.cuda.is_initialized()
    assert all(not m._forward_pre_hooks for m in model.modules())
    result=dict(passed=True,pretrained=a.pretrained,torch=torch.__version__,transformers=transformers.__version__,
        cuda_initialized=False,graph_nodes=len(list(graph.graph.nodes)),
        parameter_and_buffer_inputs=len(state),get_attrs=attributes,
        trace_hook_effects=trace_effects,replay_hook_effects=after_first,
        returned_capture_tensors=len(observed[1]),returned_tree_matches=True,
        intervention_graph_nodes=len(list(intervention_graph.graph.nodes)),
        intervention_exact=True,intervention_inputs_unchanged=True,selected_heads=selected,
        exact_native_and_repeat=True,changed_input_matches_native=True,
        device_specializations=devices,hidden_effect_not_replayed=True,
        escaped_views_share_backing=True,escaped_backing_bytes=v.untyped_storage().nbytes(),
        scalar_branch_refusal=branch_error,
        scope='native CPU fake tracing and execution; Python external effects intentionally not preserved; not remote/GPU qualification')
    (a.out/'graph.py').write_text(graph.code)
    (a.out/'intervention_graph.py').write_text(intervention_graph.code)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.out/'probe_hook_regions.py').write_bytes(Path(__file__).read_bytes())
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.iterdir() if p.is_file()}
    (a.out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['passed','pretrained','graph_nodes','returned_capture_tensors','get_attrs','cuda_initialized']}))


if __name__=='__main__':main()
