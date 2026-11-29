"""GPU-free CUDA-target capture, then separate native worker qualification.

The JSON graph is a trusted local experimental artifact, not a production wire
protocol or a Djinn operator-admission extension.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import operator
import os
from pathlib import Path
import traceback

SNAPSHOT='/home/anna_yoon/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e'


def controls(x):
    y=x.clone()
    y[:,1:3].copy_(x[:,0:2])
    return x[None,...,-2:],x[-1,::2],x[:,:0],x.transpose(0,1).contiguous(),x.contiguous(),y


def functions(model, torch):
    def forward(state, ids, donors=None):
        values={}
        with ExitStack() as hooks:
            for layer,block in enumerate(model.transformer.h):
                def hook(_module,args,layer=layer):
                    if donors is None:
                        values[layer]=args[0][:,-1,:].detach().clone()
                        return None
                    heads=[h for l,h in [(8,10),(8,6),(9,9)] if l==layer]
                    if not heads: return None
                    value=args[0].clone()
                    width=model.config.n_embd//model.config.n_head
                    for h in heads:
                        value[:,-1,h*width:(h+1)*width].copy_(donors[layer][:,h*width:(h+1)*width])
                    return (value,)+args[1:]
                hooks.callback(block.attn.c_proj.register_forward_pre_hook(hook).remove)
            output=torch.func.functional_call(model,state,(),dict(input_ids=ids,
                attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)).logits[:,-1,:]
        return (output,values) if donors is None else output
    return forward


def encode(value,torch):
    if isinstance(value,torch.fx.Node): return {'node':value.name}
    if isinstance(value,torch.device): return {'device':str(value)}
    if isinstance(value,torch.dtype): return {'dtype':str(value).split('.')[-1]}
    if isinstance(value,torch.memory_format): return {'memory_format':str(value).split('.')[-1]}
    if isinstance(value,tuple): return {'tuple':[encode(x,torch) for x in value]}
    if isinstance(value,list): return {'list':[encode(x,torch) for x in value]}
    if isinstance(value,dict): return {'dict':[[k,encode(v,torch)] for k,v in value.items()]}
    if value is None or type(value) in (int,float,bool,str):return value
    raise TypeError(f'unsupported graph literal {type(value)}')


def save_graph(graph,path,torch,pytree):
    nodes=[]
    for node in graph.graph.nodes:
        if node.op=='get_attr':raise ValueError('hidden graph attribute')
        if node.op=='call_function':
            if node.target is operator.getitem: target='python.getitem'
            elif isinstance(node.target,torch._ops.OpOverload):target=str(node.target)
            else:raise ValueError(f'unsupported callable {node.target}')
        elif node.op in ('placeholder','output'):target=str(node.target)
        else:raise ValueError(node.op)
        nodes.append(dict(name=node.name,op=node.op,target=target,
            args=encode(node.args,torch),kwargs=encode(node.kwargs,torch)))
    value=dict(nodes=nodes,input_spec=pytree.treespec_dumps(graph._in_spec),
               output_spec=pytree.treespec_dumps(graph._out_spec))
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return value


def load_graph(path,torch,pytree):
    value=json.loads(path.read_text()); graph=torch.fx.Graph(); env={}
    def decode(x):
        if not isinstance(x,dict):return x
        if 'node' in x:return env[x['node']]
        if 'device' in x:return torch.device(x['device'])
        if 'dtype' in x:return getattr(torch,x['dtype'])
        if 'memory_format' in x:return getattr(torch,x['memory_format'])
        if 'tuple' in x:return tuple(decode(v) for v in x['tuple'])
        if 'list' in x:return [decode(v) for v in x['list']]
        if 'dict' in x:return {k:decode(v) for k,v in x['dict']}
        raise ValueError(x)
    for n in value['nodes']:
        if n['op']=='placeholder': node=graph.placeholder(n['name'])
        elif n['op']=='call_function':
            if n['target']=='python.getitem':target=operator.getitem
            else:
                namespace,name,overload=n['target'].split('.')
                if namespace!='aten':raise ValueError('non-ATen target')
                target=getattr(getattr(torch.ops.aten,name),overload)
            node=graph.call_function(target,decode(n['args']),decode(n['kwargs']))
        elif n['op']=='output':node=graph.output(decode(n['args'])[0])
        else:raise ValueError('invalid node')
        env[n['name']]=node
    module=torch.fx.GraphModule({},graph)
    inspec=pytree.treespec_loads(value['input_spec']);outspec=pytree.treespec_loads(value['output_spec'])
    def run(*args):
        if inspec.type not in (tuple,list):raise ValueError('unsupported argument envelope')
        leaves,spec=pytree.tree_flatten(args if inspec.type is tuple else list(args))
        if spec!=inspec:raise ValueError('input structure mismatch')
        return pytree.tree_unflatten(module(*leaves),outspec)
    return run


def basic_index_mode():
    """Construct the probe's bounded lowering without loading a model."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.overrides import TorchFunctionMode

    class BasicIndexMode(TorchFunctionMode):
        """Avoid CUDA device guard in Python getitem for fake target tensors.

        Only basic view indexing is admitted. No data-dependent/advanced indices,
        boolean masks or negative strides are silently converted.
        """
        def __torch_function__(self,func,types,args=(),kwargs=None):
            if getattr(func,'__name__','')=='copy_' and isinstance(args[0],FakeTensor):
                if len(args)!=2 or set(kwargs or {})-{'non_blocking'}:
                    raise ValueError('unsupported copy signature')
                return torch.ops.aten.copy_.default(args[0],args[1],(kwargs or {}).get('non_blocking',False))
            if getattr(func,'__name__','')=='contiguous' and isinstance(args[0],FakeTensor):
                fmt=(kwargs or {}).get('memory_format',torch.contiguous_format)
                if len(args)!=1 or fmt is not torch.contiguous_format:
                    raise ValueError('unsupported contiguous format')
                return args[0] if args[0].is_contiguous() else torch.ops.aten.clone.default(
                    args[0],memory_format=torch.contiguous_format)
            if getattr(func,'__name__','')!='__getitem__' or not isinstance(args[0],FakeTensor):
                return func(*args,**(kwargs or {}))
            value,key=args
            keys=list(key if isinstance(key,tuple) else (key,))
            if sum(k is Ellipsis for k in keys)>1:raise IndexError('multiple ellipses')
            consuming=sum(k is not None and k is not Ellipsis for k in keys)
            expanded=[]
            for k in keys:
                if k is Ellipsis:expanded.extend([slice(None)]*(value.ndim-consuming))
                else:expanded.append(k)
            if not expanded:
                # Empty tuple / scalar ellipsis returns a distinct view, not
                # the original Python object. Identity can affect capture.
                return torch.ops.aten.alias.default(value)
            dim=0
            for k in expanded:
                if k is None:
                    value=torch.ops.aten.unsqueeze.default(value,dim);dim+=1
                elif type(k) is int:
                    value=torch.ops.aten.select.int(value,dim,k)
                elif isinstance(k,slice):
                    step=1 if k.step is None else k.step
                    if type(step) is not int or step<=0:raise ValueError('unsupported slice step')
                    value=torch.ops.aten.slice.Tensor(value,dim,0 if k.start is None else k.start,
                        9223372036854775807 if k.stop is None else k.stop,step);dim+=1
                else:raise ValueError('unsupported advanced index')
            return value
    return BasicIndexMode()


def run(a):
    if a.mode=='capture':os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import transformers
    from torch.utils import _pytree as pytree
    from torch._subclasses.fake_tensor import FakeTensor,FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    BasicIndexMode = basic_index_mode
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'source.py').write_bytes(Path(__file__).read_bytes())
    model=transformers.AutoModelForCausalLM.from_pretrained(SNAPSHOT,local_files_only=True,
        torch_dtype=torch.float32,attn_implementation='eager').eval()
    tokenizer=transformers.AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    ids=tokenizer('When Peter and Susan went to the market, Peter handed a book to',return_tensors='pt').input_ids
    forward=functions(model,torch)
    if a.mode=='capture':
        state={**dict(model.named_parameters()),**dict(model.named_buffers())}
        mode=FakeTensorMode(allow_fallback_kernels=False,allow_non_fake_inputs=False)
        def metadata(t):
            # This bounded profile has contiguous unique inputs. No alias metadata
            # claim follows for general tied/view input graphs.
            if not t.is_contiguous():raise ValueError('noncontiguous input')
            return FakeTensor(mode,torch.empty_strided(t.shape,t.stride(),dtype=t.dtype,device='meta'),torch.device('cuda:0'))
        fake_state={k:metadata(v) for k,v in state.items()}
        fake_ids=metadata(ids)
        fake_control=metadata(torch.zeros(3,4))
        # Module placement checks inspect .device; functional_call binds fake
        # parameters/buffers, so factories inherit target CUDA semantics.
        with torch.no_grad(),mode,BasicIndexMode():
            fake_donors={l:torch.empty((1,768),dtype=torch.float32,device='cuda:0') for l in range(12)}
            capture=make_fx(lambda state,ids:forward(state,ids),tracing_mode='fake')(fake_state,fake_ids)
            intervention=make_fx(lambda state,ids,donors:forward(state,ids,donors),tracing_mode='fake')(fake_state,fake_ids,fake_donors)
            control_graph=make_fx(controls,tracing_mode='fake')(fake_control)
            if not hasattr(control_graph,'_in_spec'):
                control_graph._in_spec=pytree.tree_structure([fake_control])
                control_graph._out_spec=pytree.tree_structure(controls(fake_control))
            refused=[]
            for name,fn in [('advanced_index',lambda x:x[[0,1]]),
                            ('negative_step',lambda x:x[::-1]),
                            ('channels_last',lambda x:x.contiguous(memory_format=torch.channels_last))]:
                try:fn(fake_control)
                except ValueError:refused.append(name)
                else:raise AssertionError('unsupported control accepted')
        c=save_graph(capture,a.out/'capture.json',torch,pytree)
        i=save_graph(intervention,a.out/'intervention.json',torch,pytree)
        save_graph(control_graph,a.out/'controls.json',torch,pytree)
        assert not torch.cuda.is_initialized() and torch.cuda.device_count()==0
        device_literals=[]
        def collect(x):
            if isinstance(x,dict):
                if 'device' in x:device_literals.append(x['device'])
                for v in x.values():collect(v)
            elif isinstance(x,list):
                for v in x:collect(v)
        collect(c);collect(i)
        result=dict(passed=True,mode='capture',pid=os.getpid(),cuda_initialized=False,
            cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],fallback_kernels=False,
            basic_index_lowering=True,contiguous_lowering=True,copy_lowering=True,
            refused_controls=refused,
            capture_nodes=len(c['nodes']),intervention_nodes=len(i['nodes']),
            device_literals=device_literals,parameter_names=list(state),token_ids=ids.tolist(),
            torch=torch.__version__,transformers=transformers.__version__,
            state_metadata={k:dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype)) for k,t in state.items()})
    else:
        if a.capture is None:raise ValueError('--capture required')
        provenance=json.loads((a.capture/'result.json').read_text())
        assert provenance['passed'] and not provenance['cuda_initialized']
        model=model.to('cuda:0');ids=ids.to('cuda:0')
        state={**dict(model.named_parameters()),**dict(model.named_buffers())}
        assert list(state)==provenance['parameter_names'] and ids.cpu().tolist()==provenance['token_ids']
        assert provenance['state_metadata']=={k:dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype)) for k,t in state.items()}
        capture=load_graph(a.capture/'capture.json',torch,pytree)
        intervention=load_graph(a.capture/'intervention.json',torch,pytree)
        with torch.no_grad():
            native=forward(state,ids);actual=capture(state,ids)
            for x,y in zip(pytree.tree_leaves(native),pytree.tree_leaves(actual)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
                assert x.device==y.device==torch.device('cuda:0')
            changed=ids.clone();changed[0,0]=(changed[0,0]+1)%model.config.vocab_size
            native_changed=forward(state,changed);actual_changed=capture(state,changed)
            for x,y in zip(pytree.tree_leaves(native_changed),pytree.tree_leaves(actual_changed)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            assert not torch.equal(actual[0],actual_changed[0])
            donors=actual_changed[1];saved={k:v.clone() for k,v in donors.items()}
            versions={k:v._version for k,v in state.items()}
            expected=forward(state,ids,donors);output=intervention(state,ids,donors)
            torch.testing.assert_close(expected,output,rtol=0,atol=0)
            assert all(torch.equal(v,saved[k]) for k,v in donors.items())
            assert versions=={k:v._version for k,v in state.items()}
            control_input=torch.arange(12.,device='cuda:0').reshape(3,4)
            expected_controls=controls(control_input)
            actual_controls=load_graph(a.capture/'controls.json',torch,pytree)(control_input)
            for x,y in zip(expected_controls,actual_controls):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
                assert x.stride()==y.stride() and x.storage_offset()==y.storage_offset()
                assert (x.untyped_storage()._cdata==control_input.untyped_storage()._cdata)==(y.untyped_storage()._cdata==control_input.untyped_storage()._cdata)
        assert all(not m._forward_pre_hooks for m in model.modules())
        torch.cuda.synchronize()
        torch.save(dict(capture=pytree.tree_map(lambda t:t.cpu(),actual),
            native=pytree.tree_map(lambda t:t.cpu(),native),intervention=output.cpu(),
            expected=expected.cpu(),changed=pytree.tree_map(lambda t:t.cpu(),actual_changed),
            native_changed=pytree.tree_map(lambda t:t.cpu(),native_changed),
            basic_controls=pytree.tree_map(lambda t:t.cpu(),actual_controls),
            expected_controls=pytree.tree_map(lambda t:t.cpu(),expected_controls)),a.out/'outputs.pt')
        result=dict(passed=True,mode='execute',pid=os.getpid(),client_pid=provenance['pid'],
            device=torch.cuda.get_device_name(0),capture_exact=True,changed_input_exact=True,
            intervention_exact=True,donors_unchanged=True,parameter_versions_unchanged=True,
            basic_controls_exact=True,basic_control_aliases_preserved=True,
            hooks_removed=True,capture_tensor_count=len(pytree.tree_leaves(actual)),
            graph_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.capture/'capture.json',a.capture/'intervention.json',a.capture/'controls.json']},
            scope='native trusted local JSON graph artifact; not Djinn execution or network qualification')
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.iterdir() if p.is_file()}
    (a.out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['state_metadata','parameter_names','device_literals','token_ids']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','execute'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--capture',type=Path)
    a=p.parse_args()
    try:run(a)
    except BaseException:
        if a.out.is_dir():(a.out/'failure.txt').write_text(traceback.format_exc())
        raise
