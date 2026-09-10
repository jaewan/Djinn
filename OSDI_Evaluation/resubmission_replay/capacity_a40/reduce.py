"""Cross-placement consistency, explicitly not an independent implementation oracle."""
import argparse
import json
from pathlib import Path


def compare(a,b,ga,gb):
    import torch
    def read(p,n):return json.loads((p/n).read_text())
    checks={}
    results=[read(x,'result.json') for x in [a,b]]
    scopes=[read(x,'scope.json') for x in [a,b]]
    logits=[]
    for i,(path,g) in enumerate(zip([a,b],[ga,gb])):
        result=results[i];scope=scopes[i]
        guard=read(g,'guard.json')
        checks[f'guard_{i}']=guard['status']=='PASS' and not guard['owned_gpu_remaining']
        checks[f'completed_{i}']=result['status']=='EXECUTED'
        l=torch.load(path/'raw_logits.pt',map_location='cpu',weights_only=True)
        logits.append(l)
        checks[f'count_{i}']=len(result['generated_ids'])==scope['tokens']==l.shape[0]
        checks[f'finite_{i}']=bool(torch.isfinite(l).all())
        checks[f'greedy_{i}']=l.argmax(-1).tolist()==result['generated_ids']
        placement=read(path,'placement.json')
        checks[f'offloaded_{i}']='cpu' in placement.values() and any(v in {'0','cuda:0'} for v in placement.values()) and 'disk' not in placement.values()
        checks[f'fp16_{i}']=result['parameter_dtypes']==['torch.float16']
    checks['same_inputs']=read(a,'inputs.json')==read(b,'inputs.json')
    checks['same_checkpoint']=read(a,'checkpoint.json')==read(b,'checkpoint.json')
    checks['same_identity']=all(scopes[0][k]==scopes[1][k] for k in ['model','revision','tokens','torch','transformers','accelerate'])
    checks['different_placement']=read(a,'placement.json')!=read(b,'placement.json')
    checks['same_ids']=results[0]['generated_ids']==results[1]['generated_ids']
    checks['same_logits']=torch.equal(*logits)
    same_shape=logits[0].shape==logits[1].shape
    return dict(schema='a40-capacity-cross-placement/1',checks=checks,
        status='CONSISTENT' if all(checks.values()) else 'NOT_ESTABLISHED',
        max_abs_logit_difference=float((logits[0]-logits[1]).abs().max()) if same_shape else None,
        independent_implementation_oracle=False,publication_performance=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['a','b','guard-a','guard-b','out']:p.add_argument('--'+k,required=True,type=Path)
    x=p.parse_args();result=compare(x.a,x.b,x.guard_a,x.guard_b)
    x.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status']=='CONSISTENT' else 1)
