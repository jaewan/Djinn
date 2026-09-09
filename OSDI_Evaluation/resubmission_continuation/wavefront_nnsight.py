"""NNsight feasibility of the same growing-batch algorithm, not a Djinn adapter."""
import torch


@torch.no_grad()
def resume(service,owner,handle,donor,patches,score_ids):
    state=service.states[(owner,handle)]; source=service.states[(owner,donor)]
    if state['role']!='recipient' or source['role']!='donor': raise ValueError('wrong role')
    starts=[min(l for l,h in patch) for patch in patches]
    if min(starts)!=0: raise ValueError('initial-layer branch required')
    active=[]; edits={}; width=service.model.config.n_embd//service.model.config.n_head
    for i,patch in enumerate(patches):
        for l,h in patch: edits.setdefault(l,[]).append((i,h))
    tokens=state['ids'].to(service.device)
    with service.wrapped.trace(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,return_dict=True):
        for l in range(len(service.model.transformer.h)):
            born=[i for i,s in enumerate(starts) if s==l]
            if born:
                incoming=state['values'][l].to(service.device).expand(len(born),-1,-1)
                if active: service.blocks[l].input=torch.cat((service.blocks[l].input,incoming),dim=0)
                else: service.blocks[l].input=incoming.clone()
                active.extend(born)
            if l in edits:
                positions={i:row for row,i in enumerate(active)}
                values=service.blocks[l].attn.c_proj.input.clone()
                for i,h in edits[l]:
                    values[positions[i],-1,h*width:(h+1)*width]=source['values'][l][0,h*width:(h+1)*width]
                service.blocks[l].attn.c_proj.input=values
        service.wrapped.lm_head.input=service.wrapped.lm_head.input[:,-1:,:]
        output=service.wrapped.output.logits.save()
    order=[active.index(i) for i in range(len(patches))]
    return output[:,-1,score_ids][order].detach().cpu()
