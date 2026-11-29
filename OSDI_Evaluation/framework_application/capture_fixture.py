"""Capture real GPT-2 projection inputs and census native ATen compatibility."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    from torch.utils._python_dispatch import TorchDispatchMode
    from djinn.core.remote_tensor_contract import ALLOWED
    from OSDI_Evaluation.framework_application.program import diagnose, apply_selected
    source = Path('OSDI_Evaluation/resubmission_continuation')
    sys.path.insert(0,str(source.resolve()))
    from head_patching_screen import cases, native_capture
    protocol = json.loads((source/'head_patching_protocol.json').read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(protocol['snapshot'],local_files_only=True)
    case = cases(protocol,tokenizer)[0]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = transformers.AutoModelForCausalLM.from_pretrained(
        protocol['snapshot'],local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='eager').eval().to('cuda')
    ops = Counter()
    class Census(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            ops[str(func)] += 1
            return func(*args,**(kwargs or {}))
    with torch.inference_mode(), Census():
        _, clean = native_capture(model,torch.tensor([case['clean_ids']],device='cuda'))
        _, corrupt = native_capture(model,torch.tensor([case['corrupt_ids']],device='cuda'))
    # Layer 9 and case 0 are fixed before observing scores, not selected for a win.
    layer = 9
    donor, recipient = clean[layer].contiguous(), corrupt[layer].contiguous()
    weight = model.transformer.h[layer].attn.c_proj.weight.detach().cpu().contiguous()
    mask = torch.zeros(12,768)
    for head in range(12): mask[head,head*64:(head+1)*64]=1
    with torch.inference_mode():
        d,r,m,w=(t.to('cuda') for t in [donor,recipient,mask,weight])
        score,tmp=diagnose(torch,d,r,m,w)
        scores=score.cpu()
        selected=sorted(range(12),key=lambda i:(-float(scores[i]),i))[:2]
        outputs=[apply_selected(torch,d,r,w,h)[0].cpu() for h in selected]
        # Independent per-head double-precision arithmetic, no shared program.
        delta=donor.double()-recipient.double()
        oracle=torch.tensor([float(((delta[:,h*64:(h+1)*64] @ weight.double()[h*64:(h+1)*64])**2).sum()) for h in range(12)],dtype=torch.float64)
        torch.testing.assert_close(scores.double(),oracle,rtol=1e-4,atol=1e-5)
        for h,out in zip(selected,outputs):
            expected=recipient.double().clone()
            expected[:,h*64:(h+1)*64]=donor.double()[:,h*64:(h+1)*64]
            torch.testing.assert_close(out.double(),expected@weight.double(),rtol=1e-4,atol=1e-5)
    fixture=dict(donor=donor,recipient=recipient,weight=weight,mask=mask,
                 reference_scores=scores,reference_outputs=torch.stack(outputs),selected_heads=selected)
    torch.save(fixture,a.out/'fixture.pt')
    (a.out/'capture.json').write_text(json.dumps(dict(case=case,layer=layer,
        scope='projection-input analysis only; pretrained transformer capture external to all measured arms',
        torch=torch.__version__,transformers=transformers.__version__,tf32=False,
        model_revision=protocol['revision'],selected_heads=selected,scores=scores.tolist(),
        independent_double_oracle_passed=True,atol=1e-5,rtol=1e-4,
        native_operator_counts=dict(ops),unsupported_native_operators={k:v for k,v in ops.items() if k not in ALLOWED},
        additional_whole_model_blockers=['int64 token upload not admitted','module/hook execution not represented by current generic route'],
        fixture_sha256=hashlib.sha256((a.out/'fixture.pt').read_bytes()).hexdigest()),indent=2)+'\n')
    print(json.dumps({'fixture':str(a.out/'fixture.pt'),'selected':selected,'native_distinct_ops':len(ops),'unsupported_distinct_ops':len(set(ops)-ALLOWED)}))


if __name__ == '__main__':
    main()
