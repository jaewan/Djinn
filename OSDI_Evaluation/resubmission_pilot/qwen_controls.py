"""Fixed-input controls: precision vs checkpoint generation defaults, not tuning."""
import argparse
import json
from pathlib import Path
import time
from native_quality import QWEN, prepare, write, calculate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();r=prepare(a.out);r['rows']=[]
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(QWEN[0],revision=QWEN[1],local_files_only=True)
    inputs=json.loads((a.capture/'result.json').read_text())['rows'][:2]
    for dtype in [torch.float16,torch.bfloat16]:
        model=AutoModelForCausalLM.from_pretrained(QWEN[0],revision=QWEN[1],local_files_only=True,
                    torch_dtype=dtype,attn_implementation='eager').eval().cuda()
        for repetition in [1.05,1.0]:
            for row in inputs:
                ids=torch.tensor([row['prompt_ids']],device='cuda')
                with torch.no_grad():
                    scores=model(ids,use_cache=False).logits[0,-1]
                    generated=model.generate(ids,do_sample=False,max_new_tokens=128,
                        repetition_penalty=repetition,temperature=1.0,top_p=1.0,top_k=0,
                        pad_token_id=tok.eos_token_id)[0,ids.shape[1]:].tolist()
                text=tok.decode(generated,skip_special_tokens=True)
                rec={'dtype':str(dtype),'repetition_penalty':repetition,'turn':row['turn'],
                     'ids':generated,'text':text,'initial_logits_finite':bool(torch.isfinite(scores).all())}
                try: rec['value']=calculate(text)
                except Exception as exc:rec['parse_error']=repr(exc)
                r['rows'].append(rec);write(a.out,r);print(json.dumps(rec),flush=True)
        del model;torch.cuda.empty_cache()
    r['completed']=True;write(a.out,r)
if __name__=='__main__':main()
