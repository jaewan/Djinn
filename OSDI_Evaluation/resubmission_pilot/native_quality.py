"""R7 task qualification, independent of Djinn and serving performance."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
QWEN = ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28')
GPT2 = ('gpt2', '607a30d783dfa663caf39e06633721c8d4cfcd7e')
DATA = REPO / 'artifacts/resubmission/20260906_application_source_probe/dev.json'
NAMES = [('John', 'Mary'), ('Alice', 'Bob'), ('Tom', 'Sarah'), ('James', 'Emma'),
         ('David', 'Anna'), ('Michael', 'Laura'), ('Daniel', 'Emily'), ('Jack', 'Amy')]
SYSTEM = '''You answer conversational questions about the supplied financial document.
Return ONLY a JSON object with exactly one key "expression", whose string value is
a numeric arithmetic expression using numbers, +, -, *, / and parentheses.
A calculator will execute your expression and report the value at the next turn.
Use the conversation's actual earlier questions and calculator outputs to resolve
references. Ratios and percentage changes are FRACTIONS (0.15, not 15); only
multiply by 100 when explicitly asked to multiply by 100. Do not include units,
commas in numbers, code fences, explanations, variables, function calls or answers
outside the JSON. Example format: {"expression": "(12-10)/10"}.'''


def calculate(response):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError('duplicate JSON key')
            out[k] = v
        return out
    obj = json.loads(response, object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != {'expression'} or not isinstance(obj['expression'], str):
        raise ValueError('expected exactly one string expression')
    if len(obj['expression']) > 256:
        raise ValueError('expression too long')
    tree = ast.parse(obj['expression'], mode='eval')
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(n, depth=0):
        if depth > 20:
            raise ValueError('expression too deep')
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            val = float(n.value)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            val = visit(n.operand, depth+1) * (-1 if isinstance(n.op, ast.USub) else 1)
        elif isinstance(n, ast.BinOp) and type(n.op) in ops:
            val = ops[type(n.op)](visit(n.left, depth+1), visit(n.right, depth+1))
        else:
            raise ValueError('unsupported expression')
        if not math.isfinite(val) or abs(val) > 1e15:
            raise ValueError('nonfinite or excessive value')
        return val
    return visit(tree.body)


def document(r):
    return '\n'.join(r['pre_text']) + '\n' + '\n'.join(
        ' | '.join(row) for row in r['table']) + '\n' + '\n'.join(r['post_text'])


def cases():
    rows = []
    for a, b in NAMES:
        for aa, bb in [(a, b), (b, a)]:
            stem = f'When {aa} and {bb} went to the store, '
            rows.append({'id': len(rows), 'a': aa, 'b': bb,
                         'clean': stem + f'{bb} gave a drink to',
                         'corrupt': stem + f'{aa} gave a drink to'})
    return rows


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    src = out / 'executed_source'; src.mkdir()
    for p in HERE.glob('*'):
        if p.is_file(): shutil.copy2(p, src / p.name)
    shutil.copy2(REPO / 'DJINN_RESUBMISSION_MASTER_PLAN.md', src / 'master_plan.md')
    (src / 'tracked.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO))
    return {'head': subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO,text=True).strip(),
            'argv': sys.argv, 'pid': os.getpid(), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}


def write(out, result):
    # A failed/interrupted later step must not erase earlier outcomes.
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))


def load(identity, dtype='float16', attention='eager'):
    import torch
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(*identity[:1], revision=identity[1], local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(identity[0], revision=identity[1],
        local_files_only=True, torch_dtype=getattr(torch,dtype), attn_implementation=attention).eval().cuda()
    return torch, tok, model, {'model': identity[0], 'revision': identity[1],
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'dtype': str(next(model.parameters()).dtype), 'attention': model.config._attn_implementation,
        'gpu': torch.cuda.get_device_name(0)}


def c2(out, result):
    torch, tok, model, env = load(QWEN, result.get('requested_dtype','float16')); result.update(environment=env, rows=[])
    data = json.loads(DATA.read_text())[:12]
    result['dataset_sha256'] = hashlib.sha256(DATA.read_bytes()).hexdigest()
    result['selected_ids'] = [r['id'] for r in data]
    for r in data:
        messages = [{'role': 'system', 'content': SYSTEM}]
        previous_tool = ''
        for turn, (q, gold) in enumerate(zip(r['annotation']['dialogue_break'], r['annotation']['exe_ans_list'])):
            content = (f'Document:\n{document(r)}\n\n' if turn == 0 else previous_tool + '\n') + 'Question: ' + q
            messages.append({'role': 'user', 'content': content})
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt').cuda()
            row = {'id': r['id'], 'turn': turn, 'question': q, 'gold': gold,
                   'prompt_tokens': ids.numel(), 'prompt_ids': ids[0].tolist()}
            if ids.numel() + 128 > 8192:
                row.update(error='context_budget', correct=False); result['rows'].append(row); write(out,result)
                previous_tool = 'Calculator unavailable: context budget exceeded.'
                continue
            torch.cuda.synchronize(); start = time.perf_counter()
            with torch.no_grad():
                seq = model.generate(ids, do_sample=False, max_new_tokens=128, use_cache=True,
                                     repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=0,
                                     pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); row['native_full_recompute_ms'] = (time.perf_counter()-start)*1000
            generated = seq[0, ids.shape[1]:].tolist()
            answer = tok.decode(generated, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            eos = eos if isinstance(eos,list) else [eos]
            row.update(generated_ids=generated, text=answer, stopped_on_eos=bool(generated and generated[-1] in eos))
            messages.append({'role': 'assistant', 'content': answer})
            ts = time.perf_counter()
            try:
                value = calculate(answer)
                row.update(value=value, correct=abs(value-float(gold)) <= 0.0001)
                previous_tool = f'Calculator output for your preceding expression: {value:.12g}'
            except Exception as exc:
                row.update(error=repr(exc), correct=False)
                previous_tool = 'Calculator error: invalid expression.'
            row['calculator_ms'] = (time.perf_counter()-ts)*1000
            result['rows'].append(row); write(out,result)
            print(json.dumps({k:row.get(k) for k in ['id','turn','correct','text','value','gold']}), flush=True)
            del ids, seq
    result['correct_turns'] = sum(r['correct'] for r in result['rows'])
    result['total_turns'] = len(result['rows'])
    result['all_correct_conversations'] = sum(all(x['correct'] for x in result['rows'] if x['id']==r['id']) for r in data)
    result['performance_comparison'] = False


def c3(out, result):
    torch,tok,model,env = load(GPT2, result.get('requested_dtype','float16'), result.get('attention','eager')); result.update(environment=env, rows=[])
    def forward(ids):
        with torch.no_grad(): return model(ids, use_cache=result.get('use_cache',False)).logits[0,-1].detach().clone()
    for c in cases():
        a,b = tok.encode(' '+c['a']), tok.encode(' '+c['b'])
        clean = tok(c['clean'],return_tensors='pt').input_ids.cuda()
        corrupt = tok(c['corrupt'],return_tensors='pt').input_ids.cuda()
        row = dict(c)
        if len(a)!=1 or len(b)!=1 or clean.shape!=corrupt.shape:
            row.update(error='token_alignment', qualified=False);result['rows'].append(row);write(out,result);continue
        row.update(clean_ids=clean[0].tolist(),corrupt_ids=corrupt[0].tolist(),a_id=a[0],b_id=b[0])
        cl,cr = forward(clean),forward(corrupt)
        row.update(clean_delta=float(cl[a[0]]-cl[b[0]]), corrupt_delta=float(cr[a[0]]-cr[b[0]]),
                   repeat_exact=torch.equal(cl,forward(clean)), effects={}, vectors={})
        for layer in [3,6,9]:
            mod=model.transformer.h[layer];saved={}
            def capture(_m,_args,o): saved['v']=o[0][:,-1:,:].detach().clone()
            hook=mod.register_forward_hook(capture)
            try: observed=forward(clean)
            finally: hook.remove()
            def patch(_m,_args,o):
                t=o[0].clone();t[:,-1:,:]=saved['v'];return (t,)+o[1:]
            hook=mod.register_forward_hook(patch)
            try: patched=forward(corrupt)
            finally: hook.remove()
            delta=float(patched[a[0]]-patched[b[0]])
            row['effects'][str(layer)]={'delta':delta,'effect':delta-row['corrupt_delta'],
                'capture_exact':torch.equal(cl,observed),'state_bytes':saved['v'].numel()*saved['v'].element_size(),
                'nondegenerate':not torch.equal(patched,cr)}
            path=out/f"case{c['id']:02d}_layer{layer}.pt"
            torch.save({'clean':cl.cpu(),'corrupt':cr.cpu(),'patched':patched.cpu(),'state':saved['v'].cpu()},path)
            row['vectors'][str(layer)]={'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        row['qualified']=row['repeat_exact'] and all(x['capture_exact'] for x in row['effects'].values())
        result['rows'].append(row);write(out,result);print(json.dumps({k:row[k] for k in ['id','clean_delta','corrupt_delta','effects']}),flush=True)
    usable=[r for r in result['rows'] if r.get('qualified')]
    if len(usable)!=16: result['selection_error']='not all cases qualified';return
    scores={layer:sum(r['effects'][str(layer)]['effect'] for r in usable[:8])/8 for layer in [3,6,9]}
    selected=max(scores,key=lambda layer:(scores[layer],-layer))
    result.update(selected_layer=selected,screening_effect=scores[selected],
                  holdout_effect=sum(r['effects'][str(selected)]['effect'] for r in usable[8:])/8,
                  clean_preference_count=sum(r['clean_delta']>0 for r in usable),
                  state_bytes_per_case=usable[0]['effects'][str(selected)]['state_bytes'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=['c2','c3']);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--dtype',choices=['float16','bfloat16'],default='float16')
    ap.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    ap.add_argument('--use-cache',action='store_true')
    a=ap.parse_args();result=prepare(a.out);result.update(requested_dtype=a.dtype,attention=a.attention,use_cache=a.use_cache)
    try:
        (c2 if a.task=='c2' else c3)(a.out,result)
        result['completed']=True
    except BaseException as exc:
        result.update(completed=False,error=repr(exc));write(a.out,result);raise
    write(a.out,result)
    print('RESULT='+json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)

if __name__=='__main__': main()
