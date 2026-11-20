"""Bounded native Accelerate capacity acquisition; no Djinn import."""
import argparse
import hashlib
import json
import time
from pathlib import Path

PROMPT = ('The committee reviewed three unrelated proposals on Tuesday morning: a '
          'revision to the drainage bylaw, a request for additional lighting near the '
          'footbridge, and an unusual petition concerning the disused observatory on '
          'Halden Ridge. The third item generated the most discussion because')


def run(a):
    import torch
    import transformers
    import accelerate
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        from .acquisition_contract import runner_contract, verify_checkpoint
    except ImportError:
        from acquisition_contract import runner_contract, verify_checkpoint
    contract = runner_contract(a, 'native', out)
    spec = dict(vars(a), prompt_text=PROMPT, schema='a40-capacity-native/1',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                torch=torch.__version__, transformers=transformers.__version__,
                accelerate=accelerate.__version__, gpu=torch.cuda.get_device_name(0))
    (out / 'scope.json').write_text(json.dumps(spec, indent=2))
    try:
        snapshot = Path(a.snapshot)
        hashes = {}
        if a.verified_checkpoint:
            from checkpoint import verify
            hashes=verify(snapshot,a.verified_checkpoint)
            (out/'verification.json').write_text(json.dumps(dict(
                mode='full rehash against completed receipt, reverse file order',
                receipt_sha256=hashlib.sha256(Path(a.verified_checkpoint).read_bytes()).hexdigest()),indent=2))
        for p in ([] if a.verified_checkpoint else sorted(snapshot.iterdir(),reverse=True)):
            if p.suffix not in {'.json', '.model', '.safetensors'}:
                continue
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(8*1024*1024), b''):
                    h.update(chunk)
            hashes[p.name] = dict(bytes=p.stat().st_size, sha256=h.hexdigest())
            if p.suffix=='.safetensors' and len(p.resolve().name)==64:
                if p.resolve().name!=h.hexdigest():
                    raise ValueError('checkpoint SHA256 differs from content-addressed blob')
        (out / 'checkpoint.json').write_text(json.dumps(hashes, indent=2))
        verify_checkpoint(contract, hashes)
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        ids = tok(PROMPT)['input_ids'][:48]
        if len(ids) != 48:
            raise ValueError('prompt is not exactly 48 tokens')
        (out / 'inputs.json').write_text(json.dumps(dict(input_ids=ids, attention_mask=[1]*48)))
        if contract is not None:
            try:
                from .acquisition_contract import digest
            except ImportError:
                from acquisition_contract import digest
            if digest(dict(input_ids=ids, attention_mask=[1]*48)) != contract['endpoint']['input_digest']:
                raise ValueError('CONTRACT_INPUT_MISMATCH')
        t = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation='eager', device_map='auto', low_cpu_mem_usage=True,
            max_memory={0:int(a.gpu_gib*2**30), 'cpu':int(a.cpu_gib*2**30)},
            offload_state_dict=False)
        model.eval()
        torch.cuda.synchronize()
        load_s = time.perf_counter()-t
        placement = {k:str(v) for k,v in model.hf_device_map.items()}
        (out / 'placement.json').write_text(json.dumps(placement, indent=2))
        if 'disk' in placement.values() or 'cpu' not in placement.values():
            raise ValueError('expected real CPU/GPU split, no steady-state disk')
        if not any(v in {'0','cuda:0'} for v in placement.values()):
            raise ValueError('no GPU-resident modules')
        inp = torch.tensor([ids], device='cuda:0')
        mask = torch.ones_like(inp)
        def generate(n):
            cfg = GenerationConfig(max_new_tokens=n, do_sample=False,
                num_beams=1, use_cache=True, eos_token_id=[],
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                return_dict_in_generate=True, output_logits=True)
            return model.generate(input_ids=inp, attention_mask=mask, generation_config=cfg)
        with torch.inference_mode():
            first_start = time.perf_counter()
            warm = generate(2)
            first_ids = warm.sequences[0, 48:].cpu().tolist()
            first_logits = warm.logits[-1][0].float().cpu()
            torch.cuda.synchronize()
            first_s = time.perf_counter() - first_start
            del warm
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = generate(a.tokens)
            generated = result.sequences[0,48:].cpu().tolist()
            last_logits = result.logits[-1][0].float().cpu()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            capture_start = time.perf_counter()
            logits = torch.stack([x[0].float().cpu() for x in result.logits])
            capture_s = time.perf_counter()-capture_start
        if len(generated)!=a.tokens or logits.shape[0]!=a.tokens:
            raise ValueError('wrong actual generation count')
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite raw logits')
        if logits.argmax(-1).tolist()!=generated:
            raise ValueError('raw logits do not explain greedy tokens')
        if a.tokens == 2 and (first_ids != generated or not torch.equal(first_logits, last_logits)):
            raise ValueError('native first and repeat CPU-visible results differ')
        from endpoint_observation import process_identity
        process_identity(out/'native_process.json')
        torch.save(first_logits, out/'first_logits.pt')
        torch.save(logits, out / 'raw_logits.pt')
        report=dict(status='EXECUTED', qualification='cross-placement check pending',
                    model=a.model, revision=a.revision, generated_ids=generated,
                    load_s=load_s, first_generate_s=first_s, first_generated_ids=first_ids,
                    first_generated_tokens=2, complete_generate_s=elapsed,
                    includes_prefill=True, includes_all_raw_logits_cpu=False,
                    endpoint='CPU generated IDs and final-step last-position FP32 logits',
                    raw_logits_capture_s=capture_s,
                    retains_raw_logits_during_generation=True,
                    generated_tokens=len(generated), eos_disabled=True,
                    max_cuda_allocated=torch.cuda.max_memory_allocated(),
                    max_cuda_reserved=torch.cuda.max_memory_reserved(),
                    parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}))
        (out / 'result.json').write_text(json.dumps(report, indent=2))
        if contract is not None:
            try:
                from .acquisition_contract import seal_prospective_capture
            except ImportError:
                from acquisition_contract import seal_prospective_capture
            seal_prospective_capture(out)
        print(json.dumps(report), flush=True)
    except Exception as e:
        (out / 'error.json').write_text(json.dumps(dict(status='FAILED', error_type=type(e).__name__, error=str(e)), indent=2))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--gpu-gib',type=float,required=True)
    p.add_argument('--cpu-gib',type=float,default=102)
    p.add_argument('--tokens',type=int,default=50)
    p.add_argument('--out',required=True)
    p.add_argument('--verified-checkpoint')
    p.add_argument('--contract')
    p.add_argument('--contract-sha256')
    run(p.parse_args())
