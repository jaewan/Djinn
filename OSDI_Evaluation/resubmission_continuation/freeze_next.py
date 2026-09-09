"""Freeze R9-3/4 identities and resource geometry before dependent acquisition."""
import argparse
import copy
import json
from pathlib import Path
from evidence import REPO, snapshot, seal, verify, write_json, digest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--model', choices=['gpt2', 'opt'], required=True)
    ap.add_argument('--slots', type=int, choices=[1, 2, 3], required=True)
    ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    verify(a.source)
    protocol = json.loads((a.source / 'protocol.json').read_text())
    cases = json.loads((a.source / 'cases.json').read_text())
    from transformers import AutoTokenizer, AutoConfig
    import torch
    if a.model == 'opt':
        identity = dict(name='facebook/opt-30b', revision='ceea0a90ac0f6fae7c2c34bcb40477438c152546',
                        architecture='opt', attention='eager', gpu_dtype='float16', use_cache=False)
        root = Path('/home/anna_yoon/.cache/huggingface/hub/models--facebook--opt-30b/snapshots') / identity['revision']
        tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        config = AutoConfig.from_pretrained(str(root), local_files_only=True)
        for case in cases:
            case['clean_ids'] = tokenizer.encode(case['clean'])
            case['corrupt_ids'] = tokenizer.encode(case['corrupt'])
            ai, bi = tokenizer.encode(' ' + case['a'], add_special_tokens=False), tokenizer.encode(' ' + case['b'], add_special_tokens=False)
            if len(ai) != 1 or len(bi) != 1 or len(case['clean_ids']) != len(case['corrupt_ids']):
                raise ValueError('case tokenization failed; no filtering')
            case.update(a_id=ai[0], b_id=bi[0])
        layers = config.num_hidden_layers
        cuts = [(c + 1) * layers // 12 - 1 for c in protocol['cuts_zero_based']]
        ring_gib = 34.0
    else:
        identity = {**protocol['model'], 'architecture': 'gpt2'}
        root = Path(json.loads((a.source / 'environment.json').read_text())['model_snapshot'])
        config = AutoConfig.from_pretrained(str(root), local_files_only=True)
        layers, cuts = config.n_layer, protocol['cuts_zero_based']
        # Largest GPT-2 block is its embedding/head, 50257*768 fp16 values.
        # Zero resident allowance, exact slots: this really streams every block.
        maximum = ((config.vocab_size * config.n_embd * 2 + 63) // 64) * 64
        ring_gib = maximum * a.slots / 1024**3
    env = {'GENIE_VMU_RING_BUFFER': 'true', 'GENIE_VMU_RING_THRESHOLD': '0',
           'GENIE_VMU_RING_BUFFER_GB': str(ring_gib), 'GENIE_VMU_TEXT_RATIO': '.8',
           'GENIE_VMU_DATA_RATIO': '.15', 'GENIE_VMU_STACK_RATIO': '.05', 'DJINN_RING_REQUIRE_VMU': '1',
           'DJINN_RING_STREAMING_SLOTS': str(a.slots), 'DJINN_RING_SLOT_SIZING': 'exact'}
    protocol.update(schema='r9-streamed-continuation/1', packets=['R9-3' if a.model == 'gpt2' else 'R9-4'],
        authorization='2026-09-07 owner: proceed through the dependent A40 packets, not stop at R9-3',
        scope='Complete-case streaming correctness, not timing or capacity benefit', model=identity, layers=layers,
        cuts_zero_based=cuts, force_streaming=True, worker_environment=env)
    protocol['resources'].update(lifetime='explicit close; automatic idle off; 7200-second lease exceeds bounded run',
                                 transport='normal Djinn public client/worker; trusted observation only')
    if torch.cuda.is_initialized(): raise RuntimeError('freeze initialized CUDA')
    files = [p for p in root.iterdir() if p.name.endswith('.json') and p.name != 'model.safetensors.index.json']
    out = snapshot(a.out, files)
    write_json(out / 'protocol.json', protocol); write_json(out / 'cases.json', cases)
    write_json(out / 'environment.json', {'model_snapshot': str(root), 'cuda_initialized': False,
        'source_scope': str(a.source), 'source_manifest_sha256': digest(a.source / 'manifest.json'),
        'files': [{'path': str(p), 'sha256': digest(p)} for p in files]})
    seal(out); print(json.dumps({'out': str(out), 'model': identity, 'cuts': cuts, 'ring_gib_requested': ring_gib}))


if __name__ == '__main__': main()
