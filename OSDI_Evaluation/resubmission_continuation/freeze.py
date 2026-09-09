"""R9-0: freeze protocol/tokenized cases/source; no model weights or CUDA."""
import argparse
import json
from pathlib import Path
import platform
import sys

from evidence import HERE, REPO, digest, seal, snapshot, write_json
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    import torch
    import transformers
    from OSDI_Evaluation.resubmission_pilot.native_quality import cases
    protocol = json.loads((HERE / 'protocol.json').read_text())
    if (platform.python_version(), torch.__version__, transformers.__version__) != ('3.11.0', '2.8.0+cu128', '4.44.2'):
        raise RuntimeError('environment differs from frozen protocol')
    identity = protocol['model']
    root = Path('/home/anna_yoon/.cache/huggingface/hub/models--gpt2/snapshots') / identity['revision']
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    extras = [root / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt') if (root / name).is_file()]
    out = snapshot(a.out, extras)
    rows = []
    for c in cases():
        clean, corrupt = tokenizer.encode(c['clean']), tokenizer.encode(c['corrupt'])
        ai, bi = tokenizer.encode(' ' + c['a']), tokenizer.encode(' ' + c['b'])
        if len(clean) != len(corrupt) or len(ai) != 1 or len(bi) != 1:
            raise RuntimeError('fixture alignment failure; do not filter case')
        rows.append(dict(c, clean_ids=clean, corrupt_ids=corrupt, a_id=ai[0], b_id=bi[0]))
    if [r['id'] for r in rows] != protocol['case_ids'] or torch.cuda.is_initialized():
        raise RuntimeError('case set or CPU boundary violated')
    write_json(out / 'cases.json', rows)
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
               transformers=transformers.__version__, cuda_initialized=False, model_snapshot=str(root),
               tokenizer_files=[{'path': str(p), 'sha256': digest(p)} for p in extras]))
    seal(out)
    print(json.dumps({'packet': 'R9-0', 'cases': len(rows), 'out': str(out), 'cuda_initialized': False}))


if __name__ == '__main__':
    main()
