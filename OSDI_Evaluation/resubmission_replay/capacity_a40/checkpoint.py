"""Fully rehash a checkpoint against a prior receipt; metadata is not identity."""
import hashlib
import json
from pathlib import Path


def verify(snapshot, receipt):
    snapshot,receipt=Path(snapshot),Path(receipt)
    expected=json.loads(receipt.read_text())
    paths={p.name:p for p in snapshot.iterdir() if p.suffix in {'.json','.model','.safetensors'}}
    if set(paths)!=set(expected):raise ValueError('checkpoint file set changed')
    for name,p in sorted(paths.items(),reverse=True):
        stat=p.stat();entry=expected[name]
        if stat.st_size!=entry['bytes']:
            raise ValueError('checkpoint size changed')
        digest=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):
                digest.update(chunk)
        if digest.hexdigest()!=entry['sha256']:
            raise ValueError('checkpoint digest mismatch')
        if p.suffix=='.safetensors':
            if not p.is_symlink() or p.resolve().name!=entry['sha256']:
                raise ValueError('unverified content-addressed weight blob')
    return expected
