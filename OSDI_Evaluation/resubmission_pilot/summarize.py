"""Recompute final bounded results; no aggregation of failed exploratory arms."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from native_quality import DATA
from reduce import incumbent_structure, quality_summary, require, wire_summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    native=json.loads((root/'c2_native_bf16_attempt1/result.json').read_text())
    require(hashlib.sha256(DATA.read_bytes()).hexdigest()==native['dataset_sha256'],'dataset drift')
    out={'c2':quality_summary(native,json.loads(DATA.read_text())),'c3':[]}
    for arm in ['djinn','actor','actor_bundled']:
        for rep in [1,2]:
            r=wire_summary(root/f'c3_isolated_{arm}_r{rep}',root/'c3_native_sdpa')
            require(r['exclusive_host'],'final cost run lacks exclusive host lock')
            out['c3'].append(dict(rep=rep,**r))
    mp=root/'incumbent_mp_restart';r=json.loads((mp/'result.json').read_text())
    out['incumbent']=incumbent_structure(r,native)
    status=json.loads(mp.with_suffix('.status.json').read_text())
    require(status['returncode']==0 and not status['failure'] and not status['final_gpu_census'],'incumbent shutdown/run failed')
    for line in mp.with_suffix('.census.jsonl').read_text().splitlines():
        require(not json.loads(line)['foreign'],'incumbent GPU contamination')
    log=mp.with_suffix('.log').read_text();serverlog=(mp/'lmcache_server.log').read_text()
    require(log.count('Initializing a V1 LLM engine')==2,'two engine constructions not observed')
    require(serverlog.count('Retrieved 1280 tokens')>=2 and 'Stored 1280 tokens' in serverlog,'external server transfer evidence absent')
    out['incumbent']['new_worker_ids']=sorted(set(re.findall(r'\(EngineCore pid=(\d+)\)',log)))
    require(len(out['incumbent']['new_worker_ids'])==2,'engine process replacement not observed')
    out['reducer_sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('reduce.py')]}
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
