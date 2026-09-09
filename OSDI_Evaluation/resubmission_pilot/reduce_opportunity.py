"""Independent R8 reduction. Preserve failed native gates alongside controls."""
import argparse
import json
from pathlib import Path
import re

from native_quality import DATA
from opportunity_screen import CONFIG, REFERENCE, digest, geometry, validate_reference, verify_reference_seal
from incumbent_residency_probe import assess_rows


def reduce(root):
    verify_reference_seal()
    ref=json.loads(REFERENCE.read_text());data=json.loads(DATA.read_text())
    all_rows=validate_reference(ref,data)
    refs=[r for r in all_rows if r['id']==all_rows[0]['id']]
    cold_path=root/'cold_control_attempt1/result.json'
    cold=json.loads(cold_path.read_text())
    if not cold['completed'] or len(cold['rows'])!=len(refs):
        raise ValueError('cold control did not execute the complete fixed conversation')
    engine_refs=[]
    for c,r in zip(cold['rows'],refs,strict=True):
        if (c['id'],c['turn'],c['prompt_ids'])!=(r['id'],r['turn'],r['prompt_ids']):
            raise ValueError('cold control input/identity changed')
        if not c['generated_ids'] or c['num_cached_tokens']!=0:
            raise ValueError('cold control empty or reused cached input')
        engine_refs.append(dict(r,generated_ids=c['generated_ids']))
    result=dict(reference_sha256=digest(REFERENCE),cold_control_sha256=digest(cold_path),
                geometry=geometry(all_rows,json.loads(CONFIG.read_text())),arms={})
    for chunk in (256,16):
        path=root/f'chunk{chunk}_attempt1/result.json'
        capture=json.loads(path.read_text())
        if capture['chunk_size']!=chunk or capture['reference_sha256']!=digest(REFERENCE):
            raise ValueError('probe configuration/reference changed')
        if capture['engine_config']!=cold['engine_config']:
            raise ValueError('cold/restored engine configurations differ')
        rows=capture['rows']
        # This second control is explicitly NOT a replacement for native parity.
        engine=assess_rows(rows,engine_refs,chunk)
        native_matches=[a['generated_ids']==b['generated_ids'] for a,b in zip(rows,refs,strict=True)]
        log=path.parent/'lmcache_server.log';text=log.read_text()
        retrieved=[int(s) for s in re.findall(r'Retrieved (\d+) tokens',text)]
        stored=[int(s) for s in re.findall(r'Stored (\d+) tokens',text)]
        if retrieved!=engine['observed_cached_tokens'][1:]:
            raise ValueError('server retrieval log disagrees with per-request external counters')
        tails=[]
        for previous,row in zip(refs,rows[1:]):
            tails.append(len(previous['prompt_ids'])+len(previous['generated_ids'])-1-row['num_cached_tokens'])
        result['arms'][str(chunk)]=dict(capture_sha256=digest(path),server_log_sha256=digest(log),
            native_matches=native_matches,native_gate='PASS' if all(native_matches) else 'FAIL',
            same_engine_restore_control=engine,old_prefix_tail_tokens=tails,
            logged_stored_tokens=stored,logged_retrieved_tokens=retrieved,
            note='logs count logical token transfers; not measured physical bus bytes or steady-state performance')
    result['cold_native_matches']=[a['generated_ids']==b['generated_ids'] for a,b in zip(cold['rows'],refs,strict=True)]
    result['scientific_decision']='Not computed by this reducer; see the source-linked research judgment in RESULTS_R8.md.'
    result['scope']='No Djinn-vs-incumbent latency, useful goodput, application-quality improvement or universal impossibility claim.'
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    result=reduce(a.root)
    with a.out.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='geometry'},indent=2))


if __name__=='__main__':main()
