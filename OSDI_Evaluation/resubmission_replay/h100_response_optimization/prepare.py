"""CPU-only preparation for one explicitly qualified response variant."""
import argparse
from pathlib import Path
from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import support, protocol
from .run import validate

def prepare(pilot,qualification,audit,variant,out):
    pilot,qualification,audit,out=[Path(p).resolve() for p in (pilot,qualification,audit,out)]
    ag=support.read_json(pilot); ref=ag['reference_identity']
    done=support.read_json(audit/'completion.json')
    if not done.get('accepted') or done.get('arm')!='djinn' or done.get('mode')!='qualify':
        raise ValueError('fresh accepted Djinn qualification required')
    spec={'schema':'h100-response-optimization/1','variant':variant,'arm':'djinn','ag_spec':ag,
        'selected_cuts':[1,39],'warmup_cuts':[10],'diagnostic_mode':'spans',
        'qualification_capture':str(qualification),'qualification_manifest_sha256':protocol.digest(qualification/'manifest.json'),
        'qualification_audit':str(audit),'qualification_audit_manifest_sha256':protocol.digest(audit/'manifest.json'),
        'reference_capture':ref['native_capture'],'reference_manifest_sha256':ref['native_manifest_sha256']}
    validate(spec)
    with out.open('x') as stream:
        import json
        json.dump(spec,stream,indent=2);stream.write('\n')
    return spec

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pilot','qualification','audit','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--variant',choices=['original','bounded_response'],required=True)
    a=p.parse_args();prepare(a.pilot,a.qualification,a.audit,a.variant,a.out)
