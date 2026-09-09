"""Rerun the existing KV mechanics harness, not a new KV application search."""
import argparse
import importlib.util
import json
from pathlib import Path
import traceback
from evidence import REPO, snapshot, seal, digest, write_json


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    source = REPO / 'OSDI_Evaluation/resubmission_document_analysis/public_path_qualification.py'
    old = REPO / 'artifacts/resubmission/20260906T010139Z/manifest.json'
    fixture = source.parent / 'fixture.json'
    out = snapshot(a.out, [source, fixture, source.parent / 'workload.py', old])
    specification = importlib.util.spec_from_file_location('existing_kv_qualification', source)
    module = importlib.util.module_from_spec(specification); specification.loader.exec_module(module)
    frozen = json.loads(old.read_text())
    if (module.MODEL, module.REVISION) != (frozen['model'], frozen['revision']): raise ValueError('KV fixture checkpoint changed')
    args = argparse.Namespace(control_port=15990, data_port=15991, out=out / 'raw',
        g=frozen['g'], prompt_ids=json.dumps(frozen['prompt_ids']), i_have_gpu_approval=True, preflight=False)
    report = {'fixture_source': str(old), 'fixture_sha256': digest(old), 'harness_sha256': digest(source),
        'scope': 'existing public KV/pending-token/lifecycle correctness on the combined build; no application or capacity claim'}
    code = 2
    try:
        code, observations = module.passive_preflight(args)
        if code: raise RuntimeError(observations)
        code = module.run_qualification(args, observations)
        report['verdicts'] = json.loads((out / 'raw/verdicts.json').read_text())
        report['qualified'] = code == 0 and bool(report['verdicts']) and all(v[0] == 'PASS' for v in report['verdicts'].values())
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc(), qualified=False)
    finally:
        write_json(out / 'result.json', report); seal(out)
    print(json.dumps(report), flush=True)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
