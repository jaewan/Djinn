#!/usr/bin/env python3
"""Drive the unsupported-generation-input guard through real client serialization.

Uses the existing public arm, adding only request-controlled optional input
tensors in the diagnostic client. No production serializer or server substitute.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import djinn_public_arm as public
from measurement_protocol import ExperimentConfig
from ring_layout_pilot import preflight, capture_source, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    preflight((15994, 15995))
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    hashes = capture_source(a.out)
    src = Path(__file__).resolve()
    dst = a.out/'executed_source'/src.name
    shutil.copyfile(src, dst)
    hashes[str(src)] = digest(src)
    needle = 'out = await mgr.execute_model(model, {"input_ids": ids}, hints=hints,'
    replacement = '''for key in ("top_p", "num_beams"):
        if key in req:
            hints[key] = req[key]
    generation_inputs = {"input_ids": ids}
    for key in ("attention_mask", "position_ids", "cache_position"):
        if key in req:
            generation_inputs[key] = torch.tensor(req[key])
    out = await mgr.execute_model(model, generation_inputs, hints=hints,'''
    assert public.CLIENT_CODE.count(needle) == 1
    public.CLIENT_CODE = public.CLIENT_CODE.replace(needle, replacement)
    (a.out/'client_program.py').write_text(public.CLIENT_CODE)
    (a.out/'worker_program.py').write_text(public.SERVER_CODE)
    cfg = ExperimentConfig()
    arm = public.DjinnPublicPathArm('facebook/opt-125m', cfg,
        revision='27dcfa74d334bc871f3234de431e71c6eeba5dd6', ghost=True,
        control_port=15994, data_port=15995, log_dir=a.out/'logs')
    records = []
    manifest = dict(status='RUNNING', argv=sys.argv, source_sha256=hashes,
                    scope='wire rejection and unchanged unpadded generation, not timing')
    try:
        arm.load_model()
        manifest['client'] = arm.client_info
        cases = [{}, {'attention_mask': [[0, 1, 1]]}, {'attention_mask': [[1, 1, 1]]},
                 {'position_ids': [[8, 9, 10]]}, {'cache_position': [8, 9, 10]},
                 {'top_p': 0.9}, {'top_p': 0.0}, {'num_beams': 4}, {'num_beams': 0}, {}]
        for i, optional in enumerate(cases):
            req = dict(input_ids=[2, 133, 1540], max_new_tokens=2,
                       session_id=f'input-scope-{i}-{time.time_ns()}', **optional)
            reply = arm._request(req)
            records.append(dict(request=req, reply=reply))
            (a.out/'replies.json').write_text(json.dumps(records, indent=2))
            if optional:
                code = ('GENERATION_OPTION_UNSUPPORTED'
                        if 'top_p' in optional or 'num_beams' in optional
                        else 'GENERATION_INPUT_UNSUPPORTED')
                assert code in json.dumps(reply), reply
                assert next(iter(optional)) in json.dumps(reply), reply
            else:
                assert reply.get('contract_present') and reply.get('generated_token_count') == 2, reply
                assert reply.get('session_closed') is True, reply
        assert records[0]['reply']['generated_ids'] == records[-1]['reply']['generated_ids']
        manifest['status'] = 'PASS'
    except BaseException as exc:
        manifest['status'] = 'FAIL'
        manifest['error'] = repr(exc)
        raise
    finally:
        arm.close()
        manifest['source_drift'] = [p for p, h in hashes.items() if digest(public.REPO/p) != h]
        if manifest['source_drift']:
            manifest['status'] = 'INVALID_SOURCE_DRIFT'
        (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
        inventory = {str(p.relative_to(a.out)): digest(p) for p in a.out.rglob('*') if p.is_file()}
        (a.out/'SHA256.json').write_text(json.dumps(inventory, indent=2))
    print(manifest['status'])
    return 0 if manifest['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
