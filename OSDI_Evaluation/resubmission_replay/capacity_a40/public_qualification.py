"""Bounded public generation acquisition; separate from archived capacity arms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def output_record(result):
    """Capture the real decoded result, never a second model forward."""
    import torch
    logits = result if torch.is_tensor(result) else (
        result.get('logits') if isinstance(result, dict) else getattr(result, 'logits', None))
    if not torch.is_tensor(logits) or logits.device.type != 'cpu':
        raise ValueError('complete CPU logits required')
    if logits.ndim != 3 or logits.shape[0] != 1 or min(logits.shape) <= 0:
        raise ValueError('expected single-batch generation logits')
    if not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
        raise ValueError('finite floating logits required')
    return dict(schema='capacity-public-final-logits/1', logits_shape=list(logits.shape),
                logits_dtype=str(logits.dtype), logits_last=logits[0, -1].float().tolist())


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('inherited adapter changed; requalify explicit insertion')
    return source.replace(old, new, 1)


def adapted_sources(arm):
    # Checked, process-local extension. Archived harness source is not edited.
    client = replace_once(arm.CLIENT_CODE, '    g = (metrics or {}).get("generation") or {}',
        '    from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import output_record\n'
        '    final = output_record(_res)\n    g = (metrics or {}).get("generation") or {}')
    client = replace_once(client, '    return {"elapsed_ms": elapsed_ms, "session_closed": session_closed,',
        '    return {**final, "elapsed_ms": elapsed_ms, "session_closed": session_closed,')
    server = replace_once(arm.SERVER_CODE, 'ServerConfig(node_id="capacity-public-arm",',
        'ServerConfig(node_id="capacity-public-arm", registration_dtype="float16", '
        'registration_attention_implementation="eager",')
    server = replace_once(server, '                        allocs = reg.layer_allocations.values()',
        '                        obs["physical_blocks"] = [dict(name=b.block_name, bytes=b.total_bytes, '
        'resident=b.is_resident, pinned=bool(b.host_buffer is not None and b.host_buffer.is_pinned())) '
        'for b in reg.blocks]\n                        obs["ring_capacity_bytes"] = mgr_.ring_buffer.buffer.numel()\n'
        '                        allocs = reg.layer_allocations.values()')
    compile(client, '<qualified-client>', 'exec')
    compile(server, '<qualified-server>', 'exec')
    return client, server


def run(a):
    from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
    from measurement_protocol import ExperimentConfig
    from OSDI_Evaluation.resubmission_replay.capacity_a40.checkpoint import verify
    from transformers import AutoTokenizer
    from OSDI_Evaluation.resubmission_replay.capacity_a40.run import PROMPT
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    if not 1 <= a.tokens <= 50 or a.ring_gib not in (0.5, 34.0):
        raise ValueError('only frozen tiny/actual70B readiness configurations supported')
    hashes = verify(a.snapshot, a.verified_checkpoint)
    (out/'checkpoint.json').write_text(json.dumps(hashes, indent=2))
    ids = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)(PROMPT)['input_ids'][:48]
    if len(ids) != 48: raise ValueError('P48 required')
    (out/'inputs.json').write_text(json.dumps(dict(input_ids=ids, attention_mask=[1]*48)))
    env = dict(GENIE_VMU_RING_BUFFER='true', GENIE_VMU_RING_THRESHOLD='0',
        GENIE_VMU_RING_BUFFER_GB=str(a.ring_gib), GENIE_VMU_TEXT_RATIO='0.85',
        GENIE_VMU_DATA_RATIO='0.10', GENIE_VMU_STACK_RATIO='0.05',
        DJINN_RING_REQUIRE_VMU='1', DJINN_RING_STREAMING_SLOTS='2',
        DJINN_RING_SLOT_SIZING='exact')
    os.environ.update(env)
    arm.CLIENT_CODE, arm.SERVER_CODE = adapted_sources(arm)
    import torch, transformers
    scope = dict(vars(a), schema='capacity-public-qualification/1', env=env,
        input_ids=ids, torch=torch.__version__, transformers=transformers.__version__,
        performance_qualified=False, numerical_rule='exact IDs and bit-exact final logits; no tolerance retuning')
    (out/'scope.json').write_text(json.dumps(scope, indent=2))
    sources = out/'executed_source'; sources.mkdir()
    manifest = {}
    paths = list((REPO/'djinn').rglob('*.py')) + list(Path(__file__).parent.glob('*.py'))
    paths += [Path(arm.__file__), REPO/'OSDI_Evaluation/capacity_rebase/measurement_protocol.py']
    for path in paths:
        rel = path.relative_to(REPO); dest = sources/rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest); manifest[str(rel)] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (out/'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'client_executed.py').write_text(arm.CLIENT_CODE)
    (out/'server_executed.py').write_text(arm.SERVER_CODE)
    cfg = ExperimentConfig(); cfg.prompt_tokens = 48; cfg.generated_tokens = a.tokens
    worker = arm.DjinnPublicPathArm(a.model, cfg, revision=a.revision,
        control_port=15990, data_port=15991, ghost=True, log_dir=out/'logs')
    try:
        worker.load_model()
        # Short correctness request only: cold registration is deliberately not a latency result.
        result = worker._request(dict(input_ids=ids, max_new_tokens=a.tokens,
            stop_on_eos=False, session_id='qualification-' + str(time.time_ns())))
        (out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        observations = worker.worker_observations()
        (out/'worker_observations.json').write_text(json.dumps([json.loads(x) for x in observations], indent=2))
        (out/'client_identity.json').write_text(json.dumps(worker.client_info, indent=2))
        if 'error' in result or result.get('session_closed') is not True:
            raise ValueError('public generation or close failed')
        if result.get('generated_token_count') != a.tokens:
            raise ValueError('actual generated count mismatch')
        print(json.dumps(dict(status='ACQUIRED_NOT_YET_QUALIFIED', tokens=a.tokens)), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['snapshot','model','revision','verified-checkpoint','out']: p.add_argument('--'+k, required=True)
    p.add_argument('--ring-gib', type=float, required=True)
    p.add_argument('--tokens', type=int, default=4)
    run(p.parse_args())
