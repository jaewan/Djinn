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
    # Observation /2 adds what the reader needs to bind this layout to the
    # checkpoint's own geometry: which parameters each block claims, the ring's
    # byte ledger, and actual slot spans. Without them a reader can only ask
    # whether *some* block was resident, which an invented two-block inventory
    # satisfies.
    indent = ' ' * 24
    observation = ''.join(indent + line + '\n' for line in [
        'obs["observation_schema"] = "capacity-public-worker-observation/2"',
        'obs["physical_blocks"] = [dict(name=b.block_name, bytes=b.total_bytes, '
        'resident=b.is_resident, pinned=bool(b.host_buffer is not None and '
        'b.host_buffer.is_pinned()), param_names=sorted(b.param_names)) for b in reg.blocks]',
        'obs["ring_capacity_bytes"] = mgr_.ring_buffer.buffer.numel()',
        'obs["streaming_layout"] = dict(reg.streaming_layout)',
        'obs["ring_slots"] = [dict(slot_id=s.slot_id, offset=s.offset, '
        'capacity_bytes=s.capacity_bytes) for s in reg.streaming_slots]',
        'obs["buffer_start_offset"] = reg.buffer_start_offset',
        'obs["buffer_end_offset"] = reg.buffer_end_offset',
        'obs["registration_total_bytes"] = reg.total_bytes',
        # Bounded backing claims its staging is a constant of ring geometry;
        # record the pool so a reader can check that rather than trust it.
        'obs["staging_pool"] = [dict(bytes=int(b.numel()), pinned=bool(b.is_pinned())) '
        'for b in (getattr(mgr_.streamer, "_staging_pool", None) or [])]',
    ])
    server = replace_once(server, indent + 'allocs = reg.layer_allocations.values()',
                          observation + indent + 'allocs = reg.layer_allocations.values()')
    compile(client, '<qualified-client>', 'exec')
    compile(server, '<qualified-server>', 'exec')
    return client, server


def run(a):
    from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
    from measurement_protocol import ExperimentConfig
    from OSDI_Evaluation.resubmission_replay.capacity_a40.checkpoint import verify, inventory
    from transformers import AutoTokenizer
    from OSDI_Evaluation.resubmission_replay.capacity_a40.run import PROMPT
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    if not 1 <= a.tokens <= 50 or a.ring_gib not in (0.5, 34.0):
        raise ValueError('only frozen tiny/actual70B readiness configurations supported')
    hashes = verify(a.snapshot, a.verified_checkpoint)
    (out/'checkpoint.json').write_text(json.dumps(hashes, indent=2))
    # Per-tensor geometry read from the just-rehashed blobs, so the reader has
    # an expectation that does not originate in the runtime it is checking.
    (out/'checkpoint_inventory.json').write_text(
        json.dumps(inventory(a.snapshot), indent=2, sort_keys=True))
    ids = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)(PROMPT)['input_ids'][:48]
    if len(ids) != 48: raise ValueError('P48 required')
    (out/'inputs.json').write_text(json.dumps(dict(input_ids=ids, attention_mask=[1]*48)))
    if a.host_backing not in ('pinned', 'bounded'):
        raise ValueError("host backing must be 'pinned' or 'bounded'")
    env = dict(GENIE_VMU_RING_BUFFER='true', GENIE_VMU_RING_THRESHOLD='0',
        GENIE_VMU_RING_BUFFER_GB=str(a.ring_gib), GENIE_VMU_TEXT_RATIO='0.85',
        GENIE_VMU_DATA_RATIO='0.10', GENIE_VMU_STACK_RATIO='0.05',
        DJINN_RING_REQUIRE_VMU='1', DJINN_RING_STREAMING_SLOTS='2',
        DJINN_RING_SLOT_SIZING='exact',
        # Frozen in the capture's scope: the host-memory policy is part of what
        # a capacity result costs, not an invisible default.
        DJINN_RING_HOST_BACKING=a.host_backing)
    if a.execution_budget_s is not None:
        # Ordinary EXECUTE_MODEL otherwise meets a 300 s default twice over.
        # Disclosed in scope.json with everything else; absent leaves defaults.
        if not (a.execution_budget_s > 0):
            raise ValueError('execution budget must be positive')
        env['DJINN_MODEL_EXECUTION_TIMEOUT_S'] = str(a.execution_budget_s)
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
        # A second identical request in a fresh session. One correct token cycle
        # does not show that the placement survives its own first pass: streamed
        # slots are reused, and the model cache is asked for this fingerprint a
        # second time. Still correctness only, never a latency sample.
        repeat = worker._request(dict(input_ids=ids, max_new_tokens=a.tokens,
            stop_on_eos=False, session_id='qualification-repeat-' + str(time.time_ns())))
        (out/'result_repeat.json').write_text(json.dumps(repeat, indent=2, allow_nan=False))
        observations = worker.worker_observations()
        (out/'worker_observations.json').write_text(json.dumps([json.loads(x) for x in observations], indent=2))
        (out/'client_identity.json').write_text(json.dumps(worker.client_info, indent=2))
        for label, r in [('first', result), ('repeat', repeat)]:
            if 'error' in r or r.get('session_closed') is not True:
                raise ValueError(f'{label} public generation or close failed')
            if r.get('generated_token_count') != a.tokens:
                raise ValueError(f'{label} actual generated count mismatch')
        print(json.dumps(dict(status='ACQUIRED_NOT_YET_QUALIFIED', tokens=a.tokens)), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['snapshot','model','revision','verified-checkpoint','out']: p.add_argument('--'+k, required=True)
    p.add_argument('--ring-gib', type=float, required=True)
    p.add_argument('--tokens', type=int, default=4)
    p.add_argument('--host-backing', default='pinned', choices=['pinned', 'bounded'])
    p.add_argument('--execution-budget-s', type=float, default=None)
    run(p.parse_args())
