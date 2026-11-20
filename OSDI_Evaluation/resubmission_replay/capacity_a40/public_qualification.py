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


def close_succeeded(response, owner):
    """A nonempty error dictionary is not a successful lifetime drain."""
    return (isinstance(response, dict) and response.get('status') == 'success'
            and response.get('session_id') == owner)


def adapted_sources(arm, physical_capture=None):
    # Checked, process-local extension. Archived harness source is not edited.
    client = replace_once(arm.CLIENT_CODE, '    g = (metrics or {}).get("generation") or {}',
        '    from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import output_record\n'
        '    final = output_record(_res)\n    g = (metrics or {}).get("generation") or {}')
    client = replace_once(client, '    return {"elapsed_ms": elapsed_ms, "session_closed": session_closed,',
        '    return {**final, "elapsed_ms": elapsed_ms, "session_closed": session_closed,')
    client = replace_once(client, '    hints = {"use_generate": True,',
                          '    hints = {"epoch": 1, "use_generate": True,')
    client = replace_once(client, '        fh = {"use_generate": False,',
                          '        fh = {"epoch": 1, "use_generate": False,')
    client = replace_once(client, 'await djinn.close_session_async(fh["session_id"])',
                          'await djinn.close_session_async(fh["session_id"], epoch=1)')
    client = replace_once(client,
        '        session_closed = bool(await djinn.close_session_async(hints["session_id"]))',
        '        from OSDI_Evaluation.resubmission_replay.capacity_a40.public_qualification import close_succeeded\n'
        '        session_closed = close_succeeded(await djinn.close_session_async(hints["session_id"], epoch=1), hints["session_id"])')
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
        'obs["observation_schema"] = "capacity-public-worker-observation/3"',
        # The inherited display field truncates the fingerprint to eight
        # characters. Acquisition identity must retain the complete ring ID.
        'obs["fingerprint"] = mgr_.model_id',
        'obs["placement_identity"] = dict(getattr(reg, "placement_identity", {}) or {})',
        'from djinn.backend.runtime.host_memory import get_host_memory_budget',
        'obs["host_payload_budget"] = get_host_memory_budget().snapshot()',
        'from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import model_semantics',
        'obs["runtime_parameter_groups"] = model_semantics(mgr_.model)["parameter_groups"]',
        'resident_names_ = {n for b in reg.blocks if b.is_resident for n in b.param_names}',
        'runtime_tensors_ = dict(mgr_.model.named_parameters(remove_duplicate=False))',
        'runtime_tensors_.update(dict(mgr_.model.named_buffers(remove_duplicate=False)))',
        'obs["resident_tensor_spans"] = [dict(name=n, offset=runtime_tensors_[n].data_ptr() - mgr_.ring_buffer.buffer.data_ptr(), '
        'expected_offset=reg.layer_allocations[n].offset, bytes=runtime_tensors_[n].numel() * runtime_tensors_[n].element_size()) '
        'for n in sorted(resident_names_)]',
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
    if physical_capture is not None:
        root = Path(physical_capture).resolve()
        server = ('from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import install_observer\n'
                  f'install_observer({str(root/"physical_expected.json")!r}, '
                  f'{str(root/"physical_use.jsonl")!r}, {str(root/"physical_control")!r})\n') + server
    observer = 'from OSDI_Evaluation.resubmission_replay.capacity_a40.endpoint_observation import '
    client = replace_once(client, 'mgr = get_model_manager()', (
        observer + 'observe_registration, process_identity\n'
        'mgr = get_model_manager()\nregistration_samples = []\n'
        'observe_registration(mgr, registration_samples)'))
    client = replace_once(client, '    final = output_record(_res)', (
        '    final = output_record(_res)\n'
        '    final["registration_calls"] = registration_samples.copy()\n'
        '    registration_samples.clear()\n'
        '    if "DJINN_ENDPOINT_CAPTURE" in os.environ:\n'
        '        process_identity(os.path.join(os.environ["DJINN_ENDPOINT_CAPTURE"], "client_process.json"))'))
    server = replace_once(server, '                print("WORKER_DTYPE="', (
        '                if "DJINN_ENDPOINT_CAPTURE" in os.environ:\n'
        '                    ' + observer + 'process_identity\n'
        '                    process_identity(os.path.join(os.environ["DJINN_ENDPOINT_CAPTURE"], "worker_process.json"))\n'
        '                print("WORKER_DTYPE="'))
    compile(client, '<qualified-client>', 'exec')
    if os.environ.get('DJINN_OWNERSHIP_TRACE'):
        client = replace_once(client, 'observe_registration(mgr, registration_samples)',
            'observe_registration(mgr, registration_samples)\n'
            'from OSDI_Evaluation.resubmission_replay.capacity_a40.ownership_observer import install_client\n'
            'install_client(mgr)')
        compile(client, '<observed-client>', 'exec')
        server = ('from OSDI_Evaluation.resubmission_replay.capacity_a40.ownership_observer '
                  'import install\ninstall()\n' + server)
    compile(server, '<qualified-server>', 'exec')
    return client, server


def run(a):
    from OSDI_Evaluation.capacity_rebase import djinn_public_arm as arm
    from measurement_protocol import ExperimentConfig
    from OSDI_Evaluation.resubmission_replay.capacity_a40.checkpoint import verify, inventory
    from transformers import AutoTokenizer
    from OSDI_Evaluation.resubmission_replay.capacity_a40.run import PROMPT
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    physical_use = bool(getattr(a, 'physical_use', False))
    profile = bool(getattr(a, 'service_profile', False))
    if physical_use and profile:
        raise ValueError('physical-use and service-profile require separate workers')
    from OSDI_Evaluation.resubmission_replay.capacity_a40.acquisition_contract import (
        runner_contract, verify_checkpoint, public_host_environment)
    contract = runner_contract(a, 'public', out)
    if physical_use and (a.ring_gib != 0.5 or a.host_backing != 'bounded' or a.tokens != 4):
        raise ValueError('physical-use gate is frozen to Tiny P48/G4 bounded backing')
    if not 1 <= a.tokens <= 50 or a.ring_gib not in (0.5, 34.0):
        raise ValueError('only frozen tiny/actual70B readiness configurations supported')
    hashes = verify(a.snapshot, a.verified_checkpoint)
    verify_checkpoint(contract, hashes)
    (out/'checkpoint.json').write_text(json.dumps(hashes, indent=2))
    # Per-tensor geometry read from the just-rehashed blobs, so the reader has
    # an expectation that does not originate in the runtime it is checking.
    (out/'checkpoint_inventory.json').write_text(
        json.dumps(inventory(a.snapshot), indent=2, sort_keys=True))
    ids = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)(PROMPT)['input_ids'][:48]
    if len(ids) != 48: raise ValueError('P48 required')
    (out/'inputs.json').write_text(json.dumps(dict(input_ids=ids, attention_mask=[1]*48)))
    if contract is not None:
        from OSDI_Evaluation.resubmission_replay.capacity_a40.acquisition_contract import digest
        if digest(dict(input_ids=ids, attention_mask=[1]*48)) != contract['endpoint']['input_digest']:
            raise ValueError('CONTRACT_INPUT_MISMATCH')
    if a.host_backing not in ('pinned', 'bounded'):
        raise ValueError("host backing must be 'pinned' or 'bounded'")
    env = dict(DJINN_DEPLOYMENT_PROFILE='model-v1', DJINN_REQUEST_LIFETIME_V1='1',
        DJINN_SERIALIZE_GPU_EXECUTION='1',
        GENIE_VMU_RING_BUFFER='true', GENIE_VMU_RING_THRESHOLD='0',
        GENIE_VMU_RING_BUFFER_GB=str(a.ring_gib), GENIE_VMU_TEXT_RATIO='0.85',
        GENIE_VMU_DATA_RATIO='0.10', GENIE_VMU_STACK_RATIO='0.05',
        DJINN_RING_REQUIRE_VMU='1', DJINN_RING_STREAMING_SLOTS='2',
        DJINN_RING_SLOT_SIZING='exact',
        DJINN_RING_RESIDENT_ALIASES=getattr(a, 'resident_aliases', 'separate'),
        # Frozen in the capture's scope: the host-memory policy is part of what
        # a capacity result costs, not an invisible default.
        DJINN_RING_HOST_BACKING=a.host_backing)
    if contract is not None:
        os.environ.pop('DJINN_HOST_PAYLOAD_LIMIT_BYTES', None)
        env.update(public_host_environment(contract))
    if a.execution_budget_s is not None:
        # Ordinary EXECUTE_MODEL otherwise meets a 300 s default twice over.
        # Disclosed in scope.json with everything else; absent leaves defaults.
        if not (a.execution_budget_s > 0):
            raise ValueError('execution budget must be positive')
        env['DJINN_MODEL_EXECUTION_TIMEOUT_S'] = str(a.execution_budget_s)
    os.environ.update(env)
    if physical_use or contract is not None:
        from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import checkpoint_tensor_digests
        expected = checkpoint_tensor_digests(a.snapshot)
        if contract is not None:
            from OSDI_Evaluation.resubmission_replay.capacity_a40.alias_evidence import derive_semantics, qualify
            permission, expected = qualify(derive_semantics(a.snapshot), expected)
            (out/'alias_permission.json').write_text(json.dumps(permission, indent=2))
        (out/'physical_expected.json').write_text(json.dumps(expected, indent=2))
    arm.CLIENT_CODE, arm.SERVER_CODE = adapted_sources(arm, out if physical_use else None)
    if profile:
        from OSDI_Evaluation.resubmission_replay.capacity_a40.service_profile import adapted_profile_sources
        arm.CLIENT_CODE, arm.SERVER_CODE = adapted_profile_sources(arm.CLIENT_CODE, arm.SERVER_CODE, out)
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
        os.environ['DJINN_ENDPOINT_CAPTURE'] = str(out.resolve())
        worker.load_model()
        (out/'setup.json').write_text(json.dumps(dict(
            worker_and_ghost_client_ready_ms=worker.load_time_ms,
            first_registration_in_request=True), indent=2))
        # Short correctness request only: cold registration is deliberately not a latency result.
        first_start = time.monotonic_ns()
        result = worker._request(dict(input_ids=ids, max_new_tokens=a.tokens,
            stop_on_eos=False, session_id='qualification-' + str(time.time_ns())))
        first_end = time.monotonic_ns()
        (out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        # A second identical request in a fresh session. One correct token cycle
        # does not show that the placement survives its own first pass: streamed
        # slots are reused, and the model cache is asked for this fingerprint a
        # second time. Still correctness only, never a latency sample.
        repeat_start = time.monotonic_ns()
        repeat = worker._request(dict(input_ids=ids, max_new_tokens=a.tokens,
            stop_on_eos=False, session_id='qualification-repeat-' + str(time.time_ns())))
        repeat_end = time.monotonic_ns()
        (out/'result_repeat.json').write_text(json.dumps(repeat, indent=2, allow_nan=False))
        (out/'request_envelopes.json').write_text(json.dumps([
            dict(label='first', start_ns=first_start, end_ns=first_end),
            dict(label='repeat', start_ns=repeat_start, end_ns=repeat_end)], indent=2))
        observations = worker.worker_observations()
        (out/'worker_observations.json').write_text(json.dumps([json.loads(x) for x in observations], indent=2))
        (out/'client_identity.json').write_text(json.dumps(worker.client_info, indent=2))
        for label, r in [('first', result), ('repeat', repeat)]:
            if 'error' in r or r.get('session_closed') is not True:
                raise ValueError(f'{label} public generation or close failed')
            if r.get('generated_token_count') != a.tokens:
                raise ValueError(f'{label} actual generated count mismatch')
        if profile:
            from OSDI_Evaluation.resubmission_replay.capacity_a40.service_profile import collect_profile
            collect_profile(out)
        if physical_use:
            (out/'physical_control').touch(exist_ok=False)
            control = worker._request(dict(input_ids=ids, max_new_tokens=1,
                stop_on_eos=False, session_id='qualification-control-' + str(time.time_ns())))
            (out/'control_result.json').write_text(json.dumps(control, indent=2, allow_nan=False))
            if 'E0_PHYSICAL_SOURCE_MISMATCH' not in json.dumps(control) or 'error' not in control:
                raise ValueError('isolated wrong-source request did not refuse at use')
            from OSDI_Evaluation.resubmission_replay.capacity_a40.physical_use import seal_acquisition
            seal_acquisition(out)
        if contract is not None:
            from OSDI_Evaluation.resubmission_replay.capacity_a40.acquisition_contract import seal_prospective_capture
            seal_prospective_capture(out)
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
    p.add_argument('--physical-use', action='store_true')
    p.add_argument('--service-profile', action='store_true')
    p.add_argument('--resident-aliases', choices=['separate', 'exact'], default='separate')
    p.add_argument('--contract')
    p.add_argument('--contract-sha256')
    run(p.parse_args())
