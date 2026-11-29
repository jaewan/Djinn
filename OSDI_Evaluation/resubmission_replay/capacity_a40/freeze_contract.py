"""Create one reviewable contract before either guarded arm is launched."""
import argparse
import importlib.metadata
import json
from pathlib import Path

try:
    from .acquisition_contract import EXECUTION_SCHEMA, GUARD_POLICY, canonical, digest, source_manifest, validate
except ImportError:
    from acquisition_contract import EXECUTION_SCHEMA, GUARD_POLICY, canonical, digest, source_manifest, validate


def build(args):
    from transformers import AutoTokenizer
    try:
        from .run import PROMPT
    except ImportError:
        from run import PROMPT
    ids = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)(PROMPT)['input_ids'][:48]
    if len(ids) != 48:
        raise ValueError('contract requires P48')
    return validate(dict(schema=EXECUTION_SCHEMA, experiment_id=args.experiment_id,
        execution=dict(mapped_hash_pageout=args.mapped_hash_pageout,
                       request_timeout_s=args.request_timeout_s,
                       offloop_model_launch=args.offloop_model_launch,
                       ring_turnover=args.ring_turnover,
                       turnover_allowed_models=args.turnover_allowed_models),
        model=dict(id=args.model, revision=args.revision,
                   checkpoint_digest=digest(json.loads(Path(args.checkpoint_receipt).read_text()))),
        runtime={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'accelerate')},
        endpoint=dict(prompt_tokens=48, generated_tokens=args.tokens, public_requests=2,
                      comparison='exact-ids-final-logits-and-continuation', stop_on_eos=False,
                      input_digest=digest(dict(input_ids=ids, attention_mask=[1]*48))),
        placement=dict(ring_bytes=int(args.ring_gib * 2**30), slots=2, slot_sizing='exact',
                       host_backing=args.host_backing, resident_aliases=args.resident_aliases,
                       native_gpu_bytes=int(args.native_gpu_gib * 2**30),
                       native_cpu_bytes=int(args.native_cpu_gib * 2**30),
                       dtype='float16', attention='eager',
                       host_payload_limit_bytes=args.host_payload_limit_bytes,
                       host_load_buffer_allowance_bytes=args.host_load_buffer_allowance_bytes,
                       retain_immutable_sources=args.retain_immutable_sources,
                       placement_identity='djinn.placement/1'),
        guard=dict(GUARD_POLICY, mode=args.limit_mode, limit_bytes=args.limit_bytes,
                   timeout_s=args.timeout_s, max_sample_gap_s=args.max_sample_gap_s),
        public_modes=args.public_modes, sources={role: source_manifest(role) for role in ('public', 'native')}))


def main(argv=None):
    p = argparse.ArgumentParser()
    for name in ('experiment-id', 'model', 'revision', 'checkpoint-receipt', 'snapshot', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--tokens', type=int, default=4)
    p.add_argument('--ring-gib', type=float, default=0.5)
    p.add_argument('--native-gpu-gib', type=float, default=0.5)
    p.add_argument('--native-cpu-gib', type=float, default=4)
    p.add_argument('--host-backing', choices=['bounded', 'pinned'], default='bounded')
    p.add_argument('--resident-aliases', choices=['separate', 'exact'], default='separate')
    p.add_argument('--host-payload-limit-bytes', type=int, default=8 * 2**30)
    p.add_argument('--host-load-buffer-allowance-bytes', type=int, default=16 * 2**20)
    p.add_argument('--retain-immutable-sources', action='store_true')
    p.add_argument('--mapped-hash-pageout', action='store_true')
    p.add_argument('--request-timeout-s', type=int, default=300)
    p.add_argument('--offloop-model-launch', action='store_true')
    p.add_argument('--ring-turnover', action='store_true')
    p.add_argument('--turnover-allowed-models', nargs='*', default=[])
    p.add_argument('--limit-mode', choices=['raw-rss', 'committed'], default='raw-rss')
    p.add_argument('--limit-bytes', type=int, default=112 * 2**30)
    p.add_argument('--timeout-s', type=int, default=300)
    p.add_argument('--max-sample-gap-s', type=int, default=30)
    p.add_argument('--public-modes', nargs='+', default=['normal', 'physical', 'profile'])
    args = p.parse_args(argv)
    contract = build(args)
    with Path(args.out).open('xb') as f:
        f.write(canonical(contract))
    print(json.dumps(dict(contract=str(Path(args.out).resolve()), contract_sha256=digest(contract))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
