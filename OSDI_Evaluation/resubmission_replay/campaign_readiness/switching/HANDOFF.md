# R9-AJ actual switching pilot handoff

Lane 1 owns only this directory. No GPU launch, model download, installation,
runtime/historical-helper edit, Git mutation, manuscript or H100 work by the lane.
R9-AI actual `/2` G50 qualification is accepted; it does not qualify these new
drivers or the pilot. Main owns all guarded acquisitions and their acceptance.

## Scope and invocation

`protocol.py` creates `r9aj-actual-switching-pilot/1` from explicit `--assets`,
`--accepted-scope` and `--qualification` (the sealed R9-AI G50 reduction directory).
The accepted source is `f369f188cfd6914aed84bc64c320dd9aef719168`. Asset metadata
must reproduce the accepted actual scope; complete checkpoint hashes and prior
qualification provenance are checked before and after acquisition. Prior scope
and native provenance are preserved unchanged. New native references are required
for each new stage; reference reuse is disabled by this scoped implementation.

Stages are `control12` (exact existing original-roster diagnostic trace) and
`full200pilot` (exact Python3.11 `random.Random(20260909).choices` sample with
rank Llama/Mistral/Phi and weights 1, 1/2, 1/3). The full trace has counts125/44/31
and canonical trace SHA256
`11fef590161fd07816d44d896e25ae4b0619387f855622e5b2fb929ba7f05b3c`.
The unchanged policy model predicts116hits/84misses/83evictions in both arms,
1,005,916,807,168B activated weights and991,433,342,976B trace-only public retired
weights D2H. These are predictions, not observed transfers or performance.

From the checkout root, with the pinned Python3.11 interpreter active:

```text
python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.protocol \
  --assets /absolute/sealed-assets/assets.json \
  --accepted-scope /absolute/accepted-roster.json \
  --qualification /absolute/accepted-g50-reduction \
  --stage control12 --out /absolute/new-control12.json

python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.service \
  dry-run --scope /absolute/new-control12.json --out /absolute/new-capture

python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.guard \
  --lane switching --scope /absolute/new-control12.json --log /absolute/new-reference.log -- \
  /absolute/pinned/python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.service \
  reference --scope /absolute/new-control12.json --out /absolute/new-reference \
  --i-have-gpu-approval
```

Top-level GPU roles are `reference`, `baseline`, `public`, in fresh captures and
fresh main-owned process groups. Use identical scope/source/device and sequential
roles. Internal `worker`/`client` roles require the inherited exact `R9AI_GUARD`
fingerprint and frozen cache; direct unguarded children refuse. Main must accept
the new-driver control independently before launching one full200pilot. Full scope
generation uses the same command with `--stage full200pilot`; no reroll or trials.

Both stages preserve P23, batch1, eagerFP16 weights, fixed greedy50, EOS stopping
disabled, all50 IDs and complete raw FP32 `[1,1,32000/32000/51200]` final logits.
Both arms start with empty GPU model caches after all-three-model host preparation;
first kernel use stays within the trace. The comparator is the existing immutable
pinned-host byte-LRU and keeps its legal host authority and packed byte constraint.

## Finite budgets and endpoints

Both stages preserve25GiB weight/ring,26GiB Text,36GiB sampled GPU with4GiB free,
96GiB sampled aggregate owned RSS with16GiB host available, and4GiB client HWM.
The selected ports are16990–16994. Registration1200s, worker startup180s and
worker exit60s are explicit. Control client/outer limits are1500/1800s; full limits
are5400/6000s. The accepted R9-AI slowest entire12-request role was258.003s;
scaling that whole role by200/12 is below4301s, leaving capture/observer allowance.
The new control remains the launch gate; timeouts are preserved failures.
Disk-free admission floors are8GiB/control and16GiB/full, observed before capture,
not reservations. The qualified30s monitor query limits remain unchanged.

The public endpoint is the complete wire response at a GPU-free CPU client. The
baseline endpoint is complete CPU output in a native retained worker. The reader
reports response, explicit close, full service cycle, setup, trace episode,
between-request evidence work and terminal cleanup separately. It also retains
whole-service and guard episode intervals. No unrelated RPC subtraction or
RPC-equivalent-native claim is made.

This first comparison is instrumented: the public copy wrappers execute inside
the worker and the new native image lifecycle wrapper records terminal releases.
API copy intervals are issuance observations. Whole retirement includes fences,
allocation, tensor rebinding and lifecycle work. Nested copy durations are not
added to enclosing intervals, called DMA times or interpreted as a causal share.

## Artifacts, reader and checks

The service reuses `actual_roster.service.run`, `switching_compare.baseline.run_*`
and `switching_pilot.pilot.worker/client`; no new decode loop. Captures retain the
inherited `r9ai-service-status/1` status/source/seal layout, full per-request tensors,
raw IDs and wire metadata, worker trace, lossless copy ledger/sender and client tail.
New sidecars are `driver_preflight.json`, `baseline_lifecycle.json`,
`child_lifecycle.json` and `adapter_boundary_{worker,client}.json` as applicable.
Temporary profile/runtime bindings are restored, with saved-identity checks,
including startup and serialization errors in the inherited helpers.

Producer source capture includes the complete inherited execution closure plus
this lane's protocol/service/tests/handoff and `campaign_readiness/{__init__,guard}.py`.
It excludes the independent reader/test and the other mutable lane. The reader
captures its own executed reader/protocol/policy/evidence sources and input hashes.
Keep the producer files unchanged from control source capture through pilot roles.

```text
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/switching/test_protocol.py \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/switching/test_service.py \
  OSDI_Evaluation/resubmission_replay/campaign_readiness/switching/test_reduce.py

CUDA_VISIBLE_DEVICES='' python -B -m OSDI_Evaluation.resubmission_replay.campaign_readiness.switching.reduce \
  --reference /absolute/new-reference --baseline /absolute/new-baseline --public /absolute/new-public \
  --reference-guard /absolute/new-reference.status.json \
  --baseline-guard /absolute/new-baseline.status.json --public-guard /absolute/new-public.status.json \
  --out /absolute/new-independent-reduction
```

Exact counts/owners/order, complete model-specific outputs and50 IDs, revision,
physical placement, close cleanup, policy, every ledger prefix, observed host
storage, setup/trace/final copy phases and terminal releases are audited. Strict
new-module guard bindings require matched GPU UUID/driver and nonoverlapping role
windows. Missing guard/resource/source/output/lifecycle evidence never qualifies.

Preparation tests are CPU evidence only. Main records their final counts and the
control/pilot outcomes outside this source-frozen handoff. Remaining acquisition
uncertainties include actual new-driver completion, client peak memory at200,
observed whole-process resources and real endpoint costs. Unfavorable qualified
results complete the experiment. Publication repetitions, H100/L4 and runtime
optimization remain separate later decisions.
