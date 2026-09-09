# R9-AC forward-overhead CPU handoff

Status: **CPU ready, GPU/public-path acquisition not executed by this agent.**
The packet adds no runtime changes. Its uniquely named test module covers the
actual client's injected adapter control flow, five real-shaped full-logit
responses, independent record mutations, exact KV geometry, complete required
source/guard provenance, and a real retained-tensor weak-reference negative
control. The initial 55-test version passed; the review-strengthened version
passes **69 tests in 33.68 s** with CUDA hidden and Python `-B` (47 raw-record
mutations, 11 source/guard cases, five actual-driver control-flow cases and six
other positive/contract/weakref checks). These checks are not a GPU qualification.

`protocol.py` and `PROTOCOL.md` define the prospective point. There are two
warmups and three observations in each arm, plus two native oracle repetitions
after its observations. The common endpoint is CPU input to complete raw FP16
`[1,128,50257]` CPU logits. Model loading/registration and explicit close are
separate. Native forward remains an ordinary independent HF call; the public
arm uses the real ghost-client/model-manager wire path. Both preserve GPU KV
until request cleanup and copy only logits to CPU.

Main owns the GPU lease, acquisition, independent acceptance and publication
interpretation. The guard observes GPU exclusivity, not host-wide isolation.
Run the two arms sequentially on the same idle A40. Use fresh
paths; never overwrite a failed attempt. The following names are proposed and
must be changed if they already exist. The earlier CPU-only scope_v1 is
preserved unchanged; use the new scope_v2 after the provenance review fixes:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_replay/forward_overhead/acquire.py prepare --out artifacts/resubmission/20260909_r9ac_forward_scope_v2

/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_pilot/run_guarded.py --timeout 600 --log artifacts/resubmission/20260909_r9ac_forward_native_v1.guard.log -- /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_replay/forward_overhead/acquire.py native --out artifacts/resubmission/20260909_r9ac_forward_native_v1 --spec artifacts/resubmission/20260909_r9ac_forward_scope_v2/protocol.json --i-have-gpu-approval

/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_pilot/run_guarded.py --timeout 600 --log artifacts/resubmission/20260909_r9ac_forward_public_v1.guard.log -- /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_replay/forward_overhead/acquire.py public --out artifacts/resubmission/20260909_r9ac_forward_public_v1 --spec artifacts/resubmission/20260909_r9ac_forward_scope_v2/protocol.json --i-have-gpu-approval

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B OSDI_Evaluation/resubmission_replay/forward_overhead/reduce.py --native artifacts/resubmission/20260909_r9ac_forward_native_v1 --public artifacts/resubmission/20260909_r9ac_forward_public_v1 --out artifacts/resubmission/20260909_r9ac_forward_reduction_v1
```

Full client responses and logits remain in each capture, not in stdout. The
worker records actual root forward count and shapes, final retained-model
identity, materializer tensor placements, CUDA-event intervals and host
issuance intervals. CUDA events are queried only after the production fence;
they do not add per-request blocking synchronization to that path. Root event
boundaries match the native hooks. Event elapsed time includes launch gaps,
not just kernel busy time. No subtraction between mismatched intervals is
performed, and these few instrumented observations are not campaign statistics.

The reducer loads complete tensors, checks exact equality to both native
repeats at the frozen zero tolerance, and checks every warmup and observation.
It does not substitute argmax or final-position agreement. Every output must
remain FP16 CPU with the full shape. Worker final cleaned empty tombstones are
allowed; live refs, refcounts, cleanup-in-progress, KV sessions or persistent
entries are not. Native weakrefs cover its GPU input/logits/all 24 KV tensor
objects, not global allocator absence. The model and VMU are intentionally
retained until worker exit; zero final CUDA allocation is not required.

Do not infer a generation-only bottleneck from this point versus R9-AB: the
input shape and placement profile differ. Do not promote the configured
1-GiB Text cap into a claim about unconfigured default memory cost. Do not
label prospective output equality, setup timing or the artifact a success
until the actual GPU run and independent reduction complete.
