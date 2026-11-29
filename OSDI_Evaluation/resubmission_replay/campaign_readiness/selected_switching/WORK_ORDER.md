# Selected original-roster immutable-image comparison

This lane completes the retained E1 switching work on the explicitly selected
local NVIDIA A40. It uses the original Llama-2-7B/Mistral-7B/Phi-2 roster,
the exact frozen 12-request readiness history, then the exact 200-request
history (125/44/31 requests). No H100 or L4 transfer is claimed.

Each stage runs a fresh independent repeated native oracle, the existing
capable packed LRU with pinned immutable host images, then public Djinn with
the existing immutable retired-image provider. Both public and baseline can
reuse authoritative pinned host weights. The compatibility copy_back scope
labels native roles; it does not add a public copy-back comparison role.
No baseline algorithm, input, response, memory limit, or tolerance is changed.

The public provider bootstraps with ordinary setup retirement and then owns
33,519,663,104 bytes of pinned parameter images, deduplicated with model
aliases at observations. It is an evaluation-selected policy for fully resident
models, not a fractional streaming policy or the newer checkpoint source store.
The newer immutable checkpoint owner, mapped hashing pageout and off-loop
launch policies are explicitly disabled. The ambient auxiliary host-payload
cap is removed and recorded as absent. This is the existing image/model
storage-union plus sampled 96-GiB process-group RSS contract, not common-ledger
admission or exact physical peak proof. The unchanged guard also requires
16-GiB host headroom, 36-GiB owned device limit and 4-GiB device headroom.

Readiness keeps the 1800-second outer deadline; full200 keeps 6000 seconds.
Full200 cannot launch until the new control12 reduction accepts all three
roles, with exactly the same prospective source identity and original model
identities. Original historical qualified captures remain prerequisite links;
they never satisfy this new readiness gate. Source includes the complete reused
writer, guard, runtime and independent reader closure. Each role verifies actual
checkpoint bytes and captures source before/after; reader independently verifies
seals, exact role order, resource observations, complete outputs, wire bytes,
storage aliases, image integrity and release.

Run CPU preparation only after the shared source tree is settled:

```sh
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -B \
-m OSDI_Evaluation.resubmission_replay.campaign_readiness.selected_switching.prepare \
--base-scope /home/anna_yoon/Djinn_asplos_submission/artifacts/resubmission/r9ak_20260910/reuse_image.json \
--out artifacts/remaining_work_20260914/evaluation/e1/acquisition_v1
```

The fresh directory receives immutable source copies, both stage contracts,
experiments and `commands.json`. Main executes each stage's exact job argv and
environment in order. The guard acquires its own existing resource locks; do
not wrap it in a second conflicting lock owner. Stop at any failed role or
reduction, preserve the failure and diagnose it. Never widen the deadline or
select another trace after a failure. Use a fresh versioned root for a changed
source or acquisition. No source edits from freeze through the full comparison.

Report every complete response, close and service-cycle endpoint, load and
retirement interval, source verification/setup, evidence materialization,
whole acquisition/guard time, storage and sampled resource observations.
Native owning-CPU return and public owning-CPU socket return remain explicitly
different transport endpoints; no arithmetic subtraction estimates RPC cost.
One fixed-order instrumented history is a bounded capable-comparator result,
not publication statistics, a stable speedup, optimal performance or general
application benefit. A slower public result still completes this comparison.
