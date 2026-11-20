# Current managed group / independent Ray comparison

The qualified campaign and prospective protocol are in
[the artifact packet](../../artifacts/managed_effect_comparison_20260926/REVIEW.md).
This is a synthetic resident mutation endpoint comparison, not an application,
parking, fairness or physical-network benchmark. The baseline uses the independent
`experiments/lt/ray_trace_service_core.py`, not Djinn's capture frontend.

`run.py` launches production Djinn, a real Ray actor and a GPU-free client.
`reduce.py` requires all 12 configured runs and validates their semantic gates.
`--profile` enables existing process-local spans plus evaluation-only client
capture/call timing. Its records are diagnostic, not pooled with profiling-off
latency. The separate
[attribution and telemetry repair](../../artifacts/managed_group_telemetry_20260926/REVIEW.md)
use their own matrix reducers and source snapshots.
Use a new output directory for every run. Example from repository root:

```sh
PYTHONPATH=/tmp/djinn-ray-baseline-ray-20260820:experiments/lt:. \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m OSDI_Evaluation.managed_effect_comparison.run \
    --size 512 --writes 12 --seed 92601 --output /tmp/managed-effect-new-run
```

The Ray path is environment-specific. Exact campaign affinity, order, source
freeze and commands are in the artifact acquisition script. The default run uses
3 warmups and 20 measured pairs. `--smoke` uses only 2 measured pairs and its
results are rejected by the campaign reducer. Do not pool smoke results.

Worker startup is outside client setup timing; final readback is outside resident
transaction timing. Read the report's failure-contract, layout-coverage and
lifecycle qualifications before using these numbers.

Read-only evidence verification (no GPU calls):

```sh
python -m OSDI_Evaluation.managed_effect_comparison.audit \
  artifacts/managed_effect_comparison_20260926 --checkout .
python -m OSDI_Evaluation.managed_effect_comparison.reduce \
  artifacts/managed_effect_comparison_20260926
```

Both commands verify the complete source archive, acquisition/configuration,
process separation and shared run gates. They print to stdout and leave the packet
untouched. The reducer accepts `--output /outside/packet/new-summary.json` using
exclusive creation. Checkout differences are reported separately from archived
source integrity. Historical scripts and records remain unchanged.

`validation.py` is the common contract for finite positive timings, explicit
profiling-off configuration, paired order, exact output/alias/version/staging
checks and final drains. The original 2026-09-26 harness omitted `profile`;
only its exact verified archived source enables that missing-field adapter.
New reports without the field are rejected. Programmatic `reduce_runs` validates
report contents; use the packet auditor for acquisition and source corroboration.

Diagnostic acquisitions use a separate contract: each emitter process must flush
its bounded sink outside measured timing and return its own flush summary.
`validate_profile_flushes` rejects missing emitters, drops, failures, pending work
or timeout. Parent-process flushing cannot prove worker/client completion. Raw
JSONL identity/count joins remain necessary in the diagnostic reducer. This
validator does not retroactively assert flush completeness for old diagnostic
packets that did not record such summaries.
