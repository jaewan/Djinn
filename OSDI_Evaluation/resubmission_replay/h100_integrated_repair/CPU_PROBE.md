# Bounded CPU socket-delivery control

`cpu_probe.py` compares completed-result delivery using one separate sender and
client process pair. It performs no model, checkpoint, CUDA or download work.
It is a socket-delivery component measurement, not a pure bandwidth test or an
end-to-end Djinn model performance claim.

The fixed full-size endpoint is one complete `[1,2048,32000]` FP32 CPU tensor
(262,144,000 bytes, 250 MiB). The deterministic fixture matches the earlier CPU
probe formula: `((flat_index % 65521) - 32760) / 128`. Fixture construction and
its identity hash finish before sender readiness and all timed intervals.

Variant A calls the existing `serialize_execute_response`, the production
`write_bounded_response`, `StreamReader.readexactly`, then the existing owning
`deserialize_execute_response`. Variant B calls
`serialize_execute_response_segments`, the same bounded writer, and
`request_owned_model` to receive into final owning tensor storage. The original
codec calls are unchanged; neither arm uses a fabricated copy-time model.
Receipts and payload hashing are disabled during timing for both variants.

The prospective order is warmup A, warmup B, then measured **A/B/B/A**. Each
episode delivers five complete outputs. Every request uses its own connection.
After five returns, a separate close RPC acknowledges the episode; all five
client tensors remain live through that acknowledgement and socket close.
The persistent process pair keeps both code paths and allocators warm across
episodes. It never caches serialized responses or reuses client tensor storage.
The completed immutable synthetic source fixture is shared across requests;
this is explicitly a result-delivery component rather than recomputation.

Both workers then pause. Only after both timed endpoints report completion does
the controller permit full `.pt` output capture, exhaustive bitwise validation,
an ownership mutation probe, and collection. The next episode starts after
these tasks finish. All five outputs are saved before numerical validation can
reject the episode. Final artifact hashing starts after every timed episode
and both worker processes have exited.

## Invocation

Development/tiny mode permits a dirty checkout and is not full-size evidence:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/djinn-replay/venv/bin/python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
  OSDI_Evaluation/resubmission_replay/h100_integrated_repair/test_cpu_probe.py
```

After root schedules an idle measurement window and commits the candidate:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/djinn-replay/venv/bin/python -B -m \
  OSDI_Evaluation.resubmission_replay.h100_integrated_repair.cpu_probe run \
  --full-size --out /mnt/djinn-replay/runs/h100_integrated_repair_cpu_v1
```

The output directory must be fresh and outside the repository. Full-size mode
requires a clean committed HEAD in controller and workers, fixed geometry and
the exact prospective episode order. Source identity is checked before each
episode and again after completion. Tiny mode is limited to one MiB tensors;
it cannot be used to bypass the full-size source gate.

## Bounds and interpretation

- Six episodes x five outputs: **30 complete tensor captures**, 7,864,320,000
  raw tensor bytes (~7.32 GiB) plus file headers and metadata. Initial free disk
  must cover that amount plus 2 GiB reserve; remaining capacity is checked before
  every episode. Initial/episode available RAM must be at least 9 GiB.
- Workers have 4 GiB additional virtual-address-space headroom after imports,
  a 120 CPU-second soft / 130 second hard limit, monitored 4 GiB RSS, and
  lifetime peak RSS checks. The controller polls worker RSS every 50 ms. This is
  fixed-geometry admission plus monitored RSS, not a delegated cgroup hard cap;
  a transient excess is a failed gate. No driver, MIG, host scheduler or peer
  process settings are changed.
- Startup is bounded at 30 seconds, each episode including persistence at
  120 seconds, the sequence at 900 seconds. The production writer/receiver also
  retain their deadlines. Failure terminates/reaps only the controller's own
  child handles, with TERM then bounded KILL. Failed directories are retained
  and sealed; a new run requires a new directory.
- Before a full-size episode, a 0.5 second per-process CPU census refuses
  unexpected jobs consuming at least five percent of one CPU (minimum observed
  CPU delta 20 ms). The same check spans the timed episode and refuses dependent
  episodes if interference is detected. Only owned workers/controller and
  launcher ancestors are excluded, and their PIDs are recorded. Command lines
  of peer processes are never captured.
- This census is sampled evidence, not CPU scheduling exclusivity: very short
  lived work, work below threshold, shared memory bandwidth, kernel work and
  interrupts can escape it. Root must still stop unrelated preparation and
  select an idle window. Tiny development tests do not enforce CPU quietness.
- Sender prepare/serialize, bounded send and connection-close spans are
  disjoint. Client partitions are disjoint within each request. A's allocation
  costs are included in readexactly/owning-decode spans because those original
  calls are not rewritten. B reports final allocation, tensor receive and
  metadata/publish separately. Sender and client spans overlap across processes
  and must **not** be added together. Five request latencies and the separate
  close RPC are retained; episode total includes its common close endpoint.
- Per-request `getrusage` fault/CPU deltas and before/after RSS are recorded.
  `lifetime_peak_rss_bytes` is a process high-water mark, not a resettable peak
  for that request. Controller sampled RSS peaks have the same stated limit.

`configuration.json`, `environment.json`, copied source manifests, exact worker
commands, per-episode raw timing/resource records, 30 full client outputs,
validation reports, failure logs if applicable, and the final seal are the
evidence. They establish this CPU component only. H100 numerical, lifecycle,
fair-baseline and full client endpoint gates remain separate requirements.
