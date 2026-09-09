# Original switching-policy readiness — CPU preparation, 2026-09-09

This packet follows master §14.41. It is a small next step after the public
A→B→A gate, not a new C3 search or a completed benchmark. No GPU/native baseline
driver is implemented here. `policy.py run` refuses unconditionally. Main must
qualify a real integration before any larger campaign or time ratio.

## Selected short history

`A, C, A, B, B, C, A, A, C, B, C, C` is a deterministic 12-request diagnostic,
not a Zipf sample. A/C/A establishes a cache hit and changes victim order; B then
requires two LRU evictions in the declared fixture, while subsequent switches
can retain C. Thus neither evict-all nor always-retain-C satisfies the history.
Resident coexistence must be observed publicly, not inferred from byte sums.

The CPU-only geometry is A=13 MiB, B=14 MiB, C=5 MiB, budget=25 MiB. These are
**synthetic policy-test bytes, not measured checkpoint sizes or GPU allocation**.
The intended original model roster is Llama-2-7B, Mistral-7B-v0.1, Phi-2.
Their revisions, exact loaded dtype, tokenizer/input IDs, physical and unique
weight footprints, buffers, host cap and GPU budget remain unresolved in
`policy.protocol()`. Tiny pinned stand-ins are acceptable for readiness, but a
third usable cached model has not been established by this CPU packet.

Use the SAME request vector and declared GPU byte limit in each acquired arm.
Use each arm's ACTUAL footprint: do not force baseline alias duplication to
match Djinn. The ring uses aligned contiguous first-fit model ranges; a capable
baseline is not required to impose that constraint. Helpers model both modes
and a separate replay auditor derives hits/misses/evictions from history.
These helpers do not observe allocations or certify an application's outputs.

## Common completed work: qualify before timing

The preceding gate used one 23-token full forward. The next gate requires
batch-1 greedy **50 actual generated tokens**, identical input IDs and checkpoint
per model across all arms. This is a deliberately fixed-work diagnostic:
`stop_on_eos=False`, with EOS positions still observed. Native decoding must
implement the same rule, not let its model generation config stop early.
If original early-EOS behavior is also replayed, label it separately and count
actual tokens; neither contract can inherit a time ratio from the other.

Use real nonempty model outputs, not tensor-image counts, sleeps, requested token
counts, or success flags. Independently acquire all 50 native generated IDs and
numerical checkpoints, prove repeats/model selection are discriminating, and
compare each completed response. Qualify G50 AFTER real switches/coexistence.
The CPU schema check is not this model/oracle qualification. No analysis-quality
claim follows from generation correctness.

## Real integration points, still unwired here

- `ModelCacheV23.ring_turnover_scope`, `retire_ring_model`, and
  `reactivate_ring_model` implement the guarded transition. Public controls use
  `REGISTER_MODEL` with `model_cache_action=retire|reactivate` and fingerprint.
  Require the default-off known-model profile, immutable revisions, explicit
  session close and real admission exclusion. The driver must not issue direct
  `ring.evict_model()` or remove the fractional-exclusivity guard.
- `djinn/policies/model_lru.py::ModelLRUPolicy.select_victim` is reusable
  selection logic. Do NOT reuse `ModelSwitchCoordinator`'s legacy swap/defrag
  path: that is not the new view-retirement protocol. A synchronous, explicit
  finite policy/controller is sufficient; no automatic semantic policy claim.
- Retain the public wire/oracle/source-seal discipline in neighboring
  `turnover/public.py`; extend rather than treating its full-forward pass as G50.

## Baselines and host backing

Primary comparator: one capable retained worker with pinned authoritative host
weights, equal GPU/host caps and LRU, same real generation workload. It may use
normal tied-weight sharing, keep multiple models resident, and drop immutable
GPU copies without D2H. Record service/native timing endpoints explicitly; if
transport differs, report that fact and component observations, not an assumed
constant correction. Never force reload or engine recreation on this arm.

The original pinned-no-cache arm is an explanatory locality control only. It
uses the same host cache and output contract, but does not retain device model
state between requests. Pageable/disk/recreate arms are optional extra controls,
not substitutes for a capable LRU comparator or a basis for declaring serving
systems unable to switch models.

Current Djinn retains host weights when retired, then replaces those parameter
bindings on activation. Consequently it incurs real D2H on the next retirement;
a baseline retaining an immutable CPU image throughout need not. Either measure
this cost/host-memory tradeoff honestly or separately select bounded host-image
retention for Djinn under the SAME host cap. This packet selects no runtime
change and assumes no new copy avoidance has happened.

Count cumulative live host storage for ALL models/images, including any active
model's retained checkpoint, old snapshots, pinned staging and transient copies.
`host_inventory_bytes` only sums a supplied complete observed storage inventory;
it cannot discover omissions or establish RSS. Report whole-worker setup peak
and warm RSS/pinned bytes separately. Unknown resource observations remain null,
not zero. Observer-held module references can alter lifetime and must not remain
silently in a performance arm.

## Timing and progression

Cold checkpoint loading, hashing, pinning and initial registration are a
separately recorded setup phase. Explicitly establish the starting resident set;
for this diagnostic it is empty with host images prepared. Do not drop cold
failures or hide a disk reload inside a warm switch. Bound the SAME setup cap.

The request response interval begins before victim selection/retirement and
ends at complete output reception. Record the session-close ACK and the final
service-cycle boundary separately: legal final retirement, D2H or cleanup may
finish after both the response and close. All incurred movement, binding and
synchronization belongs inside the service cycle; only work required to produce
the response must precede its delivery. In particular, eviction needed to admit
the requested model is **victim retirement**, not post-response cleanup. Never
move it outside response latency by relabelling it.

The schema uses `output_received_ns`, `close_ack_ns`, and
`service_cycle_end_ns` on one declared monotonic clock. Explicit operation roles
distinguish generation, activation, victim retirement, completed-request cleanup,
and session close. Observed intervals must have positive duration; the one close
interval ends at its ACK. Acquisition must establish those roles and clock
ownership; the CPU schema cannot detect fabricated timestamps or mislabeled
transfers. The reducer uses enclosing intervals, never sums incompatible rates.
Zero D2H is legitimate for the retained-host comparator only when observed.

After source/model/resource qualification and the short common-output gate,
main may select one 200-request sequential finite-Zipf(alpha=1) pilot with 50
actual tokens per request. Normalize the three rank weights `rank ** -1`, not
an unbounded Zipf sampler requiring alpha greater than one; preserve the full
request vector, seed and failures. Repetitions and
publication-grade intervals are later. No such campaign is run or authorized
by this CPU packet; shared na1 resources require independent idle acquisition.

## Historical source reconciliation

Inspected `exp1_semantic_scheduler/scripts/run_multimodel_7b.py` directly calls
`model.generate()` and the legacy coordinator, does not pin revisions, and
records output counts rather than the full correctness oracle. Its accompanying
`configs/multimodel_7b.yaml` selects 50 requests and 0.4/0.4/0.2 model weights;
the generator produces Poisson arrival times. This differs from submitted
`OSDI_Paper/Texts/Sec6_Evaluation.tex`'s 200 sequential Zipf(alpha=1) description.
It is an inspected source/config discrepancy, **not proof which configuration
the old cloud campaign executed**. Preserve both and freeze the new protocol.

## CPU commands

From repository root, using Python's standard library only:

```sh
python -m unittest discover -s OSDI_Evaluation/resubmission_replay/switching_policy -p 'test_*.py'
python OSDI_Evaluation/resubmission_replay/switching_policy/policy.py dry-run
python OSDI_Evaluation/resubmission_replay/switching_policy/policy.py run
```

The last command deliberately returns exit 2; it allocates no GPU and creates
no capture. All results above are preparation semantics, not a performance win.
