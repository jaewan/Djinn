# ASPLOS A40 bounded automatic-lifecycle result

Date: 2026-08-13 UTC.  Decision: **C -- proof and coverage failure**.

The study falsified the proposed bounded automatic-lifecycle contribution.  An
early prototype visibly reclaimed and reused storage for the controlled graph,
but adversarial review showed that strict `torch.export` does not prove the
absence of Python-side tensor retention or other opaque Python effects.  The
public managed path is therefore disabled and fail-closed.  Independently, the
frozen realistic DistilGPT-2 MLP is outside the alias-free subset.  No
comparative performance campaign or automatic-lifecycle paper claim is allowed.

## Current production-path audit

The production request path is
`server.py -> HybridExecutor.execute_with_lazy_outputs -> gpu_model(**inputs)`.

| mechanism | actual behavior | classification |
|---|---|---|
| Text / `ModelCacheV23` | Content-addressed read-only weight storage; model parameters are explicitly rebound to Text views. | Explicit known ownership; production allocation path. |
| Data / `StateCache` | Explicit store by session/state ID, `StageHandle` lookup, manual or session cleanup. | Explicit known state management; production allocation/reclamation path. |
| Stack | Lazy bump slab plus synchronized pointer reset. Ordinary model activations are allocated by PyTorch and normally leave Stack unused. | Real allocator, inactive for production model activations. |
| MetaSimulator | Pre-forward plan summary; errors are non-critical and the summary controls neither admission nor allocation. | Observation-only. |
| SRG lifetime evictor | Post-forward output-derived analysis. No production caller uses its eviction list to release storage. | Observation-only. |
| State Census | Traverses explicit roots and reports storage/view observations and limitations; not imported into production execution. | Observation-only. |
| bounded research executor | Contains a node interpreter and receipts, but its public preparation path now returns `python_effects_unprovable` before export. | Fail-closed Inspector code; not production and not automatic management. |

Thus an observation-only census or SRG summary is not automatic lifecycle
management.  Stack reset is not evidence about ordinary PyTorch activations.

## Protocol and implementation history

- Frozen protocol: `experiments/asplos_a40_automatic_lifecycle_protocol_v1.md`,
  commit `7f6fce3`.
- Prototype executor/harness/tests: `d466fc5`.
- Realistic coverage reporter: `8ef2adb`, repaired at `f055bca`.
- Graph/input/root firewall repairs: `5b6dedc`.
- Captured scalar/code binding: `24820aa`.
- Pre-export public-path stop: `31cb1f0`.
- Direct-construction firewall and final reporter: `a2ce67d`.

The prototype required several adversarial corrections.  Review found and the
implementation closed these bypasses:

1. a fresh exported graph was revalidated instead of the exact executable clone;
2. caller-order keyword flattening could swap same-metadata inputs;
3. replacing an original-module parameter attribute could leave stale captured
   bytes; and
4. captured scalar state or forward code could change while the exported graph
   retained old constants.

The decisive blocker is more fundamental.  A module can execute
`self.log.append(x)` or mutate a global and still export to a pure-looking,
allowlisted ATen graph.  Export itself can perform that side effect.  Strict
export therefore cannot prove the frozen condition “no Python-side tensor
retention or opaque effect,” and attempting export before rejection is already
too late.  Solving this requires an audited functional/DSL boundary or isolated
export machinery, which is broader than the frozen study authorizes.  The final
public path rejects before export, direct construction with a plan is refused,
and ordinary PyTorch fallback remains exact.

## Rejected on-path diagnostic

The sealed artifact
`artifacts/asplos/a40_auto_lifecycle_mechanism_gate_20260813_5b6dedc/`
records the strongest prototype diagnostic before the final Python-effects
stop.  On the parameter-free `(8192, 8192)` float32 graph, five of five receipts
had exact output/state, zero Unknown bytes, 536,936,448 bytes allocator-reclaimed,
and 268,435,456 bytes reused: the `sin` allocation was reused by `cos` after
`sum_1`, its exact last consumer.  Each release had CUDA event evidence and the
32,768-byte graph output remained an escape root.

This proves that the interpreter was capable of changing allocator ownership;
it does **not** prove the frozen firewall sound.  The artifact is retained as a
rejected diagnostic, not affirmative ASPLOS evidence.  The authoritative final
mechanism gate is
`artifacts/asplos/a40_auto_lifecycle_mechanism_gate_20260813_a2ce67d/`.
It is intentionally sealed with recorder status `failed` and return code 2:
fallback is exact, but `managed=false`, the reason is
`python_effects_unprovable`, and reclaimed, reused, predicted, released, and
proven bytes are all zero.  This is the protocol's required inactive-mechanism
stop, not a passing gate.

## Realistic-workload coverage failure

The pinned `distilgpt2` revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`, block-3 MLP at batch 8, sequence
512, hidden width 768, float32 exports strictly and matches eager execution
bit-for-bit.  Its graph contains four `aten.view.default` nodes.  Runtime storage
groups include:

- input `hidden_states` with `view`;
- `addmm` with `view_1`;
- `mul_3` with `view_2`; and
- `addmm_1` with `view_3`, evaluation-mode `dropout`, and the graph output.

The last group is important: eval dropout returns the same storage despite its
schema carrying no alias annotation.  Schema-only admission would be unsafe.
The static planner rejects at `operation_not_allowlisted:aten.view.default`.
Runtime inspection finds 465,567,744 bytes (444 MiB) of unique call-produced
storage excluding the input.  The 12 MiB output is an escape root, so the exact
graph-local candidate denominator is 452,984,832 bytes (432 MiB): zero bytes
proven, all 432 MiB Unknown, and 0% coverage.  The 490,733,568-byte (468 MiB)
FakeTensor observation overcounts runtime aliasing and is not allocator
evidence.

The authoritative coverage artifact is
`artifacts/asplos/a40_auto_lifecycle_mlp_coverage_20260813_a2ce67d/`.
It records strict export, bitwise-exact eager/export/interpreter/fallback
outputs, the alias groups above, `python_effects_unprovable` public fallback,
the independent static view rejection, and zero unsafe decisions.  Two failed
reporter-only artifacts are retained and excluded:

- `artifacts/asplos/a40_auto_lifecycle_mlp_coverage_20260813_8ef2adb/`
  (missing repository `PYTHONPATH`);
- `artifacts/asplos/a40_auto_lifecycle_mlp_coverage_retry1_20260813_8ef2adb/`
  (missing reporter helper).

## Decision and paper disposition

Outcome C is required twice over:

- **proof boundary:** arbitrary Python retention/effects cannot be proven absent
  by strict export, so managed execution is fail-closed and reclaims zero bytes;
- **coverage:** the selected realistic MLP has aliasing views and 0/432 MiB of
  graph-local candidate storage supported.

No two-workload eager/manual/automatic comparison, bootstrap interval,
material-benefit claim, or annotation-burden result exists.  The study does not
strengthen the load-bearing Tensor Process claim.

The ASPLOS design remains explicit/known lifecycle management: content-addressed
Text, explicit Data/state handles and phase-directed parking, plus ordinary
PyTorch allocation for forward intermediates.  Automatic lifecycle is future
work.  Stack, reactive paging, weight streaming, general transparency, and
arbitrary-PyTorch lifecycle inference remain unsupported.

## Authoritative final acceptance

All six final directories are immutable, pass exact file-set/SHA-256 manifest
verification, record HEAD/index at `a2ce67d`, and show clean A40 process/port
cleanup.  The two historically protected tracked files remained modified but
unstaged.

| gate | authoritative artifact | exact result |
|---|---|---|
| full non-GPU suite | `artifacts/asplos/a40_auto_lifecycle_cpu_acceptance_20260813_a2ce67d/` | 651 passed, 22 deselected, 2 warnings |
| CPU adversarial properties | `artifacts/asplos/a40_auto_lifecycle_cpu_properties_20260813_a2ce67d/` | 6 families x 100 = 600/600; zero unsafe decisions |
| targeted A40 unit | `artifacts/asplos/a40_auto_lifecycle_gpu_unit_20260813_a2ce67d/` | 1 passed, 7 deselected |
| A40 adversarial properties | `artifacts/asplos/a40_auto_lifecycle_cuda_properties_20260813_a2ce67d/` | 2 families x 100 = 200/200; zero unsafe decisions; zero cleanup allocation/reservation |
| mechanism-on-path gate | `artifacts/asplos/a40_auto_lifecycle_mechanism_gate_20260813_a2ce67d/` | intentional failure, recorder rc=2; exact fallback; zero managed/reclaimed/reused bytes |
| pinned realistic coverage | `artifacts/asplos/a40_auto_lifecycle_mlp_coverage_20260813_a2ce67d/` | audit passed; 0/432 MiB graph-local candidate coverage; exact fallback; zero unsafe decisions |

No comparative trials were run because both the sound public-path mechanism
gate and the realistic coverage gate failed.  Therefore there is no latency,
throughput, confidence interval, material-benefit, or annotation-burden result
to report.  No production runtime path was changed or accepted by this study.

The MLP command used the recorded CPU-only interpreter path and offline pinned
model files.  Recorder package metadata describes its outer CUDA environment,
not the child CPU environment; both use PyTorch 2.8.0, and this provenance
caveat does not alter the exactness, alias, or coverage result.

## Next jobs

1. Finish the narrowed paper and citation review without an automatic-lifecycle
   or Stack performance bar.
2. If revisited, first choose and prospectively freeze an enforceable functional
   program boundary that excludes Python retention, tensor subclasses, hooks,
   dispatch modes, and globals before export.
3. Then prove storage alias groups including semantic no-ops such as eval
   dropout, escape roots, events, and production execution-path control under a
   new protocol; do not reuse this study's artifacts or thresholds.
4. Existing optional paper gaps remain broader supported applications,
   prospective lazy-output/Text-reuse ablations, and stronger supervisor/orphan
   cleanup studies.  Reactive paging and weight streaming remain separate gated
   projects.
5. An A100 revival, if desired, must be a new prospectively frozen platform
   campaign with fresh artifacts and thresholds.  A faster/larger GPU cannot
   repair an inactive mechanism or an unprovable program boundary, so Stack,
   reactive paging, and automatic lifecycle each need their own mechanism-on-path
   gate before any comparative run.
