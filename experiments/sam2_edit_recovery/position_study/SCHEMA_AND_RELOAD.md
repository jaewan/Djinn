# SAM snapshots and predictor reload on the A40

SAM can reconstruct the three positional grids for a cached video frame from its feature-pyramid dimensions and the predictor that created the session. The grids occupy 84 MiB. Reconstructing the field and storing explicit references to each grid both avoid moving those bytes through the private continuation. The reference format remains useful for an adapter whose immutable objects cannot be recovered from a fixed field. Our screen of six other object families found no trace that justified building that general mechanism. [Grid identity audit](identity.json) · [Second-adapter evidence](ADAPTER_SCREEN.md)

## What the adapter guarantees

On publication the adapter checks that each omitted tensor is the exact predictor-owned grid for the corresponding feature level. The images, features, prompts and masks remain in the ordinary continuation. The stored schema version and generation bind restore to the original predictor. An unexpected grid outside the cache field or a private tensor overlapping a registered grid causes a typed refusal before publication. The overlap check covers strided PyTorch views and tensors imported through DLPack with different storage handles. Previously written inline snapshots still use their original restore path. This contract trusts the pinned SAM inference code to read its own grids without mutating them. [Codec](../djinn_worker.py) · [Schema](../model_positions.py) · [Aliasing tests](test_model_position_refs.py)

The worker acquires the predictor before initializing a session. A successful open carries that lease through edits, retries, parking, observation and close. A failed open releases it during cleanup. A trusted in-process administrator can publish another predictor for new sessions. While a retiring generation is pinned, the worker refuses a third load before invoking its factory. Export preparation and export commit both refuse a model-bound source before changing ownership. Portable, fully inline store exports retain their existing path. The generation-bound API covers in-process reload. A worker crash still loses the generation and its session. [Lifetime implementation](../predictor_generations.py) · [Worker-level fault and reload tests](../../../tests/test_sam2_edit_recovery_workers.py)

## Steady-state A40 measurements

| Recovery worker | Release warm workflow, resident | Release warm workflow, offloaded | Peak MiB, resident / offloaded |
|---|---:|---:|---:|
| Original Djinn | 4.357 s | 5.528 s | 1,027 / 1,074 |
| Djinn, share grids during inference and inline them in snapshots | 4.929 s | 6.090 s | 963 / 990 |
| Djinn, explicit grid references | 1.750 s | 2.060 s | 711 / 735 |
| Djinn, omit the cache field | **1.569 s** | **1.972 s** | **711 / 735** |
| Native, shared grids | **0.581 s** | **0.555 s** | **671 / 657** |

Omission cut the median warm workflow by 64% in both placements compared with original Djinn on the release build. Against explicit references the timing difference varied across fresh workers. The four paired omission/reference ratios across campaigns ranged from 0.78 to 1.01 resident and from 0.90 to 1.06 with offload. Peak allocation matched exactly to the displayed MiB. On the release build, omission took 2.56 s resident and 2.61 s offloaded from process start to ready, then 2.29 and 2.38 s for the first workflow. Its startup allocation peaked at 353 MiB, versus 289 MiB for the original worker. [Per-process cold and warm results](schema_a40_release/summary.json)

On the release source, all 43 CPU regression tests passed. Both A40 placements passed 2,394 Djinn and 2,388 native correctness checks each. The scorer rejected both omitted and duplicate corrections on preview and tracked masks and logits. [Resident fault audit](schema_a40_release/qualification/resident/audit.json) · [Offloaded fault audit](schema_a40_release/qualification/offloaded/audit.json)

At 800 MiB neither omission nor explicit references completed the joint workflow. Both completed it at 900, 1,000 and 1,536 MiB in each placement and campaign. The prior native-shared controls had the same admission boundary. [Native cap controls](REPORT.md)

Each of two campaigns ran 30 fresh worker processes with two fixed annotators, the same TCP protocol, the same allocator limits and same-device isolated oracles. Within a campaign each roomy omission/reference cell used two fresh workers, each with one cold episode and two warm episodes. Control arms used one worker per placement. Each fixed-cap cell used one fresh worker and one cold episode per campaign. A successful episode required all 11 offers, including both tracks, replay and close. Times include client-side validation, and GPU peaks measure PyTorch live allocation. The caps constrain PyTorch's allocator. Input videos, prompt sequence and failure injection are fixed. [First campaign](schema_a40/summary.json) · [Release campaign](schema_a40_release/summary.json)

The instrumented correction moved 161.51 MiB with resident state and 185.26 MiB with offloaded state under omission. Against the previous reference format this saves 758 bytes of metadata per correction in either placement. Both formats remove about 336 MiB compared with the original Djinn snapshots. Native can share the same grids and already stages only the state it changes. [Copy-stage receipts](schema_a40/summary.json) · [Original copy-stage controls](summary.json)

## Overlapping and draining generations

| A40 limit and scheduling decision | Resident state | CPU-offloaded state |
|---|---|---|
| 900 MiB, reload with Alice live | Bob's open failed. Alice could replay and correct. | Bob's open and Alice's fresh correction failed. Alice could replay. |
| 900 MiB, park Alice's continuation before reload | Same outcomes. | Same outcomes. |
| 900 MiB, complete Alice and close, then reload | Both clients completed edits and tracks, peak 669 MiB. | Both clients completed edits and tracks, peak 682 MiB. |
| 1,000 MiB, reload with Alice live | Bob's open failed. Alice could correct. | Bob's open failed. Alice could correct. |
| 1,000 MiB, park Alice before reload | Bob opened and Alice could correct. | Bob opened. Alice's fresh correction failed. |
| 1,536 MiB, reload with Alice live | Bob opened and Alice could correct, peak 938 MiB. | Bob opened and Alice could correct, peak 938 MiB. |

At 900 MiB the same failed Bob open succeeded after Alice closed, in both placements. Reload itself succeeded even with Alice live. The later request's working set determined whether the two clients could make progress. Parking moved 40.26 MiB of Alice's continuation in the resident case and 52.26 MiB with offload. At 1,536 MiB it reduced peak live allocation during Bob's open to approximately 898 and 886 MiB, respectively. [Reload and park measurements](reload/summary.json)

We followed the 1,000 MiB open result with eight fresh workers. Each placement used two parked and two resident-continuation workers, reversing their order across blocks. Bob attempted a preview and a track before Alice resumed. Alice then attempted her correction and track while the generations still overlapped. An open counted as admission. Only a delivered, oracle-matching mask counted as a preview or track.

| Placement and policy at 1,000 MiB | Bob opened | Bob delivered preview during overlap | Bob completed track during overlap | Alice delivered fresh correction |
|---|---:|---:|---:|---:|
| Resident, keep Alice on GPU | 0/2 | 0/2 | 0/2 | 2/2 |
| Resident, park Alice | 2/2 | **2/2** | 0/2 | 2/2 |
| Offloaded, keep Alice's continuation on GPU | 0/2 | 0/2 | 0/2 | 2/2 |
| Offloaded, park Alice | 2/2 | 0/2 | 0/2 | **0/2** |

This is a measurable benefit of knowing when Alice's state is safe to park in the resident configuration. In the offloaded configuration, admitting Bob consumed enough memory to lose Alice's next correction. Counting opens alone would have hidden that regression. [Paired counts and raw receipts](reload/summary.json)

The two generations were independent real predictors loaded from the same checkpoint on different CUDA streams. Their model outputs therefore agree. CPU regressions additionally use two same-shaped predictors that generate opposite masks, so routing an old session to the wrong one is observable. Parked checks moved the actual continuation to host memory and restored it. Every issued mask was checked against the isolated A40 oracle. Each reload scenario used one fresh Djinn process per placement. Native was measured in the steady and fault comparisons. The subsequent [matched native reload experiment](arrival_study/REPORT.md) varies when Bob arrives. These are capacity and correctness observations on a fixed schedule. [A40 reload receipts](reload) · [Probe](reload_probe.py)

Reload publication and retirement fence the CUDA device. The probe deliberately enqueued a side-stream read before close and confirmed it finished by the time the last old lease returned. The retirement path collects Python reference cycles before returning memory to subsequent opens. The development probe found up to 289 MiB still live before collection. The release probe checks that both the predictor and its grid table are already unreachable before the probe itself runs a diagnostic collection. Device-wide synchronization and cycle collection can delay unrelated work on a busy worker. There is no measured tail-latency guarantee. [Earlier retirement receipts](retirement_before) · [Retirement probe](reload_probe.py) · [Release receipts](reload)

## Integration decision

Keep omission opt-in for this SAM adapter. It represents the three grids in one cache field with a single generation binding and passes the recovery checks. Runtime integration adds a place to enforce authority across clients, preserve a revision through reload, and decide when the old generation can retire. Native can implement these semantics in a shared worker. The earlier resident 900 MiB preflight study measured Bob's track at 93.8 ms for informed native and 94.1 ms for Djinn, with nearly identical overall workflow times. There is no evidence here for a Djinn-specific scheduling lead or a universal model-slot registry. [Native and Djinn preflight comparison](../reclaim_study/admission/REPORT.md) · [Other workloads screened](ADAPTER_SCREEN.md)

## Reproduction

From the study worktree, the command below runs the CPU regressions, fault qualification, the 30-worker comparison, fourteen A40 reload cases and eight counterbalanced peer-work cases. It prints the output directory. It uses the existing pinned SAM assets and frozen A40 inputs/oracles. The optional SAM post-processing extension was unavailable for both workers and their oracles on this installation.

```bash
bash experiments/sam2_edit_recovery/position_study/run_schema_study.sh
```
