# Can an idle SAM session yield enough memory for a peer?

**Native SAM can recover a real allocator refusal by releasing the other annotator’s derived cache. A responsive owner callback achieved the same completions as a standing grant. A native policy that drops the cache whenever the session goes idle completed both users’ workflows without a single allocator failure.** These results support a latency, memory and recomputation tradeoff. They give no evidence of a capability unique to Djinn.

## A40 results

The table counts episodes in which **both** annotators completed every required operation with the correct output. The 900 MiB limit was enforced by PyTorch. Each default-allocator cell uses two fresh workers except the idle-discard control, which uses one. Each expandable-segments cell uses one fresh worker. A dash denotes an untested configuration.

| Native policy at 900 MiB | Resident, default | CPU offload, default | Resident, expandable | CPU offload, expandable |
|---|---:|---:|---:|---:|
| Keep caches | 0/2 | 0/2 | 0/1 | 0/1 |
| Release requester's own cache after OOM | 0/2 | 0/2 | — | — |
| Queue Bob’s failed track until Alice closes | 0/2 | 0/2 | — | — |
| Ask peer owner to release, then retry | 2/2 | 0/2 | 1/1 | 1/1 |
| Use peer’s standing grant, then retry | 2/2 | 0/2 | 1/1 | 1/1 |
| Queue Bob at open until Alice closes | 2/2 | 2/2 | 1/1 | 1/1 |
| Drop derived cache at every idle boundary | 1/1 | 1/1 | 1/1 | 1/1 |

With the default allocator and resident sessions, Bob’s track hit a real PyTorch OOM. Clearing Alice’s cache released **100 MiB live**, with **zero immediate change in reserved or driver-free bytes**. The same Bob request then completed. Alice’s edit replay required no encoder or decoder calls. Her new correction rebuilt the feature. Her following track failed on its first attempt and succeeded after releasing Bob’s cache. Bob replayed his track without model work, then rebuilt the feature for his fresh observation. Each peer-reclaim episode invoked the image encoder eight times across the full workflow, including aborted attempts. The keep policy lost both tracks. Releasing Bob’s own cache saved only Alice. Queuing Bob after his failure saved only Bob. [Per-operation resident trace](evidence/resident-900-delegated-1.json.gz)

**Admission and responsiveness give different answers.** In the two resident default-allocator blocks, median Bob track offer-to-verified-result was 108 ms for callback, 113 ms for delegated release and 319 ms for queuing at open. Alice’s correction took 49, 49 and 28 ms, respectively. Queuing at open required four encoder calls. Proactive idle discard completed the resident workflow with zero OOMs, ten encoder calls and a 118 ms Bob track in its one default-allocator run. It dropped the cache after every committed open, edit and track, with no peer information or knowledge of the next click. Counts include both clients. There are no user deadlines, and these cold in-process timings include verification. [Main results](summary.json) · [Idle-discard measurements](idle_evidence)

The release itself was quicker with a standing grant. From the start of authorization through cache release and the final memory sample, the four resident default-allocator events took 0.186–0.278 ms with delegation (median 0.205 ms) and 0.450–0.580 ms with callback (median 0.519 ms). Each policy contributed two releases in each of two fresh processes. The four observations per policy share a workload and include instrumentation. Bob’s full track favored delegation in the first block (105 vs 110 ms) and callback in the second (105 vs 120 ms for delegation). These are native worker measurements. An actual Djinn broker’s latency on this path remains unmeasured. [First delegated block](evidence/resident-900-delegated-1.json.gz) · [Second delegated block](evidence/resident-900-delegated-2.json.gz) · [First callback block](evidence/resident-900-callback-1.json.gz) · [Second callback block](evidence/resident-900-callback-2.json.gz)

With CPU-offloaded state and the default allocator, releasing Alice’s **112 MiB** still left Bob’s retry unable to allocate a 96 MiB block. Both peer policies completed only Alice. In the expandable-segments control, Bob’s first track fit even with both caches intact. Alice’s later track failed with both intact, and a single release from Bob let her finish. The callback and delegated runs then completed both users with six encoder calls each. Each process’s final allocator snapshot confirmed expandable segments were active. This sensitivity limits what the live-memory counter alone can predict about admission. [Offload failure](evidence/offloaded-900-delegated-1.json.gz) · [Allocator controls](allocator_evidence)

At **1,536 MiB**, all 12 main episodes completed both users. At **800 MiB**, none of the 12 did. Across the 48-process main matrix the audit counted 581 offers including five queued reoffers, 555 executions or replays, 85 allocator OOMs and 61 offers with a missing prerequisite. Another eight processes tested expandable segments and four tested idle discard. The four earlier development probes were used to select the pressure point and are excluded from these counts. [Complete matrix](summary.json) · [Additional controls](controls.json)

**Decision.** Stop this study at the native feasibility milestone. Framework knowledge of the safe cache boundary lets a broker spend memory on the peer while preserving the owner’s state and reply. An informed native broker already has that knowledge here. The availability and cost of a remote owner callback remain open, as does the engineering value of reusing the same grant across applications. A Djinn comparator becomes informative with an independently timed shared-GPU conflict, the best native placement and allocator controls, and an observable user cost that existing native policies leave unresolved. This campaign made no Djinn timing measurements.

## Workload evidence

I found no trace in the sources screened that ties independently timed offers from two SAM annotators to a shared GPU, a binding memory budget and an attributable wait or refusal. Meta’s demo keeps a registry of live sessions and logs GPU usage. The published demo provides the application behavior and the correction inputs. SAMannot records GPU occupancy at 5 Hz alongside annotation session timing and evaluates a local annotation workflow. Neither source supplied the two-user admission sequence for this study. [Meta demo worker](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/demo/backend/server/inference/predictor.py#L399-L415) · [SAMannot evaluation](https://arxiv.org/html/2601.11301v1)

In the handoff’s DAVIS/MiVOS runs, two-user overlap was imposed by the experiment. The informed native placement returned all 80 timed interactions. The JuNE and FreeInference screens found independently timed user returns and intervening peer work, but the releases lack physical worker assignment. None of these observations supplies a human response deadline for SAM. [DAVIS study](../../../../workload_validation_20261203/shared_state_gate_a40/REPORT.md) · [Independent session evidence](../../../../workload_validation_20261203/independent_session_evidence/REPORT.md)

## Mechanism and controls

The native broker can discard only the pinned predictor’s derived image and backbone cache. The grant names the worker incarnation, session, epoch and committed revision. The broker tries the execution lock without waiting and checks authority and liveness under the same locks as mutation publication. Closing retains a tombstone. A successful edit or track advances the revision. A retry of a previously committed edit reads the preserved reply. CPU tests exercise busy, epoch revocation during a staged edit, stale revision, stale incarnation, duplicate release and close. The action is a trusted in-process call. The experiment grants this authority explicitly at each successful publication. [Reclaim operation](cache_reclaim.py) · [Lifecycle tests](../../../tests/test_sam2_edit_recovery_workers.py)

All policies use the same worker, weights, two clips, FP32 settings, recovery protocol and placement-specific A40 oracle. Alice and Bob each open their own session and edit frame zero. Bob offers a two-frame track. Alice retries her initial edit, makes a same-frame correction, tracks and closes. Bob then retries his track, requests a fresh observation and closes. Every successful model response must match the oracle’s exact displayed mask and captured logit hash. Replays must match the displayed mask with zero encoder and decoder calls. A missing prerequisite stays in the record. Closing an incomplete session releases resources and its missed requests still count as failures.

| Policy | Response to contention |
|---|---|
| Keep | Attempt each ready request once with caches intact. |
| Responsive callback | On allocator OOM, ask the donor’s prestarted local owner thread for its current grant, release the cache and retry once. |
| Delegated | On the same OOM, apply the donor’s standing grant and retry once. |
| Release own | After OOM, release the requester’s own cache and retry once. |
| Queue failed track | After Bob’s track fails, let Alice finish or fail and close, then retry the same Bob attempt once. |
| Queue at open | Accept Bob’s offers into a queue and start his session after Alice closes. |

One dispatcher retains exclusive access to GPU execution during each release and retry, so another request cannot spend the freed space first. The original retry must succeed under the same allocator cap to demonstrate reuse. Both grant policies get the same failure signal. The experiment assumes a responsive in-process callback, makes no prediction of Alice’s next click, and adds no synthetic callback delay. It exercises neither client disconnection nor broker failover.

The A40 had one worker process at a time. The imposed limit applies to the PyTorch CUDA allocator. It leaves driver memory available and does not emulate another process using the rest of the card. Every offer records actual allocator failures, peak live and reserved bytes, encoder and decoder calls, and synchronized completion times. Release receipts sample driver-free bytes as well. Offer times follow the constructed, closed-loop schedule. Queue-at-open deliberately accepts dependent offers before executing them, so Bob’s track wait can include his own queued open and edit. Timings include cold first use and instrumentation in these fresh processes. They describe this schedule only.

## Reproduction

From this directory in the handoff worktree with the pinned local assets and qualified placement-specific oracles available, use a fresh directory for each run. The two runners take the same host and GPU locks as the recovery benchmark.

```bash
python -B run_matrix.py /tmp/sam-reclaim-matrix
python -B summarize.py /tmp/sam-reclaim-matrix
bash run_allocator_control.sh /tmp/sam-reclaim-expandable
bash run_idle_control.sh /tmp/sam-reclaim-idle
python -B summarize.py --controls /tmp/sam-reclaim-expandable /tmp/sam-reclaim-idle
```

The four original resident development probes selected the 900 MiB case after trying 1,536, 900, 800 and 1,000 MiB. The recorded comparison then ran all six policies at both placements, with opposite execution orders in two blocks at 900 MiB and one block each at 800 and 1,536 MiB. Every row used a fresh process. All blocks reuse the same clips and requests. These are development observations with no measured deadlines or held-out workload. [Development probes](development) · [Fixed schedule](evidence/schedule.json) · [Per-process measurements](evidence) · [Auditor](summarize.py)
