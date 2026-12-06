# Shared backing actions on one NVIDIA A40

## Question

Can a new model expose placement decisions through the same device owner without model-specific queue logic? Does acting on advance information deliver more exact replies by their deadlines than an equally informed reactive policy? Does any gain survive against native code with access to the same mechanism?

## Results

All 3,584 primary benchmark replies matched the isolated references. The table counts episodes in which all seven replies met their deadlines.

| A40 cap | Djinn reactive | Djinn joint | Native reactive | Native joint |
| --- | ---: | ---: | ---: | ---: |
| 16.5 GiB | 0/96 | 12/96 | 12/96 | 24/96 |
| 19.5 GiB | 30/32 | 30/32 | 32/32 | 32/32 |

Each joint implementation improved all-seven completion by 12.5 percentage points under pressure. The paired 95% bootstrap interval was [12.5, 12.5] points for each family because the same controlled patterns produced the same episode-level differences in every block. The effect came entirely from the useful-notice pattern. Both joint implementations met all deadlines in 12/12 such episodes and both reactive implementations scored 0/12. Comparison with equal-information native joint was −12.5 points for Djinn, with paired interval [−12.5, −12.5]. Native's extra successes were the overlap pattern. Native avoided a gallery move and met all seven deadlines in 12/12; Djinn dropped and rebuilt the gallery in all 12 and its feedback missed.

Total on-time replies at the tight cap fell from 547 to 516 for original Djinn joint and from 573 to 533 for original native joint, each out of 672. The hidden early-return pattern accounted for most of that loss. Speculative discard retired 122.5 MiB of tensors and usually returned 120 MiB at the driver. The rebuild required 202.5 MiB of gallery backing and workspace, forcing the queue to evict SAM while the KV cohort was still resident. With the joint policy, SAM eviction took about 157–163 ms at the median and predictor restore about 758–764 ms. The median second-gallery reply took 244–248 ms, and decode took about 300 ms.

Under useful notice the joint scheduler parked gallery state before decode. Parking cost about 125 ms at the median, and restoration about 42–43 ms. Discard cost about 7–8 ms, and rebuild about 77–78 ms. Both movement types created enough capacity for decode. Moving the slower park off the critical path let the subsequent feedback use the cheaper restore. Median feedback latency fell from 83 to 50 ms for Djinn and from 82 to 49 ms for native.

At 19.5 GiB none of the four arms moved either backing. Djinn had two late feedback replies per policy in the sustained pattern, queued behind SAM tracking. Median track latency across the roomy episodes was 127 ms for Djinn joint and 83 ms for native joint. The control still favors native on the underlying application path.

## What ran

The third workload is region retrieval over 80 real video frames using the first two trained VGG16 blocks. Two sessions share 122.5 MiB of dense feature maps and keep separate versioned feedback vectors. An independent eager computation produced the exact score digests and top-five results. The original isolated SAM masks and logits and Llama logits remained the references for those applications.

SAM, Llama, and both retrieval sessions remain live on one owner during each episode. The queue dispatches complete request actions serially. At peak pressure eight 512-token prefixes and one 256-token prefix occupy 544 MiB of independent GPU storage. A separate setup runs the model to produce those immutable prefixes and the timed trial uploads exact copies. The cohort remains held for the specified interval. The cap and arrival schedules are controlled. This experiment measures server-side completion and checks exact output after the timed episode.

The primary study crosses the optimized Djinn adapters and the native adapters with reactive and joint scheduling. Both schedulers can reclaim either idle donor at dispatch, share the same concrete owner and fences, and use the same cost and arrival information. The joint scheduler can also act in idle time on a notice. The native gallery uses explicit tensor records for feedback and shares the query kernel, backing actions, and timing harness with Djinn. The timing comparison covers the mechanism and scheduling policy and includes the existing adapters' costs.

### Contract

An adapter describes a unique backing, its logical version, placement, size, holders, and borrowers. It supplies legal actions with destination, estimated duration, restore cost and GPU and host requirements. The queue selects among these descriptions. The owner revalidates authority and capacity, fences execution, and settles placement. The registry samples both live allocations and driver headroom after the owner settles. Only observed headroom can satisfy the next reservation.

The two gallery sessions retain logical access throughout a move. The adapter packs one tensor, so reporting one backing avoids claiming two releases. A reader temporarily acquires a physical borrow, which prevents moving that backing. These boundaries are also applicable to model artifacts, versioned session state and recomputable caches when their providers can supply exact actions.

~~~mermaid
flowchart LR
    SAM[SAM predictor provider] --> Registry[Versioned backing registry]
    VGG[VGG feature-map provider] --> Registry
    Llama[Llama decode demand] --> Queue[Deadline queue]
    Registry --> Queue
    Queue --> Owner[Device owner]
    Owner --> GPU[Admission and completion fence]
    GPU --> Memory[Allocated bytes and driver headroom]
    Memory --> Queue
~~~

The gallery can copy its maps to host or discard them and recompute from frozen inputs. The same policy handles whole-predictor placement for SAM. Llama contributes an exact timed request and held pressure inputs, plus its existing concrete reservation logic. The test uses trusted providers and a bounded choice of up to two CPU/absence moves. Integration effort, Llama KV as a candidate donor, and the previous optimized SAM frame-only reclaim path are outside this comparison. Cross-provider aliases would need an explicit canonical backing identity to keep estimates accurate.

### Deadline-utility policy

The original joint policy can discard a backing in the idle interval even when the target request would meet its deadline by reclaiming on arrival. A hidden request can then need that backing before the target arrives. Rebuilding it at peak pressure can require a second eviction, and restoring that second resource can delay requests from a third client.

The companion policy compares the predicted on-time work from acting now with the work from waiting until dispatch, over the same bounded actions and information. It speculates only when moving early predicts a strict reduction in missed deadlines. The companion comparison crosses that rule with both adapter families under four paired process blocks at 16.5 GiB. It compares the two joint policies on four frozen patterns, including the announced useful park and the hidden early return, and measures exact replies on time in the hidden-return pattern.

In the hidden early-return pattern, the rule raised on-time replies from 10/28 to 21/28 for Djinn and from 9/28 to 22/28 for native. The second retrieval median fell from 235 to 8 ms for Djinn and from 243 to 7 ms for native. Median decode latency fell from 286 to 63 ms and from 298 to 63 ms, respectively. Every useful-park episode still met all seven deadlines in both adapter families. Across all four patterns, on-time offers increased from 84/112 to 95/112 in each family. All-seven completion stayed at 4/16 in each arm. The later feedback still had to wait for a rebuild in the hidden-return pattern.

The utility policy and reproduction launcher are on the companion branch at caa88aa. Run its blocks 0–3 at 16.5 GiB and pass those four files to its copy of the grader. The four-block comparison tests a controlled policy repair, and its effect sizes depend on the replayed conditions.

## Frozen protocol

The primary campaign uses twelve fresh process blocks at 16.5 GiB and four fresh process blocks at 19.5 GiB, with four counterbalanced arms and eight arrival patterns per block. Each episode has seven requests. The primary outcome is the fraction of episodes in which every request returns the isolated answer by its deadline. The frozen bar is ten percentage points and a paired 95% bootstrap interval above zero. The unit of resampling is the process block. This extension has its own frozen size and controlled deadlines. SAM and decode use inherited deadlines. Retrieval uses frozen 60–65 ms deadlines to distinguish restoration from rebuild. The patterns distinguish overlapping pressure, useful notice with known reuse, unannounced and announced early reuse, late notice, sustained pressure, and no notice.

Two early pilots hit different issues. Directly preparing a ninth full KV cache collided with the tight allocator cap. Precomputing exact caches and sizing the last prefix at 256 tokens gave a usable reservation bracket. Preliminary park estimates also understated real pageable host-copy costs. The final manifest uses estimates fixed from calibration before the paired runs. Calibration traces and failures are retained alongside the scored campaign.

One tight process failed to prepare the ninth prefix after finishing only part of its paired block. The last 32 MiB upload was about 6.4 MiB short. The original partial trace is preserved, and the full process was rerun at the identical cap, input and arm order. The first roomy block overlapped a CPU test. A separate repeat with the resource lock reproduced all 32 of its episode successes. The original roomy block remains in the frozen analysis.

## Verification and reproduction

Use the checkout and asset layout recorded in [the launcher](run_a40.sh) and the hashes, offers, costs and deadlines in [the frozen manifest](frozen.json). The benchmark requires the existing local SAM and Llama assets, the cached VGG16 weights, the A40 environment, and the two resource locks taken by the launcher.

~~~bash
bash experiments/backing_actions/run_a40.sh qualify --cap 19.5 --output /tmp/gallery-qualification.json
bash experiments/backing_actions/run_a40.sh handoff --cap 16.5 --output /tmp/retained-decode-handoff.json
bash experiments/backing_actions/run_a40.sh study --cap 16.5 --block 0 --output /tmp/backing-tight-0.json
~~~

Run blocks 0–11 at 16.5 GiB and 0–3 at 19.5 GiB, with a fresh output path for each. Grade them together using the independent parser.

~~~bash
baseline=../sam_llama_placement_20261205_evidence/baseline
python -m experiments.backing_actions.grade \
  --manifest experiments/backing_actions/frozen.json \
  --sam-oracle "$baseline/baseline-images/oracle.json" \
  --llama-oracle "$baseline/llama-19.5.json" \
  /path/to/campaign/{tight,roomy}-*.json
~~~

The CUDA qualification exercises an outstanding reader, stale placement actions, stale feedback versions, exact replay with caller-mutated response data, parked host accounting, restoration and recomputation. Both implementations finished with a single feedback publication and zero gallery host charges. The independent grader checks offered identities, exact returned payload receipts, commit cardinality, notice visibility, physical admission, and owner settlement before crediting placement. Injected evidence mutations were rejected for altered logits, display mask and ranking, duplicate publication, omitted work, unsettled memory, and reclaim before notice.

The separate retained-decode qualification observed four identical 27.5 MiB shortfalls, across both adapter families and both intended reclaim actions. All four attempts refused before launch. Parking and discarding both returned 120 MiB of driver headroom and retired 122.5 MiB of live GPU tensors. The same decode then succeeded with the exact 513-token sequence and one revision publication. The original feedback request also matched isolation after recovering the gallery.
