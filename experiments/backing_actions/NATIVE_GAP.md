# Matching native SAM and retaining cross-workload scheduling

The follow-up uses the same A40, exact output references, and mixed SAM, Llama and VGG actors as the shared backing-action study. It tests allocator trim before model placement, coalesced device phases in a serial queue, and admission of independent resident work between SAM phases. It also tests phase-specific workspace claims under pressure and the cost of private GPU snapshots.

## Where the original gap came from

In the tight overlap witness, native started tracking with 7.6 MiB more driver headroom than the 480 MiB reservation required. Djinn reached that cut 32.4 MiB short and had 174.7 MiB of reserved but unallocated allocator memory. The outer queue did not try to return free segments before evicting VGG. Its retained-state check therefore conflated a short admission with a need to move model state. The new optional policy first asks the device owner to trim unused allocator segments when the measured upper bound can cover the shortfall. The next decision uses the observed driver sample. In the first overlap witness the trim returned 162 MiB and the gallery stayed resident.

The roomy Nsight Systems capture brackets actual timed requests. The table reports inclusive host intervals and total kernel activity alongside request wall time.

| Track measurement | Native | Djinn | Djinn with coalescing |
| --- | ---: | ---: | ---: |
| Request service | 98.3 ms | 130.5 ms | 119.6 ms |
| GPU kernel activity | 59.1 ms | 59.5 ms | 59.6 ms |
| Guarded device phases | 1 | 4 | 1 |
| Wall time outside guarded phases | 2.5 ms | 36.6 ms | 31.1 ms |
| Final device settlement to reply | 0.1 ms | 24.9 ms | 25.1 ms |

The GPU did substantially the same inference. The current Djinn track capture uploaded about 0.25 MiB and exported 2.50 MiB for the portable continuation. Those DMA operations occupied about 0.33 ms in aggregate. Djinn validates and reconstructs the committed bundle before it runs, then stages the new storage graph, builds its validated manifest and publishes through the host CAS. Native's bounded SAM path stages only the container graph and publishes the resulting resident state through one guarded pointer swap. The profiler resolves the distinction between device activity and request time. The unprofiled paired runs are the latency comparison.

The separate native private-copy witness copied 124.25 MiB of distinct SAM backings device-to-device during track. Nsight attributed 0.48 ms of copy engine activity and about 1.23 ms of wall time to snapshot staging. Its exact output shows that private resident isolation is feasible for this state graph. Full private copies consume additional HBM while old and candidate versions coexist, so a tight-cap path would need storage-level copy-on-write, bounded growth admission, or a different checkpoint policy.

## Paired controls

| Tight A40 case | Original Djinn | Djinn trim + coalesce | Native | Native + trim |
| --- | ---: | ---: | ---: | ---: |
| Overlap, all seven exact on time | 0/4 | 4/4 | 4/4 | 4/4 |
| Sustained, all seven exact on time | 0/4 | 4/4 | 0/4 | 4/4 |
| Overlap, median track | 148.9 ms | 124.9 ms | 83.1 ms | 81.4 ms |
| Sustained, median track | 140.9 ms | 122.7 ms | 81.1 ms | 86.1 ms |

Trimming plus coalescing avoided every gallery move in these two tight patterns. Native also benefited from trimming in the sustained pattern. Trim with the original four phases alone refused track in all four sustained repetitions. The later phase retained 43.7 MiB of private work and still asked the controller for the full 480 MiB. A roomy allocator-peak witness measured incremental live growth of 92.3, 288.0, 79.0 and 6.0 MiB across the four phases. Coalescing removes the repeated whole-request admission. The separate phase-budget variant tests four bounded claims of 160, 352, 144 and 72 MiB for this fixed two-frame and cache configuration. A general version needs incremental per-phase claims qualified across shapes and cache states.

In the four roomy urgency blocks, the gallery's first early-arrival case met its 60 ms deadline in 4/4 phased Djinn runs and 0/4 native or coalesced Djinn runs. Phased Djinn's gallery median was 15.7 ms, versus 84.6 ms for atomic native and 92.2 ms for coalesced Djinn. Actual owner dispatch occurred between two tracking phases in each phased run. This reduced urgent-client wait even though the tracking reply took longer. The native and coalesced arms submitted the same early arrival to the same owner and waited on their active atomic device action.

At 16.5 GiB, the calibrated phase claims combined that behavior with trim. In the four sustained blocks with an early gallery arrival, the budgeted phases admitted track and delivered the early gallery reply by its deadline in 4/4 episodes. The gallery median was 11.8 ms, versus 80.9 ms for native with trim and 95.8 ms for coalesced Djinn with trim. Native and coalesced Djinn each met this gallery deadline in 0/4. The original 480 MiB phased claim refused track in 4/4. All seven deadlines were met in 2/4 budgeted episodes. In the other two the later feedback waited 65.8 or 68.7 ms against a 65 ms deadline. The tested queue admits one secondary offer during a primary.

Under roomy sustained load, the private GPU copy reached 82.0 ms median track service in its four paired blocks. Native's container-only control reached 77.1 ms and Djinn's trim-and-coalesce arm reached 112.9 ms. Device-resident isolation is a credible way to recover most of the remaining time in this case. The private-copy control publishes through native's resident transaction.

## Resource and scheduling implications

A resident transaction can use a private storage graph on its current device, publish state and its receipt under the same versioned CAS, and materialize a portable checkpoint when the placement or recovery policy requires one. Shared read-only backings can remain leased. Writable storage needs independent bytes or a copy-on-write guarantee. Freeze aliases by backing identity, validate the lease when launching, and bind the publish and reply to completion of the same version. If the contract promises a usable host checkpoint after each acknowledged commit, a GPU-only commit would change that promise. That case needs a host delta or a synchronous checkpoint.

The owner can give small urgent requests a shorter blocking bound by admitting them at a fenced SAM boundary. A 5 ms resident request with a 60 ms deadline can wait about 55 ms. An atomic 83 ms track can make it late during roughly the first 28 ms of that operation. If the actual remaining device phase is at most 35–40 ms, the independent request has time to complete at the next boundary on this trace. This bound concerns device occupancy, including the submitting work that holds the guard. A native implementation with the same resumable phases and owner could obtain the same bound. The exercised native transaction holds the owner for the entire track.

The measured framework advantage is a single admission and placement contract plus a place to expose resumable device boundaries. A fast resident representation and controlled yields can coexist. Avoiding redundant host packaging is a separate change from bypassing authority, completion, or replay checks.

## Reproduction

Run the study through the locked A40 launcher. The evidence directory contains the exact manifests, four Nsight Systems exports, per-offer owner receipts, and the tool used to join CUDA runtime correlation IDs to kernel and copy activity.

~~~bash
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/capacity-manifest.json --cap 16.5 --block 0 --output /tmp/tight-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/urgency-manifest.json --cap 19.5 --suite urgency --block 0 --output /tmp/urgent-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/capacity-manifest.json --cap 19.5 --suite residency --block 0 --output /tmp/residency-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/budget-manifest.json --cap 16.5 --suite budget --block 0 --output /tmp/budget-0.json
~~~

The urgency schedule offers the same unrelated request for native, phased Djinn and coalesced Djinn. During the in-flight primary, the queue admits only resident secondary work. The simulator wakes on the offered arrival. The exactness grader verifies returned payloads and commits. The private resident snapshot uses the matched native adapter's alias-preserving mover to measure the cost of same-device isolation.

The independent regrade checked 1,436 exact replies and 13 typed track refusals from the deliberately strict phased controls. The CPU suite passed 166 tests and skipped three CUDA-only cases with CUDA hidden. Adding the configurable phase claims initially broke a direct-construction CPU fixture. An immutable class default restored the original path, and the four affected checks passed on rerun. One attempted tight block failed during preparation of the auxiliary notice-park pattern. The preserved partial log records the failed prefix allocation. The focus was narrowed to overlap and sustained for the remaining paired blocks, retaining both patterns' exact inputs and deadlines.
