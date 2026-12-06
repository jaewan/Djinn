# Resident SAM transactions and exact local recovery

The experiment keeps the projected SAM tensor graph on its current device between requests. It uses the same registered edit and track implementation, request digest, session holds, completion phases and exact response checks as the previous Djinn study. A candidate privately clones each unique backing once and rebuilds its views. The normalized frames and derived backbone features retain their previous separate placement and cloning rules. CPU staging is reserved before copying, first-phase CUDA admission includes the private clone, and distinct overlapping storage handles fail closed.

The resident store compares the exact committed backing and revision under the session publication guard. A successful commit installs one version and its immutable reply. The terminal replay and resident swap share a lock during publication. A later request can replay the identical committed reply after a response failure or close. Stale owners fail the same session authority check used by the portable path.

The benchmark compares three acknowledgement contracts. Portable Djinn publishes its serialized host continuation. Resident Djinn publishes its GPU graph with a guarded local checkpoint available on demand. The synchronous checkpoint arm also installs a same-version host tensor image before acknowledging. The resident arms support local parking and predictor recreation in one process with one live SAM session. The serialized continuation remains the export path for the portable arm.

## Experimental design

The four matched process blocks at each cap repeat the same overlap and sustained patterns from the native-gap study. Six arms include native plus allocator trim, portable Djinn with framing and direct dispatch, resident Djinn with framing and direct dispatch, and the synchronous checkpoint arm with direct dispatch. Each Djinn arm has the same coalesced request phases, allocator policy, arrivals and deadlines. The direct option is restricted to the trusted in-process benchmark path and preserves the same validated request envelope. The two dispatch modes distinguish representation cost from reply framing.

### Sustained tracking

| Median track latency | Native + trim | Portable framed | Portable direct | Resident framed | Resident direct | Checkpoint direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19.5 GiB | 80.0 ms | 113.7 ms | 101.8 ms | 103.6 ms | 91.9 ms | 97.0 ms |
| 16.5 GiB | 86.3 ms | 122.5 ms | 109.2 ms | 106.7 ms | 98.3 ms | 100.5 ms |

Both changes contributed in the roomy sustained pattern. Removing in-process framing saved 11.9 ms on the portable path. Holding dispatch mode constant, the paired resident-direct gain was 9.95 ms at 19.5 GiB and 10.99 ms at 16.5 GiB. All eight paired effects favored residency. Making a same-version host image before acknowledgement added 5.1 ms to the resident-direct roomy median and 2.2 ms to the tight median. Native remained faster, with paired residuals of 9.68 ms and 14.99 ms against resident-direct. Peak allocated memory increased by a median 0.26 MiB in the sustained resident-direct comparison at both caps. Median peak reserved memory was unchanged. All six arms met all seven deadlines in all four blocks of both capacity patterns.

A separate tight-cap urgency campaign runs native, portable and resident phase-budget variants, plus resident coalesced. The queue uses the same per-phase workspace claims calibrated for the fixed workload and additionally charges the actual resident clone on its first cut. All admitted actions recheck physical capacity. The 2 ms handoff experiment adds an opt-in pause after a nonterminal, fenced SAM phase and releases the owner during that pause. It tests early arrivals at several fixed offsets and a quiet control. It consumes no advance arrival information.

In the tight early-arrival pattern, phased resident Djinn met all seven deadlines in 4/4 episodes, versus 2/4 for phased portable Djinn and 0/4 for atomic native and coalesced resident Djinn. The early gallery medians were 25.72, 15.77, 84.23 and 96.72 ms respectively. Phased resident tracked in 110.52 ms versus 132.45 ms for phased portable, which improved the later feedback deadline from 2/4 to 4/4. The urgent gallery deadline was met in 4/4 by both phased paths. Phase order can make early gallery latency longer on a faster track. The gains here were shorter tracking and timely later feedback, with the earlier deadline retained.

### Phase handoff result

Across three early-arrival offsets and four fresh blocks, every phased arm hit all 12 gallery deadlines and all seven deadlines in all 12 episodes. Atomic native hit zero of those gallery deadlines. The strict grader verified real gallery GPU dispatch between SAM phases in every early phased case. Resident gallery medians at 472, 475 and 480 ms were 9.29, 9.88 and 41.37 ms without the fixed pause and 9.00, 11.26 and 45.65 ms with it. In the quiet control, median track latency rose from 119.51 to 125.43 ms. This fixed pause offered no deadline gain on these traces.

## Correctness gates

The CPU worker tests exercise abort after in-place candidate updates, two aliased tensor views, rejected distinct overlapping handles, epoch revocation during a phase, cancellation before start and after dispatch, terminal publication failure, telemetry failure after commit, and host quota exhaustion. They also check immutable replay across close and restrict one live resident SAM session. The independent evidence grader verifies exact masks, logits and ranks, authority and revision continuity, one publication per mutation, and the actual device dispatch order for interleaved work.

The local A40 qualification injects a candidate failure, retries through the normal entry point, and tests an exact replay after caller mutation of the reply. It forces a host quota refusal for a hot-only checkpoint and verifies that GPU state stays committed. It then parks and restores the resident graph at successive versions while retiring and recreating the predictor. The next SAM calls are compared with paired no-move trials and the isolated oracle where one is available. Observed driver return includes predictor, frames and cached features as well as the continuation.

The two recovered versions held 263,196 and 2,623,520 bytes of CUDA continuation state. Combined predictor and state movement returned 354 and 338 MiB of driver headroom respectively. The four restore times were 731–787 ms, including predictor recreation. The first resumed tracking reply matched the isolated SAM oracle. The subsequent mutation matched both full-logit digests and masks from its no-move control. State acknowledgement and recovery were verified in one worker process.

The five Nsight captures show 59–60 ms of track kernel activity in every arm. In the framed portable trace, reply serialization occupied 10.66 ms of host wall time and parsing 1.75 ms. The manifest-and-digest span took about 6.0 ms in both portable variants. Resident-direct cloned 0.251 MiB in five CUDA copies with 0.009 ms of device copy activity and used about 0.67 ms in the resident atomic publication call. Checkpoint-direct recorded 2.50 MiB of D2H checkpoint traffic with 0.28 ms of CUDA copy activity and a 2.09 ms host checkpoint span. These are single captures around the exact same sustained request. The paired unprofiled request totals are the performance results.

The independent grader verified 1,344 scored replies and another 140 from two confirmation blocks on 9163c44. Earlier scored workers had started before the final telemetry metadata isolation and CPU byte counter. The confirmation blocks ran on the final implementation with the original manifests and remained outside the scored aggregate. All 20 resident publications in those confirmation blocks recorded zero CPU working tensor bytes. Checkpoint acknowledgements separately retained the host tensor image. The final CPU suite passed 216 tests with three CUDA-only skips.

## Reproduction

The evidence includes the frozen manifests, raw phase and placement receipts, CUDA and NVTX profiles, and the independent grader. Use the locked A40 launcher with separate output files for each fresh process.

~~~bash
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/throughput.json --cap 19.5 --suite transaction --block 0 --output /tmp/resident-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/urgency.json --cap 16.5 --suite transaction-urgency --block 0 --output /tmp/urgent-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/phase-grace.json --cap 16.5 --suite phase-grace --block 0 --output /tmp/grace-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/throughput.json --cap 19.5 --resident-handoff --output /tmp/resident-handoff.json
~~~
