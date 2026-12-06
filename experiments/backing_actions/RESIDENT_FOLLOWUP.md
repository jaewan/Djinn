# Resident SAM reply latency, fresh-worker recovery, and shared sessions

The follow-up targets the remaining native latency gap and extends resident SAM beyond the original single-session, same-worker recovery qualification.

## Exact structured replies

Trusted direct dispatch retains immutable, schema-validated reply fields and renders a fresh response for each delivery. The same bounded terminal-replay reservation accounts for the exact wire size. Live and terminal receipts share immutable mask strings, and each delivery gets fresh containers. Portable and framed dispatch use their existing byte receipts. The resident structured path works both with and without a synchronous host shadow.

| Sustained track median | Native + trim | Resident direct JSON | Resident structured | Checkpoint direct JSON | Checkpoint structured |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19.5 GiB | 78.95 ms | 90.53 ms | 85.23 ms | 95.77 ms | 90.58 ms |
| 16.5 GiB | 87.13 ms | 95.08 ms | 91.33 ms | 97.63 ms | 93.34 ms |

Each cap has four fresh paired blocks and the same two mixed workload patterns. All five arms completed every reply on time in both patterns. The tight sustained tracking gap to native was 4.20 ms with structured replies. It was 13.92 ms in tight overlap. The controlled simultaneous-urgency case kept all seven deadlines in 4/4 episodes for both phased resident variants and 0/4 for atomic native and atomic resident. The early gallery request median was 25.33 ms for structured phased Djinn and 80.54 ms for native. Structured phased tracking took 106.65 ms versus 111.83 ms for the JSON control. The independent grader confirmed 784 exact replies across both campaigns and rejected five planted trace faults.

In one instrumented A40 capture per reply path, track kernel activity was approximately 59 ms for both. The post-settlement interval fell from 10.05 to 2.34 ms. The JSON path measured 3.70 ms inside canonicalization and 8.56 ms inside response reconstruction, while the structured path measured 0.25 ms and 0.01 ms in those spans. These are inclusive spans of different parts of the request. The table above uses the unprofiled comparisons.

## Fresh-worker checkpoint recovery

The offline checkpoint uses Djinn's continuation codec for the mutable state, canonical frames, and prior committed replies. The export uses atomic file creation, includes the actual model weight and grid digests, and records the transition identity. Import requires the expected file digest and a fresh worker. The target validates binding and capacity, recreates its own disposable feature cache, and publishes the restored revision under a new epoch. The file retains original replies for inspection by their original epoch and attempt. The new worker issues fresh requests under its new authority.

Separate A40 processes exported and restored revision 3. The source process exited before the target began. The target rejected an incorrect file digest before GPU dispatch, refused the old worker and epoch, and resumed with exactly the reference revision-4 mask and full logits. Three committed replies survived in the archive. The 30.6 MB file includes normalized frames. The final verification took 350 ms to export and 121 ms to import after predictor loading. An initial attempt used a checkpoint tied to an earlier transition artifact while code was changing. The importer now checks the transition binding before materializing CUDA tensors. This protocol qualifies trusted offline recovery across worker processes on the tested machine.

## Shared predictor coverage

Alice and Bob, at 540×960 and 848×480, used two live resident sessions pinned to the same predictor. Bob's graph was parked while Alice tracked. Bob then restored and tracked. Both replies and full logits matched isolated oracles and the no-park control. Bob's park retired 264,704 bytes of live allocation, and the CUDA allocator returned zero driver bytes at that cut. A shared predictor stays available while its independently movable continuations are parked. Whole-predictor eviction remains a single-session operation in this study.

The CPU regression suite passed 219 tests with three CUDA-only skips. Additional A40 checks exercised structured-reply rollback, local park and restore, immutable replay, and quota refusal.

## Reproduction

Use the existing resource-locked launcher, A40 assets and frozen manifests. Run four fresh blocks at each scored cap and keep the restart export and import in distinct processes.

~~~bash
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/reply-tail.json --cap 16.5 --suite reply-tail --block 0 --output /tmp/tail-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --manifest /path/to/reply-urgency.json --cap 16.5 --suite reply-urgency --block 0 --output /tmp/urgency-0.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --cap 19.5 --restart-action export --checkpoint /tmp/sam.djinn --output /tmp/export.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --cap 19.5 --restart-action restore --checkpoint /tmp/sam.djinn --checkpoint-sha256 EXPECTED_SHA --output /tmp/restore.json
bash experiments/backing_actions/run_a40.sh profile_gap \
  --cap 19.5 --multi-sam --output /tmp/multi-sam.json
~~~
