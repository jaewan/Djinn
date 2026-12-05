# Can native PyTorch make the same two-client reload decision?

**Informed native PyTorch matched the early-preview benefit in all four early-arrival parking runs and returned both users’ previews faster than Djinn.** At 1,000 MiB, parking helped when the goal was immediate feedback. With the default PyTorch allocator tested here, only the drain policy completed both tracks when Bob arrived early. Retain generation-safe snapshot omission in the Djinn SAM adapter. These measurements support closing the claim of a Djinn-specific scheduling advantage on this workload.

The subsequent review found that expandable allocator segments change joint completion at the same cap and tested a host-backed Djinn checkpoint. [Allocator and checkpoint review](REVIEW.md)

## What the clients experienced

With early Bob arrivals, the table gives median successful delivery time across two fresh workers per placement. Each displayed latency had two successes. A dash means neither worker delivered that answer.

| Worker and decision | Bob preview, ms (resident / offloaded) | Alice correction, ms (resident / offloaded) | Both tracks, runs (resident / offloaded) |
|---|---:|---:|---:|
| Native, hold | — / 643 | 46 / 47 | 0/2 / 0/2 |
| Djinn, hold | — / — | 306 / 308 | 0/2 / 0/2 |
| Native, park with features | 645 / 582 | 46 / 48 | 0/2 / 0/2 |
| Djinn, park | 990 / 971 | 282 / 400 | 0/2 / 0/2 |
| Native, park and rebuild features | 621 / 649 | — / — | 0/2 / 0/2 |
| Native, drain | 1,925 / 1,786 | 55 / 55 | 2/2 / 2/2 |
| Djinn, drain | 2,686 / 2,689 | 323 / 302 | 2/2 / 2/2 |

* **Preview priority.** With resident state, parking let both workers deliver a preview that holding failed to deliver. With CPU offload, native also delivered Bob’s preview in both hold runs. Dropping native's feature cache delivered Bob's preview but lost Alice's correction in all four early runs. Preserving the cache delivered both users' previews in all four.
* **Both tracks required.** Draining completed both tracks in 8/8 early runs across arms and placements. Keeping the generations live together completed both in 0/20, including the native recomputation control. With drain, median time from Alice's idle boundary to both tracks was 2.026 s resident and 1.884 s offloaded for native, and 2.958 s and 2.999 s for Djinn.
* **Later Bob arrivals.** All 28 late-arrival runs completed both tracks. No late-arrival run actually parked Alice. Native had closed Alice before reloading in all 16 runs. Djinn sometimes had her close pending when reload began, after her inference was finished. Late-arm timing differences therefore cannot be attributed to parking.
* **Scope of the earlier offload result.** The earlier reload probe saw Bob open and miss his preview with offloaded Djinn. Here parked Djinn delivered his preview and Alice's correction in both early runs, and still missed joint completion. This campaign used timed arrivals, loopback transport, and default-stream reload. The earlier probe used a scripted order and a separate load stream. Their difference does not isolate a cause. [Earlier probe](../SCHEMA_AND_RELOAD.md)


Each preview and correction time starts at that client's scheduled arrival and ends after the loopback client receives and verifies the mask. Joint completion ends when both tracks have returned both correct frames, measured from Alice's idle boundary. The two individual measurements exclude the time before that client arrived. The joint measurement includes the deliberately imposed wait for the requests to arrive. Missed answers have no latency value. The summary includes every success count, each process's value, failed attempts, and operations blocked by an earlier failure. [Reduced results](summary.json) · [Per-offer receipts](campaign)

## Matched decisions

Both serving arms shared one pinned SAM 2.1 Hiera Tiny predictor per generation on one NVIDIA A40. Both received Alice's idle boundary, Bob's demand for a newly loaded generation, and the session and revision identities. Both used the same local predictor-lifetime helper, which depends on PyTorch and Python. Native continued to stage only private containers during ordinary edits. Djinn used the fixed-schema continuation. Before the clock started, Alice had opened the two-frame shirt clip and received its first edit. Bob used a different two-frame video. Session pins kept Alice on the original predictor and put Bob on the replacement. Each process enforced the same 1,000 MiB PyTorch allocator limit.

* **Hold.** On Bob's arrival, load the next generation while keeping any live Alice state resident.
* **Park.** If Alice has a live revision with more inference to run, park it before loading Bob's predictor. Djinn uses its store's host parking. Native moves each private GPU storage to the host once, keeping layout, aliases, host-resident tensors, immutable replies and model-owned grids. The normal native request path restores a parked revision before its next fresh inference. A second native control discards only the derived image-feature cache during parking and lets SAM recompute it.
* **Drain.** Queue Bob's request until Alice has delivered her correction and track and closed. Charge the entire queue and reload delay to Bob.

Alice's correction was due at +1,000 ms. Bob's request for open, edit and track was due either at +0 ms or +1,500 ms. The single nonpreemptive dispatcher selected the earliest eligible pending operation, including arrivals that became due while the worker was busy. Each client's next operation became ready as soon as its preceding response was verified. Each client closed immediately after successful tracking. After an allocation failure, the same request identity could retry once after the peer closed. When neither could advance, the run recorded the blocked operations before closing for cleanup. A cleanup close earned no delivery credit.

Development runs used in-process calls and led us to include the cache-preserving native policy. Their timings are excluded. Two fresh processes per cell ran in reversed order across the measured blocks. There were 56 processes across arm, policy, arrival and video/state placement. Native contributed 32 workers, including both parking implementations. Djinn contributed 24. Both arms used the same loopback JSON client and server for user requests. Trusted reload/park operations ran locally. Arrival times are controlled inputs; no production frequency or tail percentile follows from this sample. The same SAM checkpoint was used for both generations. A CPU test also used opposite-sign predictors to detect a wrong-generation result. [Schedule, code hashes and worker order](campaign/manifest.json) · [Native implementation](../../native_worker.py) · [CPU regressions](../../../../tests/test_sam2_edit_recovery_workers.py)

## Correctness and reproduction

All 45 targeted CPU regressions passed. Both placements passed 2,388 native and 2,394 Djinn fault checks each. Separate 1,536 MiB runs check the native parking path using exact full-resolution logits as well as masks before and after a live reload. These checks use the same-device isolated oracle. The timed runs check every delivered preview and tracked mask; retries and missing predecessors remain in the denominator. The optional SAM post-processing extension was unavailable for both serving arms and their matching oracles. [Resident audit](qualification/resident/audit.json) · [Offloaded audit](qualification/offloaded/audit.json) · [Native park and restore audits](park_audit)

Run the following from the SAM study worktree with its pinned asset checkout and qualified inputs. The script writes to a new output directory and prints its path.

```bash
bash experiments/sam2_edit_recovery/position_study/arrival_study/reproduce.sh
```
