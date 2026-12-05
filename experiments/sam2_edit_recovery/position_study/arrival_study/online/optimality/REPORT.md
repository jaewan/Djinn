# Optimal reload and request ordering on one A40

**The budget-aware rule matched the best of the two recorded admission actions at a 1,500 ms deadline. There was still room to improve the order of work after admission.** In the short-idle case at 1,050 MiB, serving the earlier workflow deadline first gave Djinn two joint deadline hits in four new A40 processes. Matched request FIFO gave zero. Holding GPU capacity, allocator, model, client releases and checkpoint configuration fixed isolates the scheduling change. Native met both deadlines in all four trials under either ordering. [Validation receipts](checks) · [Original experiment](../REPORT.md)

The [integrated service and fresh A40 comparison](service/REPORT.md) now exercise advance preparation and workflow scheduling through the SAM service.

## What is being optimized?

Let each user's release be rᵢ and the return of its verified two-frame track be Cᵢ. Define D(π) = maxᵢ(Cᵢ − rᵢ) for schedule π. A missing track has infinite latency. The minimum of D is the tightest common relative deadline both users can meet. This objective ignores the time of a subsequent close except when that close releases resources another operation needs. Giving Alice priority, minimizing the average wait, or meeting a preview deadline gives a different optimization problem.

| Calculation at 1,500 ms | Native | Djinn |
|---|---:|---:|
| Budget-aware rule in the original campaign | 10/12 | 2/12 |
| Best of the two fixed-action receipts, chosen in hindsight separately for each matched trace | 10/12 | 2/12 |
| Best serial order in the fixed-service-time model | 10/12 | 4/12 |

The second row uses actual hold and drain controls with the original request dispatcher. It is an ex-post comparison of two sampled outcomes. The third row is an offline prediction. The two extra predicted hits are the short-idle traces with the higher cap. The fresh validation below tests that case. [Calculation](calculate.py) · [Per-trace results](calculation.json)

## Exact solution within the serial model

Alice has three actions in order, correct, track and close. Bob has four, open (including the mandatory reload), initial edit, track and close. The harness makes reload and open indivisible at the scheduling boundary. There are C(7,3) = 35 interleavings. For each order, start an action at the later of server availability and that user's release. Add its service time, enforce its predecessors, and score each track. This also permits intentional waiting for an unreleased client. For any fixed order, starting later cannot improve either track time in this model.

For each arm, trace and block, the service times come from the matched fixed-action receipt, from RPC start through the observer fence. For orders with overlapping sessions we use the hold receipt. The close-before-reload order uses the drain receipt, which can have different memory and retirement costs. At 860 MiB we restrict the search to the demonstrated drain path. Every measured immediate reload there failed to deliver either track. Other memory representations or a partial release of the old generation could change the feasible set. Inter-operation gaps are omitted. Replaying the original successful hold orders differed from measured worst-user latency by at most 6.4 ms. Changing the order can also change service time and allocation behavior, which requires a fresh measurement.

A bound gives an independent check. Let A and B be the sums of each user's service times through its track, including Bob's reload, and let Δ be the absolute difference in releases. All A+B work must fit between the first arrival and the last absolute deadline. Hence D ≥ max(A, B, A+B−Δ). A mandatory close on the critical path can increase the bound. It is attainable for both short-idle Djinn traces with the higher cap.

| Short-idle Djinn trace at 1,050 MiB | Block 1 | Block 2 |
|---|---:|---:|
| Alice’s release after Bob | 319 ms | 276 ms |
| Alice’s serial work through track | 553 ms | 540 ms |
| Bob’s serial work through track | 1,203 ms | 1,194 ms |
| Combined work − release gap, using unrounded values | **1,438 ms** | **1,458 ms** |
| Margin to the 1,500 ms deadline | **62 ms** | **42 ms** |

When Bob arrives first, serve Bob through his track and then Alice through hers. In block 1 Bob finishes at 1,203 ms. Alice finishes at 1,757 ms, which is only 1,438 ms after her own release. Both deadlines are met in the model. The original dispatcher served Alice's track before Bob's and charged the full 1,757 ms to Bob. A coordinator can implement the improved order using the release times of currently ready workflows. It needs no estimate of when Alice will return. [Solver](calculate.py) · [Matched timing inputs](../campaign)

With near-simultaneous returns, the release gap is only 12 or 14 ms. Djinn’s modeled optimum at 1,050 MiB rises to 1,733 and 1,667 ms. Even the best legal order in this model needs a further 233 or 167 ms of critical-path savings. At 860 MiB with a long idle interval, draining has a different lower bound. Bob is blocked until Alice returns at 1,562 or 1,474 ms and finishes her correction, track and close. In the first block Bob’s deadline has already passed before Alice returns. In the second, only 26 ms remain. The modeled worst-user times under drain are 3,502 and 3,434 ms for Djinn, and 2,427 and 2,361 ms for native. [Per-trace optima](calculation.json)

## A40 validation of the predicted gain

We ran 16 new processes at 1,050 MiB, two repetitions of each original short-idle release per arm and dispatcher, reversing execution order across repetitions. The deadline dispatcher prioritizes the earliest released ready workflow with an unfinished track. Close gets lower priority when another workflow has scored work ready. Both arms use identical logic, real loopback RPCs, expandable segments and the original isolated oracles. All tracks completed, all returned masks matched and there were zero allocator OOMs.

| Worker and order | Both within 1,500 ms | Median worst-user latency |
|---|---:|---:|
| Native, request FIFO | 4/4 | 829 ms |
| Native, workflow deadline | 4/4 | 739 ms |
| Djinn, request FIFO | 0/4 | 1,782 ms |
| Djinn, workflow deadline | **2/4** | **1,483 ms** |

Djinn’s individual worst-user times under workflow priority were 1,442 and 1,465 ms at the 319 ms gap, and 1,501 and 1,639 ms at the 276 ms gap. The measured schedule brought Bob under deadline in all four trials, with Alice missing twice. Covering the slowest observed trial at this deadline would require a further 139 ms on its critical path. The timing variation exceeds the deterministic model’s 42 ms margin. These are post-hoc mechanism checks with two release patterns and a shared model configuration. [Validation runner and independent receipt checks](validate.py) · [All individual receipts](checks)

## What the hardware allows

The worker had an NVIDIA A40 on PCIe Gen4 ×16 under load, an Intel Xeon Gold 6354 host, and 45,518 MiB of CUDA-visible device memory. The 860 and 1,050 MiB limits are per-process PyTorch allocator entitlements, about 1.9% and 2.3% of this pool. NVIDIA specifies 696 GB/s of local GPU memory bandwidth. Gen4 ×16 supports about 31.5 GB/s per direction before transaction overhead. The two numbers govern different paths. [NVIDIA A40 specifications](https://www.nvidia.com/en-us/data-center/a40/) · [Host transfer measurements](bandwidth.json)

* **Residency.** In the six successful immediate-reload trials per arm at 1,050 MiB, Djinn peaked at 913.7 MiB allocated and 956 MiB reserved. Native peaked at 953.5–955.7 MiB allocated and 996–1,018 MiB reserved. The observed Djinn peak alone exceeds 860 MiB by 53.7 MiB. Matching its observed reservation would require another 96 MiB. These values are footprints of the measured schedules. An allocator, layout or lifetime change can move them. [Original receipts](../campaign)
* **Transport.** A traced resident Djinn correction moved 40.251 MiB host→GPU and 40.745 MiB GPU→host. At ideal serial Gen4 ×16 bandwidth the combined payload takes 2.70 ms. On this machine, a preallocated 40.251 MiB transfer on the GPU-local CPU socket sustained 25.15 GB/s host→GPU and 26.17 GB/s GPU→host with pinned memory. The pageable values were 8.01 and 11.04 GB/s. Applying each directional rate to the traced bytes gives **3.31 ms pinned or 9.14 ms pageable**. The benchmark used five warmups, 31 individually synchronized samples per direction, and a data check. The trace also records 203.75 MiB of CPU-to-CPU copies and 80.50 MiB of device-to-device copies. Fragmented transfers, allocation, synchronization, encoding, predictor execution and CPU scheduling remain part of real RPC time. A request trace in the original short-idle study took 235–242 ms for this correction. Byte volume alone cannot assign that time to PCIe. [Copy trace](../../host_qualification/resident/djinn-1/events.jsonl) · [Bandwidth probe](bandwidth.py) · [Raw samples](bandwidth.json)
* **Lead time.** If an administrator identifies the exact replacement generation early enough to prepare it, both generations fit under the higher cap, and preparation can finish without delaying either user, removing just the observed reload from the scored interval gives a conditional Djinn optimum of **1,300 and 1,217 ms** for the two near-simultaneous arrivals. This moves the preparation cost earlier. It requires advance notice, spare capacity and safe publication under the existing generation contract. The warm numbers are model outputs. No warm-generation experiment was run. [Counterfactual calculation](calculation.json)

The strongest case for centralized coordination is a scarce resource plus information that arrives early enough to change what occupies the critical path. Existing workflow deadlines already improve ordering for both implementations. An earlier, authoritative model-change notification could enable preparation and recover additional cases. A native service given the same notification can implement the same policy. In a tight entitlement, freeing or sharing sufficient GPU state changes feasibility. With a loose entitlement and simultaneous demand, the remaining opportunity is to shorten or move serial work. A global hardware optimum across alternate kernels, representations and concurrency levels would require their costs and memory lifetimes.

## Reproduction

From this directory, run `python -B calculate.py` for the offline model. Run `bash validate.sh /absolute/new/results` for the A40 policy comparison. Run `taskset -c 0-17 python -B bandwidth.py` on this host under the same exclusive GPU and host locks for the copy probe. The prior 96-worker summary regraded byte-for-byte with the updated harness. All 166 targeted regression tests passed.
