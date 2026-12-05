# Deciding whether to reclaim before a SAM track

**A small integration with Djinn's session manager avoided two failed allocations per resident episode at 900 MiB. An equally informed native controller did the same.** With the default allocator, Bob's track took 105.1 ms with reactive release, 93.8 ms with native preflight and 94.1 ms with Djinn preflight. The complete two-client workflow took 742.3, 727.6 and 727.9 ms, respectively. The experiment supports using an early decision when a real failure is predictable. The timing and extra encoder calls at 1,000 MiB argue against enabling this rule by default.

## Integration

Each of two live sessions grants permission to release its derived SAM image features at its last committed revision. For the Djinn arm the controller registers each session in a real SessionManager, accepts its epoch and captures its publication guard. Reclaim takes the owner's native execution lock without waiting, checks the application epoch and revision, and swaps out the feature dictionary under the captured guard. Tensor cleanup happens after leaving the framework guard. Closing a session kills its lease. A CPU race and fencing test checks that active work, an advanced framework epoch, a replaced lease and a closed grant prevent release. [Prototype](preflight.py) · [Fencing test](test_preflight.py)

The SAM model, published state and retry receipts stay in the native worker in all three arms. This integration measures local session registration, grant publication, guarded reclaim and close. The previous full-continuation Djinn worker, remote grant transport, concurrent GPU dispatch, worker loss and production authorization are outside this harness. The owner is always available and all benchmark inputs travel through the same serial dispatcher.

One fresh roomy run at 1,536 MiB calibrated each placement and allocator. For the two successful fresh tracks, the policy takes the maximum of peak reserved bytes minus live bytes at entry. Before a new, validated track starts, if two sessions are open and current live bytes plus this estimate exceed the cap, it tries to release the peer's derived features. The decision runs after retry lookup and reply reservation. Every arm can still attempt release and retry after an actual allocator OOM. This is a conservative heuristic. Historical peak reserved bytes include reusable blocks. The estimator cannot determine how the allocator will satisfy the next request. The calibration uses the same two clips as evaluation and does not require a future click at dispatch.

## A40 measurements

There were 24 fresh 900 MiB processes, two per cell and policy, plus four calibration processes. The second block reversed policy order. The input order is fixed, with a replay, fresh correction, both tracks, Bob's later inspection and both closes. Successful mask-bearing results were checked against the existing independent same-placement A40 oracle. Successful fresh model outputs matched the logit hashes and each replay performed zero encoder and decoder calls. All measurements include the full instrumented offer for the reported user. Counts for OOM and encoders below are per episode. Times are medians across the two processes. [All metrics](summary.json) · [Raw runs](measured)

| Placement and allocator | Both users complete, reactive / native preflight / Djinn preflight | OOM per episode, reactive → Djinn | Encoder calls, reactive → Djinn | Bob track ms, reactive → Djinn | Whole episode ms, reactive → Djinn |
|---|---|---:|---:|---:|---:|
| Resident, default | 2/2, 2/2, 2/2 | 2 → 0 | 8 → 6 | 105.1 → 94.1 | 742.3 → 727.9 |
| Offloaded, default | 0/2, 0/2, 0/2 | 3 → 2 | 7 → 6 | failed → failed | incomplete |
| Resident, expandable | 2/2, 2/2, 2/2 | 2 → 0 | 8 → 6 | 106.7 → 95.4 | 764.1 → 802.7 |
| Offloaded, expandable | 2/2, 2/2, 2/2 | 1 → 0 | 6 → 6 | 96.8 → 91.5 | 778.1 → 742.9 |

In the offloaded/expandable configuration Bob could fit without Alice's cache release. Alice’s median fresh correction rose from 24.7 to 51.6 ms when preflight evicted it. Native preflight took 51.5 ms. In the resident/expandable configuration each proactive arm had one slower cold episode. These two paired blocks do not support a tail or throughput estimate. All three policies completed both workflows in six of the eight 900 MiB episodes offered per policy. [Native and Djinn results by placement](summary.json)

A further six fresh processes tested the same resident/default estimate at three other caps. At 800 MiB both reactive and hybrid failed. At 1,000 MiB both completed without an allocator failure. Preflight still discarded two caches, raising encoder calls from four to six and Alice's correction from 21.8 to 47.8 ms. At 1,536 MiB the policy stayed inactive and both completed with four encoder calls. Each capacity control has one episode per policy. [Capacity measurements](capacity.json) · [Capacity receipts](capacity)

## Decision

Keep the integration in the experiment. A controller that knows the pending operation can avoid a failed forward and preserve exact replies. Measured benefits depend on predicting the specific allocator failure and accounting for what the returning owner will rebuild. The informed native comparison rules out attributing the observed improvement to Djinn's fence. The current estimate adds no joint completions. These constructed process limits and repeated inputs supply no frequency or user deadlines for a deployment. A broader runtime integration would merit testing if independent shared-GPU traces expose repeated refusals or expensive copies and a policy improves both users’ service against the informed native controller.

From this directory, run the scripts against the handoff A40, pinned assets and existing oracles. Each runner acquires the shared GPU and host locks and needs a new output directory.

```sh
bash run.sh /tmp/sam-preflight-matrix
bash run_capacity_controls.sh /tmp/sam-preflight-matrix /tmp/sam-preflight-capacity
python -B reduce.py /tmp/sam-preflight-matrix
python -B reduce.py /tmp/sam-preflight-matrix --capacity /tmp/sam-preflight-capacity
```
