# Can a ready-queue signal improve online reload admission?

A budget-aware coordinator completed both correct tracks in all twelve trials on each worker. Adding the ready-queue signal changed two decisions per worker and **zero paired outcomes at the 1,500 ms deadline**. Native met both deadlines in 10/12 trials and Djinn in 2/12. The extra signal helped Alice finish sooner when she was already active. A native service realized that benefit with the same observation and rule. [Machine-readable summary](summary.json) · [96 worker receipts](campaign)

## Results

Each worker and rule saw the same six scenarios twice. “Both complete” counts correct tracks regardless of latency. A deadline starts separately for each user. OOM counts are PyTorch allocator events across the twelve trials.

| Worker | Rule | Both complete | Alice / Bob on time at 1.5 s | Both at 1 s | Both at 1.5 s | Both at 2 s | OOMs |
|---|---|---:|---:|---:|---:|---:|---:|
| Native | Always reload now | 6/12 | 6 / 6 | 6/12 | 6/12 | 6/12 | 12 |
| Native | Always wait for close | 12/12 | 12 / 8 | 3/12 | 8/12 | 8/12 | 0 |
| Native | Capacity only | 12/12 | 12 / 10 | 7/12 | 10/12 | 10/12 | 0 |
| Native | Capacity + readiness | 12/12 | 12 / 10 | 8/12 | 10/12 | 10/12 | 0 |
| Djinn | Always reload now | 6/12 | 6 / 2 | 0/12 | 2/12 | 6/12 | 12 |
| Djinn | Always wait for close | 12/12 | 12 / 0 | 0/12 | 0/12 | 4/12 | 0 |
| Djinn | Capacity only | 12/12 | 12 / 2 | 0/12 | 2/12 | 8/12 | 0 |
| Djinn | Capacity + readiness | 12/12 | 12 / 2 | 0/12 | 2/12 | 7/12 | 0 |

At 860 MiB immediate reload lost both tracks in all six trials per worker. Waiting for Alice to close avoided those allocation failures. At 1,050 MiB with a long idle interval, the online rule reloaded while Alice was idle and delivered Bob's track in a median 676 ms on native and 1,226 ms on Djinn. With the same arrival pattern at 860 MiB, waiting pushed Bob to 2,473 ms and 3,457 ms respectively. This explains why preventing OOMs and meeting a deadline give different answers.

**What readiness bought.** At 1,050 MiB, Bob sometimes arrived while Alice's correction was executing. As soon as the nonpreemptive worker became available, Alice had her next request queued. Capacity alone admitted Bob. The ready signal let Alice finish first. Native's median Alice track fell from 718 to 156 ms and Djinn's from 1,341 to 674 ms. Bob's corresponding medians moved from 890 to 919 ms and from 1,906 to 2,008 ms. These are two-run medians. Bob's latency changed in opposite directions between the individual repeats, making the small median changes a weak basis for a cost estimate. The primary paired outcome was identical on every trace for capacity alone and capacity plus readiness in both arms. [Decisions and individual timings](summary.json)

**Where Djinn spent the deadline.** At 1,050 MiB with a short idle interval, both coordinators admitted Bob and then served the same sequence of operations in both blocks. Bob's median track latency was 856 ms on native and 1,806 ms on Djinn. His reload took 403–518 ms on native and 440–453 ms on Djinn. The intervening edits and tracks accounted for much of the difference. For example, Alice's correction took 30–37 ms on native and 235–242 ms on Djinn. These are end-to-end offer times. Isolating the cost of serialization, transfer and model execution within each offer requires finer attribution. [Native trace](campaign/short_idle-1050-online-native-1.json) · [Djinn trace](campaign/short_idle-1050-online-djinn-1.json)

Across all 48 processes per arm, peak process RSS ranged from 1,450 to 1,484 MiB for native and 1,746 to 1,945 MiB for Djinn. This includes startup and shared mappings. It measures each implementation's whole worker process.

The [optimality analysis and A40 deadline-ordering test](optimality/REPORT.md) examines request ordering after admission and quantifies the memory and transfer constraints.

## Experiment

Alice already has a live SAM 2 session. Bob's open requires a new predictor generation. A single A40 worker can reload immediately while keeping Alice live, or wait until Alice finishes and closes. The two clients' tracks must each return the correct masks within 1,500 ms of their own release for a trial to pass. The clock includes queueing, reload, any retry and client-side mask verification. A failed or unissued track counts as a deadline miss.

The native PyTorch worker and the Djinn worker use the same admission function and can observe the same three inputs (the enforced cap, whether Alice’s session is live and whether she has an eligible request in the queue). No predicted idle duration is supplied. Both use expandable allocator segments. Djinn keeps its committed checkpoint in host RAM, its best previously qualified overlapping configuration. Each trial runs in a fresh process under an enforced 860 or 1,050 MiB GPU allocator cap. The cap is known at dispatch and fixed for the trial. Both workers run on the same host without a dedicated host-memory cap. The experiment models different GPU entitlements across trials.

The capacity rule waits below the previously qualified 1,000 MiB overlap budget. The online rule additionally waits if Alice has work ready. Always reload and always wait are the fixed controls. Alice either resumes just before Bob arrives or returns from a short or long idle period after Bob arrives. The latter two traces look identical to the coordinator at Bob's open. Release offsets match across rules and arms within each block. [Frozen protocol](PROTOCOL.md) · [Admission code](policy.py) · [Prior calibration](../REVIEW.md)

## Interpretation limits

The 96 trials cross six constructed cap/arrival combinations with two implementations, four rules and two order-reversed blocks. Each table entry per rule and arm therefore represents twelve trials. Two runs per scenario establish little about tail distributions. The equal weighting and 1,500 ms budget are study choices. The applicable execution scope is one GPU, one nonpreemptive server, two fixed two-frame inputs, and two clients. The setup exercises the tested SAM dispatch path, including Djinn's experimental server shim. It measures an admission choice at a single reload.

The same ready signal is implementable by a native service that owns the request queue and tracks session lifecycle. This comparison charges each implementation its actual execution time. It gives both implementations the same coordinator, so it does not estimate the cost of adding such a coordinator to an existing deployment. The SAM port still supplies tree encoding, request identity, and budget logic. The existing word-language-model and DQN comparison also left its overall code-reduction verdict indeterminate because guarantee coverage differed between arms. [SAM recovery implementation](../../../README.md) · [Prior cross-application accounting](../../../../../DJINN_G4_RAY_SUBSTITUTION_RESULTS.md)

The protocol and execution source were committed at `f4ed9c7` before the campaign. All 96 receipts passed offline grading, including independent reconstruction of the ready signal at dispatch and verification of each successful mask against its isolated oracle. All 163 targeted tests passed. The preceding allocator and checkpoint summaries also reproduced byte-for-byte with the updated harness. [Independent grader](grade.py) · [Adversarial regression tests](test_online.py)

Reproduce from the worktree with `bash experiments/sam2_edit_recovery/position_study/arrival_study/online/reproduce.sh`. It prints a fresh destination for the full campaign and independently graded summary.
