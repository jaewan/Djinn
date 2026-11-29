# Bounded delivery follow-up, specified before acquisition

Date: 2026-09-10 UTC. Branch: `h100-delivery-followup`.
Starting HEAD: `f1834ad5b56c7774e6d61b71a261fd327f3e39b4`.
Qualified production runtime: `c217de38e784db48319b715028b5bb059e4aa956`.

The current cut-39 clean pilot measured 1,220.623 ms for Djinn and
1,101.282 ms for the retained worker. Those are single exploratory observations.
Djinn's broad client-minus-server residual is 733.768 ms per five-output episode;
it is not an isolated socket interval. The earlier CPU component measured about
64,001 minor faults per freshly allocated 250 MiB output. Its cheap allocation
call did not eliminate the cost of first touching physical pages.

## Question and prospective screen

Determine whether smaller bounded asyncio send queues reduce copying and
scheduling enough to improve delivery, and whether moving page faults from
receipt into an explicitly timed page-touch phase changes total latency.
No GPU kernels, state semantics, global OS settings or memory ownership change.

Use the production segmented serializer and final-owning receiver, a separate
persistent CPU sender/client pair, and the existing deterministic full-size CPU
fixture. Each episode returns five independent complete `[1,2048,32000]` FP32
CPU tensors, retains all five through a separate close acknowledgement, then
persists and checks every value. All client allocation and any page touching
are inside the request and complete-episode timers. No reusable client storage,
untimed prefaulting or result memoization is allowed.

Four fixed variants:

| Variant | Sender chunk / high / low watermarks | Client allocation |
| --- | --- | --- |
| B | 1 MiB / 1 MiB / 256 KiB, current production | Current fresh storage |
| S | 64 KiB / 64 KiB / 16 KiB | Same as B |
| M | 256 KiB / 256 KiB / 64 KiB | Same as B |
| P | Same as B | Fresh storage plus timed writable page touch |

Warmups: B, S, M, P. Measured order: B, S, M, P, P, M, S, B.
Twelve episodes, 60 full captures, 15,728,640,000 raw output bytes plus metadata.
No additional variant or performance-driven rerun is implicit in this plan.
All variants retain the original total timeout, backing ownership, close and
abort behavior. Sender maximum queued-byte bounds track high watermark plus
one chunk plus the nine-byte header. No transport is bypassed using private
socket ownership tricks.

Record complete episode and per-request latency, allocation/page-touch and
receipt intervals, user/system CPU, minor/major faults, voluntary/involuntary
context switches if available, writer queue peaks, write/drain counts and
bounded aggregate timings. Sender and client intervals overlap and must not be
added. Aggregate counters are diagnostic overhead; this is a CPU component
screen, not a new H100 speedup claim. A smaller queue changes both chunk size
and watermarks; it does not identify either factor separately.

For each candidate, compare its first measured episode to the first B and its
second to the final B. Advance only if both complete-episode improvements are
at least 5%, numerical/ownership/resource/cleanup checks pass, and the mechanism
has an implementable explanation. If more than one qualifies, select the lowest
mean episode latency; exact ties use M, S, P priority (queue changes before
page-touch changes, and the less aggressive queue change first). The
two observations establish screening repeatability only, not statistical proof.
If none qualifies, stop and retain the qualified runtime. A useful diagnostic
result does not require production code changes.

## Conditional production adoption

A screen winner requires a separate prospective H100 validation plan before
production adoption: focused transport failure/cancellation/ownership tests,
fresh source-bound short control and all-cut qualification, then a bounded
counterbalanced comparison of current and proposed Djinn with common endpoints.
Adopt only with repeatable >=5% complete-episode gain, all gates passing, and
fair baseline treatment of any generally applicable improvement. Do not reuse
old source admissions for a changed runtime or relax tolerance after failures.
No full publication campaign is authorized by this follow-up.

## Custody and operating bounds

Reuse the existing CPU probe's fresh output directories, committed clean
checkout checks, source capture, resource admission, sampled CPU quietness,
owned-child cleanup and complete-output sealing. Preparation/review stops
before measurement. CPU fixture generation and hashing precede timing;
full output persistence/verification follows timing, with no overlap between
episodes. Independent reduction follows acquisition. Failed captures remain.

Planned CPU capture:
`/home/jaewan/djinn-delivery-evidence/h100_delivery_followup_cpu_v1`.
The root filesystem initially has 32,700,936,192 free bytes, enough for these
60 outputs plus the probe's reserve. Keeping this CPU evidence there preserves
the separate `/mnt/djinn-replay` disk admission margin for conditional H100 work.
The clean measurement worktree and small independent audit artifacts may use
`/mnt/djinn-replay`; neither location changes the timed endpoint, since full
output persistence occurs after both sender and client finish timing.

Initial read-only preflight found no GPU compute process, H100 UUID
`GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, approximately 225 GiB available RAM
and 111 GiB free on `/mnt/djinn-replay`. Admission is checked again at acquisition.
No GPU is needed for this screen. Do not inspect credentials, touch the unrelated
untracked manuscript directory, terminate peers, change driver/MIG settings or
erase prior artifacts. New evidence uses a fresh `h100_delivery_followup_*` root.
