# Implementation review of the bounded CPU delivery screen

Reviewed before acquisition against [PLAN.md](PLAN.md). This note uses source
inspection and the existing accepted CPU report; no new benchmark or GPU work
was performed. B/S/M/P is a reasonable bounded screen. Its queue variants change
chunk size and both watermarks together, so a gain identifies that combined
policy, not one isolated mechanism.

The accepted `h100_integrated_repair_cpu_v1/report.json` records these means over
the ten measured owned-B requests:

| Existing owned-B observation | Mean per request |
|---|---:|
| Complete client wall time | 124.284119 ms |
| Client system / user CPU | 123.178300 / 0.677800 ms |
| Client minor / major faults | 64,001 / 0 |
| Sender system / user CPU | 29.850100 / 32.843100 ms |
| Sender minor / major faults | 0 / 0 |

Client CPU time is close to wall time. That supports substantial kernel work
during receipt, rather than a large obvious interval waiting to be scheduled.
It does not separate demand-zero faults, copying socket data, networking work
and other kernel overhead. `cpu_probe.py:104` takes process-wide rusage snapshots
around slightly wider boundaries than its wall timer; their difference is not
an exact blocked-time measurement. Sender and client CPU work can run
concurrently and must not be added to request latency.

`djinn/core/dtype_registry.py:107` allocates a fresh CPU `torch.empty` and exports
its byte view. It performs no explicit page initialization. In
`djinn/wire/owned_response.py:99`, allocation is timed before the receive loop
writes that destination. The earlier approximately 0.129 ms allocation span
therefore does not include all physical-page costs. The approximately 64,001
minor faults are consistent with first writes spanning 64,000 4 KiB payload
pages plus alignment/boundary effects. Fault counters count events, not elapsed
fault cost, and include other process activity. They are not bytes copied or
proof that the entire 123 ms system time is fault handling.

The host read-only check reports `PAGESIZE=4096` and transparent huge pages and
defragmentation both set to `madvise`. This does not establish the actual page
size of each Torch allocation. P moves first writes into an explicit timed
phase; it does not eliminate their page-allocation work.

P must write each destination page, including an alignment-dependent final
page, using the actual host page size. Reading untouched storage is neither a
safe data operation nor a reliable way to allocate private writable pages.
Sparse page touches and full-buffer zeroing have different extra store traffic;
record the chosen operation exactly. Keep allocation and touching inside the
request/episode timer as planned. If a wrapper touches pages inside the existing
allocation helper, the production `allocation_ms` already includes that work:
do not add the separately recorded touch time a second time. A shorter receive
span with unchanged total latency is cost movement, not an optimization.
Touching also changes when the sender encounters backpressure, so the change in
receive duration alone is not isolated fault cost.

The installed CPython source root is
`/mnt/djinn-replay/python/cpython-3.11.16-linux-x86_64-gnu/lib/python3.11/`.
Its `asyncio/selector_events.py:1041` initially tries `socket.send` directly;
unsent bytes are copied into a transport-owned bytearray at line 1077.
Consequently, the segmented sender can still copy partial sends. Zero sender
minor faults do **not** mean zero copies: an already resident reusable transport
buffer needs no new page fault. `get_write_buffer_size()` observes that user
space queue, not kernel socket buffers or complete client receipt. B/S/M retain
maximum queue checks of high watermark plus one chunk plus nine header bytes.
Smaller queues may reduce retained/copying work, or increase calls and stalls;
source inspection alone does not establish the direction.

`asyncio/streams.py:164` returns immediately from `_drain_helper` unless the
protocol is paused. `asyncio/selector_events.py:403` similarly tries
`sock.recv_into` immediately and creates a readiness waiter only if it would
block. Thus neither an `await`, a drain count nor a receive-chunk count is an
event-loop suspension count. Voluntary/involuntary context-switch deltas are OS
scheduling observations, not callback counts, socket wakeups, or proof that one
drain caused one switch. A single suspension may involve multiple callbacks;
callbacks may run without an OS context switch. Aggregate drain time includes
backpressure and overlap with receiver work, and cannot be added to receipt
time. Counters must forward unchanged objects, use bounded storage, and avoid
per-chunk event records or payload scanning that would dominate the comparison.
Even aggregate write/drain timers run approximately 16 times as often in S and
four times as often in M as in B for the full payload. This can conservatively
mask a queue-policy gain. A failed screen therefore does not prove that every
uninstrumented smaller-queue implementation is slower. Process CPU accumulated
across an awaited drain also includes the process's transport callbacks; it is
not CPU consumed solely inside the drain helper.

The paired >=5% complete-episode screen is a practical advance rule, not a
confidence interval. Preserve fresh independent outputs and common close,
source, numerical, resource and cleanup gates. Do not infer a H100 improvement
from this CPU screen or equate the synthetic source's cache behavior to fresh
GPU-produced output. Keep deterministic/uninitialized-fill settings, socket
options, thread counts and instrumentation identical except for the declared
variant. No global huge-page, socket-buffer or scheduler changes belong here.

If none passes, retain the qualified runtime and stop this screen. A separately
authorized next investigation could compare the bounded transport against a
raw-socket sender that owns its accepted socket from creation and retains views
through awaited sends. That would test removal of the transport bytearray copy
and its callbacks while keeping the same receiver and complete endpoint. It
must not call raw socket APIs on a descriptor still owned by an asyncio
transport. The current evidence motivates that possibility but does not justify
implementing or running it now. Kernel first-touch/copy attribution would still
need its own scoped measurement; output sampling, buffer reuse while clients
retain tensors, and untimed prefaulting do not solve this contract.

Another untested possibility is a fresh per-allocation mmap advised with
`MADV_HUGEPAGE` and exposed through `torch.frombuffer`. That changes allocator,
page policy and backing lifetime together, may introduce huge-page allocation
or defragmentation costs, and has no demonstrated benefit here. It would need
new capacity/lifetime checks, complete ownership tests and fair baseline
treatment. It is not an additional variant or a reason to change global OS
settings within this plan.
