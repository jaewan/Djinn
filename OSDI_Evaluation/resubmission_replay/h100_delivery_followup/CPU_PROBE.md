# Four-variant CPU delivery screen

This implements the prospectively committed [PLAN.md](PLAN.md) using the existing
integrated CPU harness. It is a diagnostic of completed-result socket delivery,
not a model experiment, pure-bandwidth benchmark or production adoption test.
The immutable deterministic sender fixture is the existing full FP32
`[1,2048,32000]` output. Fixture construction and identity hashing precede all
timed episodes. Every client result receives fresh final storage inside its
request timer; five complete, independent 250 MiB outputs remain live through
the separate episode close acknowledgement. No final storage or page touching
is prepared outside those timers.

| Variant | Chunk / high / low | Client |
|---|---|---|
| B | 1 MiB / 1 MiB / 256 KiB | Current final owning receipt |
| S | 64 KiB / 64 KiB / 16 KiB | Same as B |
| M | 256 KiB / 256 KiB / 64 KiB | Same as B |
| P | Same as B | Fresh allocation with timed writable page touch |

All four call the production segmented serializer, bounded writer, and owning
receiver. S/M change both the chunk and watermarks; this matrix does not separate
their individual effects. P writes through a NumPy byte view at every 4096-byte
offset and at the final byte when necessary. This covers every OS page touched
by a possibly unaligned allocation. It neither copies the payload nor uses a
Python loop over pages. The diagnostic requires 4096-byte OS pages. It records
logical byte writes separately from the number of address-aligned pages.

The fixed warmups are B/S/M/P; measured episodes are B/S/M/P/P/M/S/B. There are
12 episodes and 60 complete output captures: 15,728,640,000 raw tensor bytes plus
metadata. The 900-second sequence, 120-second episode, 30-second startup,
4 GiB per-worker monitored RSS/address-space headroom, 120/130 CPU-second limits,
9 GiB available-RAM admission and 2 GiB disk reserve are inherited unchanged.
The new diagnostic writer permits at most 16,384 writes and 16,386 drains per
response; the original integrated writer's 2048 limit is unchanged. S needs
4000 payload chunks at the full geometry. Each queue bound remains high
watermark plus one chunk plus nine bytes. Deadlines, abort behavior and backing
ownership are the original production implementations.

Per-call allocation and receive observations contain monotonic wall intervals,
user/system CPU, minor/major faults and voluntary/involuntary context switches.
P's page-touch interval is **nested inside allocation**, which is already inside
the production allocation and full-request timers. Do not add it again. These
fault counters do not measure time spent servicing faults, and context switches
are OS observations rather than event-loop wakeups. The complete client episode
also includes between-request bookkeeping and close.

The writer stores only aggregate counts and timers. It records synchronous
write time/CPU, inclusive drain time/CPU, queue peaks, and the buffer-size change
across each synchronous `StreamWriter.write`. For the explicitly checked
CPython `_SelectorSocketTransport`, a nonnegative buffer delta is the number of
logical bytes appended by the transport, while submitted bytes minus that
delta were accepted by the direct send attempt. This does not count allocator
reallocation/memmove or kernel copies. The concrete `selector_events.py` and
`streams.py` paths and SHA256 identities are recorded before timing and checked
with source identity between episodes. Other transport implementations refuse.

Drain CPU includes transport callbacks and other process work executed during
the await; it is not the drain coroutine's isolated cost. A drain may return
synchronously. Writer counters themselves cost work: S has about 16 times and
M four times B's payload write/drain observations. Thus this screen can
conservatively reject a smaller-chunk candidate because of diagnostic overhead.
An H100 adoption comparison must use uninstrumented complete-episode timers.
Sender and client intervals overlap and must not be summed.

The reused harness keeps source clean/frozen, records exact child commands,
requires a fresh output directory, checks sampled CPU quietness and resource
admission, and reaps only its own children. Both sides finish timing before
full-output persistence, exhaustive checking or ownership mutation. After
close it records all five storage pointers again; policy contexts restore
original worker-local constants/functions before the next variant. No
production module is edited on disk. Sampled quietness is not continuous host
or memory-bandwidth isolation. Process lifetime RSS is not a resettable
per-variant high-water mark; the completed immutable source is shared between
requests, so this measures delivery of completed results only.

The independent reader checks the declared order, full outputs, ownership,
policy restoration, counters, source and cleanup. S/M/P pass the CPU screen only
if their first complete episode beats the first B by at least 5% **and** their
second beats the final B by at least 5%. Choose the passing candidate with the
lowest two-episode mean. This is screening repeatability, not statistical proof.
Do not compare the 40 measured responses as 40 independent replicates or treat
a faster allocation/receive subinterval as a faster complete episode.

CPU screening cannot establish an H100 speedup. Production adoption requires
the PLAN's separate source-bound short control, all-cut qualification and fresh
counterbalanced complete H100 episodes with >=5% repeatable gain. Generally
applicable improvements must receive fair baseline treatment. Preserve all
existing numerical, full-logit, lifetime, cleanup and exclusion contracts.

Tiny checks only, safe during development:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /mnt/djinn-replay/venv/bin/python -B -m pytest -q -p no:cacheprovider --import-mode=importlib \
 OSDI_Evaluation/resubmission_replay/h100_delivery_followup/test_cpu_probe.py \
 OSDI_Evaluation/resubmission_replay/h100_integrated_repair/test_cpu_probe.py
```

After root freezes source and selects the idle window, the acquisition command
is the following with a fresh output path:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /mnt/djinn-replay/venv/bin/python -B -m \
 OSDI_Evaluation.resubmission_replay.h100_delivery_followup.cpu_probe \
 run --full-size --out /home/jaewan/djinn-delivery-evidence/h100_delivery_followup_cpu_v1
```

The source roster in `cpu_probe.SOURCES` includes the original harness/runtime
files plus this package's protocol, tests, plan, mechanism review and independent
audit. Historical captures and executed source copies are never rewritten.
