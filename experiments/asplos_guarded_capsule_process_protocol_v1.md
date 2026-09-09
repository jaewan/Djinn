# Guarded capsule separate-process protocol v1

Status: **FROZEN AFTER DEVELOPMENT SMOKE, BEFORE CONFIRMATORY RUN**

The development smoke demonstrated that the transport can run. It is excluded
from the confirmatory result. This protocol freezes the stronger correctness
conditions before adding the native-output oracle and committing the transport.

## Scope

One host, loopback TCP, one A40 worker process, and two sequential fresh client
processes launched with `CUDA_VISIBLE_DEVICES=""`. The application is pinned
DistilGPT2 revision `2290a626...` under the H-GSC2 static-graph capsule. This is
not a physical-network, concurrency, failure-recovery, or performance result.

## Required properties

1. Server PID and both client PIDs are distinct; the two client PIDs are also
   distinct.
2. Each client reports CUDA unavailable and constructs only CPU inputs. Returned
   tensors materialize on CPU.
3. Callable code and module weights are registered only on the worker. The wire
   protocol accepts typed tensor/scalar trees plus capsule/request identity, not
   pickle or client-provided callables.
4. The first request executes and the same request from the second fresh process
   replays. Both responses bind the same program digest and `STATIC_GRAPH`
   certificate.
5. Both output digests equal a native server-side reference produced from the
   same pinned model, inputs, dtype, and runtime regime. Shape is
   `[1,13,50257]` and every value is finite.
6. The non-pickle continuation representation preserves output tree structure,
   alias partition, shape, stride, offset, dtype, and bytes. Unit plants cover a
   base/view output pair over TCP.
7. Reusing request identity with different input content refuses; an unknown
   capsule refuses.
8. Framed request/reply application bytes are counted at the client. They are
   descriptive and explicitly exclude TCP/IP, retransmission, and kernel-stack
   bytes.
9. Server termination leaves no listener or GPU process.

## Result rule

PASS requires all nine properties. Any absent native oracle, visible client
GPU, PID reuse, failed replay, output mismatch, accepted identity conflict,
pickle/callable ingress, or leaked server makes the result fail or indeterminate.

Passing establishes only a real software/process boundary on one host. It
authorizes physical-host deployment work but no paper-level disaggregation or
performance statement.
