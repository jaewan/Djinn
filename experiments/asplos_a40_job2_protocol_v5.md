# Prospective A40 Job 2 protocol v5

Status: implementation gate only; no operating envelope is declared.

This protocol supersedes v4 after both its retained Djinn N=1 trial and a
separately labeled pinned N=1 diagnostic produced identical continuation
divergence. Host parking is therefore not causal. A sealed local diagnostic
showed a synchronized GPU→CPU→GPU KV round-trip is bit-exact. The production
path instead materialized all output fields to CPU, including worker-owned KV,
then launched a nonblocking H2D copy outside the GPU guard before a custom stream
consumed it. V5 keeps KV resident on the worker device; the response sanitizer
continues to exclude it from the wire. No prior point is promoted or reused.

V5 retains the v4 contract and sequence: one reviewed commit must pass the full
CPU and M0 gates; a fresh 55-seed A40 reference precedes N=1; every output from
every client is exact-hash checked; registration and close are non-executing
barriers; missing state fails closed; admission and GPU queue expiry are typed
before launch; intrinsic telemetry is mandatory; workers and artifacts are fresh;
all crashes and cleanup failures count. Only a clean N=1 authorizes the fresh
Fibonacci ladder N=2,3,5,8,13,21,34,55. A candidate is frozen strictly inside a
typed boundary before 20 independent sustained trials and one beyond-envelope
check.

The v2 launcher parse failure, v3 missing-KV continuation divergence, and v4
cross-stream continuation divergence remain immutable audit evidence.
