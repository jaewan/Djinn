# Guarded capsule separate-process result v1

Status: **LOOPBACK PROCESS CORRECTNESS PASS; PHYSICAL NETWORK NOT TESTED**

Protocol: commit `3bff293`. Transport implementation: commit `6b88a81`.
The confirmatory record is under
`artifacts/asplos/guarded_capsule_process_20260820_6b88a81/`.

One A40 worker process served the pinned DistilGPT2 static capsule over bounded
canonical JSON framing and a typed non-pickle continuation payload. Two fresh
client processes were launched sequentially with `CUDA_VISIBLE_DEVICES=""`.

All frozen properties passed:

- server PID 2353388 and client PIDs 2353501/2353602 were distinct;
- both clients reported CUDA unavailable, used CPU inputs, and received CPU
  output shaped `[1,13,50257]` with finite values;
- both outputs and the server-side native reference had SHA-256
  `91a51ac...d8b32`;
- the first request executed and the second fresh process received an
  idempotent replay with the same program digest and `STATIC_GRAPH` evidence;
- the client counted 1,609 framed request bytes and approximately 1.744 MB of
  framed reply bytes, including its describe call; these are application-frame
  bytes, not total network traffic;
- unit plants preserve a base/view output's alias topology over TCP and refuse
  unknown capsules and request-identity/content conflicts; and
- after termination the listener was closed and the server PID was absent from
  GPU compute processes.

The client used the same matched CUDA-capable PyTorch build with devices hidden,
not the historical CPU-only venv. That older venv lacks `psutil` required by
the repository package and was preserved rather than silently modified.

This result closes the software process-boundary feasibility item. It does not
measure physical-host networking, transport latency, concurrent sessions,
worker crash/restart, or multi-tenant resource benefit. Those remain mandatory
before a disaggregation or ASPLOS systems claim.
