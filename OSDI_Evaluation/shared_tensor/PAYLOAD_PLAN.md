# Payload-dominated sharing contract — 2026-09-19

This gate extends the explicitly bounded remote tensor profile; production still
defaults to 16 MiB/session. The worker owns and negotiates the selected limit at
OPEN. A client mismatch is refused before session admission. Framing, ingress,
worker retained bytes, host parking, transient copy-on-write and complete output
delivery remain independently bounded.

Each client owns one mutable square float32 tensor and reads one immutable shared
tensor of the same size. One grouped `add_` performs a private transactional
write. Every turn materializes and byte-compares the complete updated tensor,
then parks selected owners. This avoids retaining workload-created temporaries;
the physical pressure is persistent payload plus one qualified COW allocation.

Two payloads are selected: 4096 square (64 MiB/tensor) and 5792 square
(134,189,056 bytes, 127.97 MiB/tensor). The respective profiles are 256/512 MiB
per session, 1/2 GiB worker backing and 1/2 GiB pinned-host backing. The worker
retains the observed 256 MiB VMU Text slab. A fixed external ballast leaves 960
MiB or 1472 MiB usable after the same physical 64 MiB reserve used previously.

Three return regimes are distinct:

- resident: all owners are admitted simultaneously and remain resident;
- burst: owners are admitted, warmed and parked sequentially, then return at
  the same due time;
- sparse: the same sequential admission, with three-second client staggering
  and a per-client period spanning the full cohort (12 seconds for four clients,
  24 seconds for eight). This prevents a later turn from aliasing an earlier
  turn of another client.

Sequential admission is part of the phase contract. It asks whether state can
outlive residency when not every client must first coexist resident. Burst and
sparse use identical state, warmup, output and parking semantics; only their
return schedule differs. A failed or ambiguous operation is never retried.

The three arms remain production Djinn, a fixed-program centralized native
sharing/offload reference, and independent native CUDA processes. Centralized
native is the required control: a parking benefit shared by it is a benefit of
centralization/nonresidency, not unique to Djinn. Independent processes retain
their contexts while parked and may return unused allocator cache.

Primary cells are 4-client 64 MiB resident/burst/sparse at 1 GiB, followed by
4-client sparse and 8-client resident/burst/sparse 128 MiB at 1.5 GiB. The 64
MiB cells retain the aggressive two-second lease. The 128 MiB positive cells
use ten seconds, above the measured complete-response operation bound; a matched
four-client two-second negative preserves the observed renewal incompatibility.
This is an explicit workload/lifetime contract, not a silent relaxation. Every
successful client performs two measured turns plus an exact post-owner-close
survivor update. SLOs are 5 and 10 seconds respectively. All failures remain in
the denominator. Eight is a tested cohort, not an inferred maximum.

The fixed ballast, 20 ms driver samples, full source archive, exact placement
inventory and cleanup requirements from `PRESSURE_PLAN.md` continue to apply.
This is loopback process separation, not cross-host performance. Short timings
are descriptive because affinity is unrestricted and the acquisition is aimed
at capacity/regime identification.
