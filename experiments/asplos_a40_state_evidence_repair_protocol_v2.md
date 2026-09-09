# A40 explicit-state evidence repair protocol v2

This supersedes v1 only after its first sealed trial ended `R3_record_not_repaired`:
`a40_state_evidence_repair_v1_20260815_6339615_b2026081301_01_client_offload`
had complete output/state correctness but client-side accounting omitted two
capability-negotiation control frames that the server observed.  That artifact
remains retained negative evidence and is not a v2 sample.

All v1 fixture, arms, seeds, randomized orders, trial units, endpoints,
timeouts, artifact rules, and exclusions remain unchanged.  The sole amendment
is the following prospective completeness requirement.

## Control-frame completeness

Every application frame opened by the experiment's CPU client, including
capability negotiation, phase signaling, persistent-state operations, and raw
subgraph execution, must emit one client-send/client-receive receipt and one
server-receive/server-send receipt.  Each receipt uses the v1 schema and records
the exact `[type][length][payload]` application frame bytes.  Control frames
have zero logical tensor payload unless their serialized request/response
contains a tensor.  Endpoint reconciliation compares both directions' count,
serialized bytes, and logical payload; zero-frame equality is not acceptance.

Any unpaired, duplicate, malformed, or otherwise unreconciled frame causes the
entire trial to fail.  No v1 artifact, path, outcome, or timing is reused.
