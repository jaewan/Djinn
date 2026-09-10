# Merged-source A40 actual13B functional qualification

The merged runtime passed fresh actual Llama-2-13B qualification on A40:
cut10 **32/32**, then cuts1/10/20/30/39 **136/136**, with all75 full outputs.
The five-cut reader sets `actual_model_qualified=true` and
`performance_comparison=false`. This does not qualify retirement-image modes,
70B execution, historical H100 measurements, application quality or performance.

## Source and acquisition

All four roles captured HEAD `623df4c8eb9ce690a1fd15c20cddbc4394cb72a3` in
`work/h100-integration-20260910`. This retains the H100/A40 merge, the imported
capacity packet (`bf835cf`) and the opt-in owning observer (`623df4c`). No Djinn
runtime file changed during this work. The owning retirement observer is not
installed in the separate actual13B harness used here.

Model: `meta-llama/Llama-2-13b-hf` at
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`. Cached checkpoint bytes were freshly
verified by preparation and the inherited role boundaries. The deterministic
2048-token mechanism fixture, FP16/eager execution and complete FP32 output
contract are unchanged. This is not reconstruction of an unknown original
cloud input. Complete output shape is `[1,2048,32000]` (250MiB each).

Hardware: A40 UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`, driver560.35.03,
46,068MiB reported total. Environment: Python3.11.0, Torch2.8.0+cu128,
Transformers4.44.2. The exclusive UUID-bound guard used the shared lock directory
`/tmp/djinn-resource-locks` and a900s deadline. All roles returned0, with no
foreign GPU process or remaining owned process/context. No peer was terminated.

| Sequence | Outcome | Whole guarded duration |
|---|---|---:|
| Native cut10 | Completed | 223.464s |
| Public cut10 | Completed | 301.165s |
| Independent cut10 audit | 32/32 accepted | Not a timing arm |
| Native five cuts | Completed | 323.333s |
| Public five cuts | Completed | 375.775s |
| Independent five-cut audit | 136/136 accepted | Not a timing arm |

Guard durations include checkpoint/source validation, setup, execution, output
preservation and cleanup. They are not request latencies and must not form a
Djinn/native performance ratio. The native acquisition includes recomputation
and retained reference cases; its role is numerical qualification, not a matched
service benchmark. All comparisons used fresh local reference outputs.

## Implementation and CPU evidence

- Imported the formerly uncommitted A40 capacity package and its 141-file local
  custody manifest. The primary70B Accelerate success and32GiB placement's swap
  abort retain their original, distinct standing. No70B rerun occurred here.
- Added an opt-in owning receive observer and independent version2 body reader.
  Actual receive-buffer views are retained; no reserialization is called
  original wire evidence. Receive hashing is charged inside the instrumented
  endpoint; persistence occurs afterward. It is not a lean timing observer.
- 240 focused tests passed, including25 new observer/reader cases, a250MiB
  complete body, mutation/refusal tests, legacy recorder checks and capacity tests.
- A separate13B/guard selection passed108 tests plus98 separately reported
  subtests. No full-repository suite was run. XML records are in the capture root.

## Evidence and remaining work

Local root: `artifacts/integration_a40_20260910/` in this integration checkout.
`prepare/`, `native10/`, `public10/`, `audit10/`, `scope_allcuts.json`,
`native5/`, `public5/`, `audit5/`, their guard logs/censuses/status and both CPU
XML records are preserved. Per-role and audit manifests contain full source and
output identities. The enclosing [custody record](MERGED_A40_QUALIFICATION_CUSTODY_20260910.json)
covers3,283 files/23,968,265,157bytes with full hash verification; this is
local evidence, not an independent backup or Git-hosted raw-data archive.

1. Finish the retirement observer's versioned scope/entrypoint/source binding.
   CPU adapter success does not make the legacy retirement launcher compatible.
2. Use this accepted five-cut pair to prepare fresh three-arm timing qualification
   (Djinn, capable retained, recompute). Only after all arms pass may a bounded
   prospective comparison run. Do not compare these guard durations.
3. Resolve70B resource/oracle/loading readiness separately. The13B result does
   not establish larger-than-HBM or L4 capacity behavior.
4. Acquire H100 raw evidence when available to independently verify its reported
   results. Its absence does not block new local measurements. No historical
   H100 claim was independently revalidated by this A40 run.

No publication campaign, paper edit, further transport optimization or remote
GPU execution occurred. Follow-up documentation does not change tested runtime.
