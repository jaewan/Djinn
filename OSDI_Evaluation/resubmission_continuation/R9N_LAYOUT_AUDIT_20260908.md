# R9-N: exact placement and traffic audit

2026-09-08. Read-only reconstruction of frozen R9-I qualifications, followed by
stdlib-only audit/helper tests. This document does not claim a new GPU result.
Master-plan §14.26 and the root agent's N0 claim card govern any next acquisition.

## Decision

**There is one concrete bounded candidate, not a prediction of a latency win.**
At the old 39.5-GiB ring, sharing OPT's resident embedding/output alias cannot
buy another resident decoder layer. It remains 269,914,112 bytes short. However,
one exactly derived **39.75137710571289-GiB** ring, coupled with alias-aware
resident allocation, can fit tail33 plus the existing whole-layer staging slot.
The same larger ring without alias sharing instead fits **tail33 but streams
the late `lm_head` block**. Thus a same-capacity legacy/candidate qualification
can isolate the layout repair, but a fresh old 39.5-GiB tail32 control is also
required: the derived legacy profile moves more bytes than that old profile.
NN tail33 remains unchanged and the common whole-device ceiling stays 40 GiB.

This is a revised profile, not an improvement established at the old 39.5-GiB
profile. It requires fresh complete peak observation. No measured timing is
available for either newly derived Djinn arm, and no timing effect is predicted.

## Frozen observations and exact accounting

Inputs are the repaired-source v2 qualification captures:

- `artifacts/resubmission/20260908_r9i_qualify_opt_djinn_tail32_one_b0_v2`
- `artifacts/resubmission/20260908_r9i_qualify_opt_nn_tail33_b0_v2`

`r9n_layout_audit.py` pins both manifest identities, validates the consumed raw
JSON and selected copied source members, and checks 288 operation events per
arm against independently constructed OPT tensor geometries. This is not a
rerun of their numerical oracle or validation of every tensor artifact.

OPT-30B has 48 equal decoder layers. Each fp16 layer is **1,233,311,744 B**
(1.1486110687 GiB), independently reconstructed from its 16 parameter shapes
and checked against the NN materialization records. Embedding/output storage
is **720,699,392 B**; positions are 29,388,800 B; final norm is 28,672 B.

| Quantity | Djinn tail32-one | NN tail33 |
|---|---:|---:|
| Unique resident weight geometry | 40,216,092,672 B | 41,449,404,416 B |
| Named resident payload / ring footprint | 40,936,792,064 B | Not a ring |
| Explicit ring staging | 1,233,311,744 B | No whole-layer ring reservation |
| Ring slack | 242,698,240 B | Not applicable |
| Ring backing | 42,412,802,048 B | Not applicable |
| Largest observed streamed tensor | Whole 1,233,311,744-B block copy | 411,041,792 B |
| Weight copies per full forward | 16 layers: 19,732,987,904 B | 15 layers: 18,499,676,160 B |
| Weight copies per complete six-output episode | 59,198,963,712 B | 55,499,028,480 B |

NN's ready-state `cuda_allocated` is **exactly 41,449,404,416 B**, matching its
33 resident layers plus one shared embedding/output allocation and positions/
norm. The named Djinn ledger includes embedding and output separately. All
its recorded resident payload and footprint bytes are equal: **alignment
waste is zero for this model**, not an unexplained missing part of the gap.

The source-backed tied-storage geometry is not a new observation of live
addresses inside the old Djinn process. `weight_hooks._bind_resident_params`
iterates both names; when they are the same Parameter, the last binding updates
both uses, while both separately allocated ring regions remain reserved. The
correct values can therefore survive despite duplicate reservation. A new
alias implementation must observe actual shared storage, not merely rename
the old `resident_weight_bytes` field.

The three full operations are donor, recipient capture, and B. The three suffix
operations start after cuts 15, 27, or 39 and copy no weights in either arm.
Consequently the exact episode difference is:

`3 × 1,233,311,744 = 3,699,935,232 B = 3.4458332062 GiB`.

This produces the published rounded **55.133 vs 51.687 GiB**, or 6.6667% more
bytes for Djinn using NN as denominator. It is the one-layer residency gap,
not an accounting contribution from phase RPCs, state copies, or alignment.
It does not prove that extra weight traffic causes all of the latency gap.

## Why simple fixes do not suffice at the old profile

The existing fractional layout in `djinn/backend/runtime/ring_buffer.py`
reserves its aligned largest-block slot first, selects complete resident blocks,
and only then exchanges equally sized layers to obtain the declared tail.
It separately allocates each named resident parameter. The captured source is
hash-bound in the audit; the relevant current routines are
`_resident_block_indices` and `_register_with_fractional_residency`.

Available space after ideal alias sharing is only:

`720,699,392 + 242,698,240 = 963,397,632 B`.

This is **269,914,112 B short** of one layer. Alias-only sharing at an unchanged
39.5-GiB allocation therefore does not alter the full-forward copy count.
Similarly, replacing whole-block staging by an optimistic largest-tensor slot
would save 822,269,952 B, but that saving plus old slack remains 168,343,552 B
short without alias sharing. Moreover, sub-block staging would require new
execution/lifetime machinery, not merely a smaller slot-size constant.

Neither argument establishes a general lower bound for arbitrary placements.
They rule out two particular claimed one-change wins under this profile and
make sub-block streaming a poor fit for the one-repair N2 scope.

## One derived profile within the unchanged common ceiling

Use the geometry, not a capacity sweep:

`33 × layer + one_embedding + positions + norm + one_layer_slot`

`= 42,682,716,160 B = 39.75137710571289 GiB`.

| Derived profile field | Bytes |
|---|---:|
| Unique resident payload | 41,449,404,416 |
| Existing whole-layer staging | 1,233,311,744 |
| Slack | 0 |
| Increase over old ring | 269,914,112 |
| Remaining under 40 GiB before all other live allocations | 266,956,800 |
| Legacy same-capacity shortfall for 33 layers **and resident head** | 720,699,392 |

**Correction after independent runtime review:** the initial version incorrectly
concluded that legacy stays at tail32 at the derived capacity. That arithmetic
implicitly gave `lm_head` mandatory residency. The actual registration defaults
to `state_dict` order, and `_partition_into_blocks` preserves first appearance:
embedding/positions/norm, 48 decoder layers, then `lm_head`. At the derived cap,
legacy first-fit admits 33 decoder layers exactly, then cannot admit `lm_head`.
The tail policy exchanges layer indices but preserves that layer count and the
non-layer placement. This is now reproduced by executing the **actual frozen
partition and selector functions** on shape-only stand-ins, not by a second
handwritten first-fit model. Reordering the head first changes the result back
to tail32, and the new test explicitly discriminates this counterexample.

The corrected prospective byte predictions are:

| Configuration | Full forward | Each suffix | Complete episode |
|---|---:|---:|---:|
| Fresh old 39.5-GiB legacy, tail32/resident head | 16 layers | 0 | 59,198,963,712 B |
| Derived-cap legacy, tail33/streamed head | 15 layers + head | head | 59,823,224,832 B |
| Derived-cap exact aliases, tail33/resident head | 15 layers | 0 | 55,499,028,480 B |
| Unchanged NN tail33 | 15 layers | 0 | 55,499,028,480 B |

The same-capacity repair avoids **six embedding/output copies**, or
4,324,196,352 B per episode. The fresh old-profile contrast avoids only
3,699,935,232 B. Retain both contrasts; do not manufacture a larger win by
omitting the less wasteful old profile. These are byte predictions, not timings.

`UnifiedVMU.__init__` derives Data and Stack directly from `safe_capacity` times
their ratios. Text's separate cap does not redistribute its unused capacity.
Thus retaining the existing .96/.03/.01 ratios while changing only the Text and
ring cap uses previously capped Text headroom. The R9-I ready record gives
Data **1,367,455,825 B** and Stack **455,818,608 B**. These need not shrink if
startup available memory is unchanged. Assert actual budgets in the new run;
do not infer them merely from environment variables.

The old maximum observed execution overhead above the ring was about .0201
GiB. That makes a 40-GiB qualification plausible, but it is **not** a guarantee
for startup, allocator rounding, larger working inputs, or concurrent pressure.
The additional Text reservation reduces actual device headroom despite unchanged
logical private-state budgets. Full simultaneous use of the declared Data and
Stack capacities was not established before and is not established here.

The derived legacy and candidate profiles should therefore both use exactly
42,682,716,160 B, with the same source, lifecycle, precision, inputs and all-
operation peak observer; additionally reacquire the old 39.5-GiB legacy profile.
Existing NN tail33 keeps its qualified placement.
The gate must observe candidate tail33, 15 actual full-forward layer copies,
zero suffix weight copies, exact alias storage, the independent output oracle,
and complete resource/lifecycle qualification. Failure of any gate rejects the
candidate; do not increase capacity or weaken admission in response.

The repair must retain alias names for module bindings and region descriptors;
only exact compatible resident views may share storage. Distinct views, mixed
resident/streamed aliases, mutation, defragmentation, and multiple models cannot
be silently covered by this one named fully-resident-alias qualification.

## Validation and limits

- `20260908_r9n_layout_cpu_v1`: preserved initial failing test run. The helper
  assumed every event contained `copy_completions`; zero-copy suffix events
  omit the field. The passing positive control exposed that schema mistake.
- `20260908_r9n_layout_cpu_v2`: three tests pass, including **12 rejecting
  mutation subtests** for wrong placement, dropped/wrong-size copies, failed
  completion, unexpected suffix copy, slack/alignment change, missing case,
  changed NN map and doubled ready allocation. Missing completion records
  still fail whenever a nonzero copy count is expected.
- `20260908_r9n_layout_audit_v1`: CLI exits 0 and correctly checks 576 historical
  records, but its prospective `legacy_same_cap_shortfall_for_layer33_bytes`
  field ambiguously assumes a resident head and was misinterpreted as a tail32
  prediction. Preserve it; it is superseded for that interpretation.
- `20260908_r9n_layout_cpu_v3`: four tests pass, including the same 12 mutation
  subtests and the actual frozen partition/selector execution. Historical
  39.5-GiB placement reproduces, derived legacy is tail33/head-streamed, and
  changing head order changes the result as expected.
- `20260908_r9n_layout_audit_v2`: CLI exits 0, checks the 576 historical operation
  records, and emits the corrected prospective ledger plus both actual frozen
  selector results with exact input/source bindings.

These CPU runs used the exclusive host lock and preserved source/logs. No GPU
job, installation, runtime edit, commit, or historical artifact rewrite was
performed by this audit. Output correctness remains the prior qualification's
evidence; capacity feasibility and latency for the derived profile remain open.

**Research interpretation:** resolving the gap is a defensible engineering
experiment on the existing oversized operation, not a new exclusive algorithm,
task-quality result, or established paper contribution. Even successful byte
parity need not yield latency parity, and the informed incumbent remains the
right comparator. Host footprint and application value remain separate costs
and questions.
