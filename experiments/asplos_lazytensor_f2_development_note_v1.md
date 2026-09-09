# F2 first count — DEVELOPMENT DATA, not a result

Protocol: `experiments/asplos_lazytensor_causal_advantage_protocol_v1.md` §4,
which declares a comparison **indeterminate** when "spans were altered after
numbers were read", and
`experiments/djinn_g4_ray_substitution_accounting_v2.md` §9.3, which makes a run
development data when rules are reinterpreted after seeing counts.

## What was counted

| adapter | SLOC |
|---|---:|
| `djinn_w1_adapter` | 4 |
| `ray_w1_adapter` | 11 |
| `djinn_w2_adapter` | 9 |
| `ray_w2_adapter` | 19 |

On their face these satisfy `C_D <= 0.5 * C_R` on both workloads and would mean
F2 does not fire — the first comparative measurement in this campaign that
favours Djinn.

## Why it is being discarded

**The accounting was asymmetric, in Djinn's favour.** The Ray adapters count
service construction (`TensorService.options(...).remote()`) and session
lifecycle (`open_session`, `close_session`). The Djinn adapters count **no setup
at all**: `djinn.init(...)` was called by the harness, outside the counted span,
because Djinn auto-initialises on first use. Djinn's connection setup is
therefore invisible to the count while Ray's is fully charged.

I found this **after** reading the counts. Under the frozen rules that makes this
run development data regardless of whether a corrected count would still favour
Djinn. Given that this project has twice had to withdraw a Djinn-favourable
reading — the G4 overall verdict, and my own 3.39 GB diffusion figure — the
correct response is to discard rather than to patch and keep the number.

## What the corrected count must do

1. Charge **both** arms for connection or service setup, or charge **neither**,
   and report the amortised form separately since setup is per-session while the
   tensor program is per-request.
2. Remove the redundancy in `ray_w2_adapter`, which passes `handle_id` both in
   `handle_ids` and in `inputs`. That inflates the Ray arm and is my error, not
   the baseline's.
3. Freeze both arms' spans and **seal them before any count is read**, as G4
   froze Arm D before Arm R existed.

No F2 verdict is reported. No number from this note may be cited.
