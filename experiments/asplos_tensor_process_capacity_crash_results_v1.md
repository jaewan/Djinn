# Tensor Process capacity + ack-loss results v1

**Date:** 2026-08-21  
**Protocol:** `experiments/asplos_tensor_process_capacity_crash_protocol_v1.md`  
**Label:** `LOCAL_LOOPBACK` (in-process CUDA on one A40)  
**Status:** campaigns complete. **Not a paper result. Not two-host. Not an SLO.**

Unshared-Text is a strawman versus N cloned models. It is not a win over
equal-information sharing (EI shared matched Djinn’s token count at every N).

## Environment

- NVIDIA A40 idle at start (1 MiB, 0% util), `flock` on `gpu0-a40.lock`
- `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`
- Plants: `tests/test_tensor_process_capacity_crash.py` — 3 passed on CPU
  (plus 4 existing EI local plants still green)

```text
python -m pytest -q tests/test_tensor_process_capacity_crash.py

python experiments/tp/capacity_crash.py ack-loss --program tiny \
  --artifact-dir artifacts/asplos/tp_capacity_crash_20260821/tiny
python experiments/tp/capacity_crash.py ack-loss --program resnet18 \
  --artifact-dir artifacts/asplos/tp_capacity_crash_20260821/resnet18
python experiments/tp/capacity_crash.py capacity --program tiny \
  --artifact-dir artifacts/asplos/tp_capacity_crash_20260821/tiny
python experiments/tp/capacity_crash.py capacity --program resnet18 \
  --artifact-dir artifacts/asplos/tp_capacity_crash_20260821/resnet18
```

## Campaign B — ack-loss retry (primary edge vs equal-info)

After each intended step, a frozen RNG retried the identical request with
probability 0.5 (lost ack; worker already published). Native shadow did exactly
K steps.

| Program | K | Retries | Djinn versions | Djinn vs native K | EI versions | EI extra SGD | Decision |
|---|---:|---:|---:|---|---:|---:|---|
| Tiny | 32 | 18 | 32 | match `1e-7/1e-8` | 50 | 18 | `DJINN_EXACTLY_ONCE_EI_DOUBLE_APPLIES` |
| ResNet-18 | 8 | 6 | 8 | match `1e-7/1e-8` | 14 | 6 | `DJINN_EXACTLY_ONCE_EI_DOUBLE_APPLIES` |

EI wall clock is smaller (Tiny 41 ms vs Djinn 184 ms; ResNet 72 ms vs 238 ms)
because it skips CAS/replay. Its `correct_commits_per_s` is **0**: committed Data
is not the K-step program. Djinn extra_applies = 0.

This is the conspicuous edge against the equal-information substitute: exactly-once
publication under ack loss. It is not a latency win and not two-host.

## Campaign A — capacity / memory slope

ResNet-18, N up to 768 (protocol grid). No arm hit OOM or the 40 GiB allocated
budget. Decision: `SLOPE_HOLDS_UNSHARED_DID_NOT_BIND`.

| N | Djinn / EI-shared Text tokens | Shared bytes | Unshared tokens | Unshared bytes |
|---:|---:|---:|---:|---:|
| 1 | 60 | 42.7 MiB | 60 | 42.7 MiB |
| 4 | 60 | 43.1 MiB | 240 | 171 MiB |
| 64 | 60 | 49.8 MiB | 3,840 | 2.67 GiB |
| 256 | 60 | 71.5 MiB | 15,360 | 10.7 GiB |
| 768 | 60 | 129.2 MiB | 46,080 | 32.1 GiB |

At N=768, CUDA allocated: Djinn 268 MiB vs unshared 33.0 GiB. Unique Text tokens
on Djinn and EI-shared stay 60 for every N. Unshared tokens = 60N.

Tiny N=64: shared 4 tokens; unshared 256 tokens. Bytes never bind on an A40.

Reading: R+2ND is physically real and grows only in D. A 45 MiB frozen ResNet
does not OOM a 46 GiB card even with 768 naive copies (32 GiB). The slope is
the result, not a capacity cliff. Equal-information sharing matches Djinn;
the cliff, if claimed, is only versus a strawman that refuses to cache Text.

## Out of scope

- Happy-path RTT versus EI TCP (already measured; Djinn does not win)
- Physical two-host
- Pushing N past 768 after seeing the outcome
- Quoting these as SLO or paper exclusivity
