# What the original notebooks record

An independently collected notebook trace contains a person fitting, evaluating, revising, and evaluating a named model again. A separate interpretability notebook records a GPU intervention changing a prediction. Establishing that another user used the returning researcher's GPU memory during such a revision requires a linked allocation record.

## An observed human revision

On May 6, 2023, a JuNE participant fitted a 50-iteration CatBoost estimator, then ran a cell predicting on `pool_val` and printing weighted F1 (actions 12118–12122). They rebound `catboost_clf` to a newly constructed 1,000-iteration estimator and fitted it (12123/12281). This finished at 18:54:26.466. A different participant counted matching rows in a dataframe from 18:54:27.891 to 18:54:27.930 (12282/12283). At 18:54:29.011 the first participant submitted the same prediction and scoring cell against the revised estimator (12284/12285). All five cells completed without a logged error. These times came from the participants' browser clocks. The data preserve output types and byte counts for the two scoring cells, so the change in F1 is unknown. Both constructors used CatBoost's CPU default. The four previously identified fit–read intervals include this case. [JuNE release](https://huggingface.co/datasets/JetBrains-Research/JuNE/tree/7a8e88e95b2914a2986cdcbc1fcdb4de46605723) · [Original logger](https://github.com/konstantgr/jupyter-logs-mining-extension/blob/43b98cd58b99acc0843bf91d13e1ff598a0abbd8/mining_extension/static/main.js#L121) · [CatBoost settings](https://catboost.ai/docs/en/references/training-parameters/processing-unit)

## An observed GPU intervention

TransformerLens's saved Jacobian Lens notebook identifies Gemma-2-2B on CUDA in cell 4. In cell 12, clamping a run of “Most people in France speak” changed the leading token from “French” to “Mandarin.” The kernel recorded that cell from 07:38:51.568481 to 07:38:52.444400 UTC on September 9, 2026. The helper creates the clean activation cache and consumes it within that call. The file gives a current-versus-baseline scientific answer, with no recorded peer or later request for that donor. Cell indices throughout this audit are zero-based in the saved file. [Authors' pinned notebook](https://github.com/TransformerLensOrg/TransformerLens/blob/402647fd4d12cf6e3cc94c785e59f427f7491225/demos/Jacobian_Lens_Demo.ipynb)

Across the frozen four-project corpus, 239 of 828 code cells in 16 of 52 notebooks included kernel busy and idle times. The earlier census classified nine notebooks as cross-cell patch workflows. Three of those retained usable clocks. The table measures each code cell's idle timestamp to the next code cell's busy timestamp in saved file order. Every adjacent code-cell pair in these three files supplied both timestamps. [Frozen source manifest](../../../tensor_state_study_a40_20261202/protocols/public-corpus.json) · [Original classifications](../../../tensor_state_study_a40_20261202/census.csv) · [Computed results](notebook-timing.json)

| Notebook | Adjacent pairs | Median gap | Maximum gap |
|---|---:|---:|---:|
| [Attribution Patching](https://github.com/TransformerLensOrg/TransformerLens/blob/402647fd4d12cf6e3cc94c785e59f427f7491225/demos/Attribution_Patching_Demo.ipynb) | 42 | 0.961 ms | 17.107 ms |
| [Natural Language Autoencoders](https://github.com/TransformerLensOrg/TransformerLens/blob/402647fd4d12cf6e3cc94c785e59f427f7491225/demos/Natural_Language_Autoencoders_Demo.ipynb) | 22 | 1.195 ms | 2.856 ms |
| [Direct Path Patching](https://github.com/TransformerLensOrg/TransformerLens/blob/402647fd4d12cf6e3cc94c785e59f427f7491225/demos/direct_path_patching_ioi.ipynb) | 5 | 1.149 ms | 1.610 ms |

Across all 69 pairs, the median gap was 1.010 ms. User submission times, independent arrivals and deadlines are unobserved. Across the wider corpus, one file has a positive interval longer than 100 ms (11 h 59 min 13.654 s). In that file, cells 3→4 move backward by nearly 12 hours, cells 4 and 5 have no saved execution counts, and cell 6 runs two fresh forwards without reading cell 5's activation cache. These records cannot establish that a user returned to a live cache after 12 hours. [SantaCoder source](https://github.com/TransformerLensOrg/TransformerLens/blob/402647fd4d12cf6e3cc94c785e59f427f7491225/demos/Santa_Coder.ipynb)

## Public intervention services

Neuronpedia exposes named custom steering vectors, adjustable strengths and default-versus-steered responses. Its published schema stores the vector values in a database and describes sending them to inference with each request. The example supplies a realistic application and a baseline for retaining small vectors. NNsight documents a queue per model and execution on an available loaded copy, with saved values returned to the caller. Neither public interface documents an export joining the exact revision consumed to another principal's memory allocation on the same device. [Neuronpedia steering](https://docs.neuronpedia.org/steering) · [Pinned vector schema](https://github.com/hijohnnylin/neuronpedia/blob/234e1d530950d764af58ddc48bd4d4f3bf65e440/apps/webapp/prisma/schema.prisma#L1577) · [NDIF execution](https://nnsight.net/ndif/how-it-works/)

## Patchscopes on the revised runtime

The authors' three GPT-2 and GPT-2 Medium display cells specify 190 source/recipient layer pairs. The CPU replay compared the upstream intervention, compact native PyTorch, and Djinn's stored, exact-version activation hooks. All 190 full-logit tensors matched across the three implementations, and all rows reproduced the archived results. The intervention changed full logits for 188 pairs and the top token for 176. Three additional, deliberately constructed donor selections A/B/A also reproduced the archived full outputs. Djinn's frontend checked the state ID and revision on all 193 hook reads. Each selected handle was at revision 0, including the A/B/A selections of previously captured donors. The original driver substitutes an in-process coordinator and lease service. This qualification covers hook execution and receipt validation. Recovering a remote session, bounding peer latency and resolving a concurrent replacement each require a separate test. [Original Patchscopes authors' notebook](https://github.com/jeanne-s/Patchscopes/blob/1a6597ca1d1769db5eb2231db4f3d3d29679ebc7/attribute_extraction.ipynb) · [Archived per-pair results](../../../workload_validation_20261203/patchscopes-results.json) · [Revised-runtime summary and pins](patchscopes-cpu.json)

The adapter imports the archived workload builder, full-output comparison and native baseline. It copies the selected runtime's Python and YAML sources, loads Djinn from that copy, supplies the local lease registration interface, and verifies the hook read receipts. The summary records the copied tree's digest and the latest commit that changed `djinn/`. The invocation below uses the pinned GPT-2 snapshots already in the local Hugging Face cache and fetches three hash-verified upstream source files. It performs no timed comparison. Supplying the recorded source digest prevents accidental qualification of another runtime. [Replay adapter](replay_patchscopes_cpu.py)

```sh
runtime_hash=$(python -c 'import json; print(json.load(open("patchscopes-cpu.json"))["runtime_source_sha256"])')
../../../.venv-a40-py311/bin/python -B replay_patchscopes_cpu.py --require-runtime-sha256 "$runtime_hash"
```

The separate runtime regression run on commit `bcb551b` passed 1,852 tests with 44 skipped. Its loopback test exercised the actual client lease renewal and close protocol while another owner completed work. The public GPT-2 wrapper test exercised an exact-version patch and checked its retained KV before and after the forward. Reproduce from the runtime checkout root with the handoff environment. [Loopback test](../../tests/test_model_activation_handle_lifecycle.py) · [Public wrapper and KV tests](../../tests/test_conditional_probe_capture.py)

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  ../.venv-a40-py311/bin/python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short \
  @tests/runtime_contract_regression_files.txt tests/test_activation_grid.py tests/test_exact_prefill_handoff.py \
  tests/test_physical_kv_placement.py tests/test_remote_contract_dispatch.py tests/test_asplos_m0_session_lease.py \
  tests/test_asplos_m0_persistent_state.py tests/test_supervisor_metadata_inspection.py \
  tests/test_supervisor_bounded_receive.py tests/test_supervisor_bounded_delivery.py \
  tests/test_supervisor_admission.py tests/test_worker_supervisor.py
```

## Reproduce

From this directory, the first command reads the four immutable Git trees, verifies the complete manifest and all 52 blob hashes, and compares the result to the archived JSON. The second uses the local handoff archive. Both require only Python 3.11 or newer and leave every notebook unexecuted. The third separately verifies the original JuNE parquet checksum, row identities, cell completions, estimator replacements and read targets. It requires PyArrow.

```sh
python -B notebook_timing.py | cmp - notebook-timing.json
python -B notebook_timing.py --corpus ../../../tensor_state_study_a40_20261202 | cmp - notebook-timing.json
python -B notebook_timing.py --june | cmp - june-revision.json
```
