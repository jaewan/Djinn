#!/usr/bin/env bash
# Sealed run of the six natural-workload gate, protocol v2 §13.
# Stages into a hidden .inprogress directory and only publishes the final,
# never-reused artifact path once every workload has a terminal record.
set -uo pipefail

REPO="/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos"
BASE="/home/anna_yoon/Djinn_asplos_A40_handoff_20260810"
VENV="$BASE/.venv-six-natural-v2-40e42b9"
PY="$VENV/bin/python"
SRC="$BASE/six_natural_sources_v2_40e42b9"
cd "$REPO" || exit 1

RUNNER_COMMIT="$(git rev-parse --short HEAD)"
FINAL="artifacts/asplos/natural_gate_v3_$(date +%Y%m%d)_${RUNNER_COMMIT}"
STAGE="artifacts/asplos/.natural_gate_v3_$(date +%Y%m%d)_${RUNNER_COMMIT}.inprogress"

if [ -e "$FINAL" ]; then echo "REFUSE: $FINAL exists; artifact paths are never reused"; exit 1; fi
if [ -e "$STAGE" ]; then echo "REFUSE: $STAGE exists; an interrupted path stays non-authoritative"; exit 1; fi
mkdir -p "$STAGE/logs" "$STAGE/assets"

export PYTHONPATH="$SRC/botorch:$SRC/pytorch_geometric:$SRC/diffusers/src"

# ---- environment lock -------------------------------------------------------
"$PY" -m pip freeze > "$STAGE/environment_freeze.txt" 2>/dev/null
sha256sum "$STAGE/environment_freeze.txt" | awk '{print $1"  environment_freeze.txt"}' \
  > "$STAGE/environment_freeze.sha256"
{
  echo "study_environment=$VENV"
  echo "base_site_packages_overlay=$BASE/.venv-a40-py311/lib/python3.11/site-packages"
  echo "source_root=$SRC"
  echo "python=$("$PY" -V 2>&1)"
  echo "pip_check=$("$PY" -m pip check 2>&1 | head -3 | tr '\n' ';')"
} > "$STAGE/environment_overlay.txt"

# ---- adapter and revisions --------------------------------------------------
sha256sum scripts/djinn_natural_workloads_v3.py | awk '{print $1"  djinn_natural_workloads_v3.py"}' \
  > "$STAGE/adapter.sha256"
{
  echo "head=$(git rev-parse HEAD)"
  echo "protocol_commit=$(git log -1 --format=%H -- experiments/djinn_natural_workload_oracle_protocol_v3.md)"
  echo "runner_commit=$(git log -1 --format=%H -- scripts/djinn_natural_workloads_v3.py)"
  echo "reducer_commit=$(git log -1 --format=%H -- scripts/analyze_six_natural_gate_v2.py)"
  echo "worktree_dirty_tracked=$(git status --porcelain --untracked-files=no | wc -l)"
} > "$STAGE/git_revisions.txt"

# ---- source manifests -------------------------------------------------------
for repo in examples tutorials botorch diffusers pytorch_geometric; do
  {
    echo "repo=$repo"
    echo "commit=$(git -C "$SRC/$repo" rev-parse HEAD)"
    echo "remote=$(git -C "$SRC/$repo" config --get remote.origin.url)"
    echo "dirty=$(git -C "$SRC/$repo" status --porcelain | wc -l)"
  } >> "$STAGE/source_manifest.txt"
done

# ---- machine snapshots ------------------------------------------------------
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv > "$STAGE/gpu.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
  --format=csv,noheader,nounits > "$STAGE/gpu_compute_apps.csv"
ps -eo pid,pcpu,pmem,comm --sort=-pmem | head -15 > "$STAGE/process_snapshot.txt"

# ---- workloads --------------------------------------------------------------
for w in rnn_word_lm emformer_online_asr sd15_ddim dqn_cartpole pyg_tgn botorch_closed_loop; do
  echo "--- $w ---"
  CMD=("$PY" scripts/djinn_natural_workloads_v3.py --workload "$w"
       --source-root "$SRC" --asset-root "$STAGE/assets" --output "$STAGE/$w.json")
  printf '%q ' "${CMD[@]}" > "$STAGE/logs/$w.cmd"; echo >> "$STAGE/logs/$w.cmd"
  "${CMD[@]}" > "$STAGE/logs/$w.stdout" 2> "$STAGE/logs/$w.stderr"
  echo "exit=$?" >> "$STAGE/logs/$w.cmd"
  tail -1 "$STAGE/logs/$w.stdout"
done

# ---- seal the evidence BEFORE reduction -------------------------------------
# The reducer verifies the canonical manifest, so the manifest has to exist when
# it runs. Evidence is sealed first; summary.json is appended after, since the
# reducer writes it. Without this ordering the manifest check could never fire.
( cd "$STAGE" && find . -type f ! -name MANIFEST.sha256 ! -name summary.json \
    ! -name reducer.stdout -print0 \
    | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )

# ---- reduction --------------------------------------------------------------
"$BASE/.venv-a40-py311/bin/python" scripts/analyze_six_natural_gate_v2.py \
  --acceptance-seed 2026081531 \
  --artifact "$STAGE" --output "$STAGE/summary.json" > "$STAGE/logs/reducer.stdout" 2>&1
REDUCER_EXIT=$?
echo "reducer_exit=$REDUCER_EXIT"

# ---- extend the seal to cover the reducer's own output ----------------------
( cd "$STAGE" && sha256sum summary.json logs/reducer.stdout \
    | sed -E 's|  ([^.])|  ./\1|' >> MANIFEST.sha256 )

if [ "$REDUCER_EXIT" -eq 0 ]; then
  mv "$STAGE" "$FINAL"
  echo "PUBLISHED: $FINAL"
  sha256sum "$FINAL/MANIFEST.sha256" "$FINAL/summary.json"
else
  echo "NOT PUBLISHED: reducer rejected the run; staging path retained at $STAGE"
fi
