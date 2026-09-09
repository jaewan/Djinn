#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib.sh"

CONTROL_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
CURRENT_BRANCH="$(git -C "$CONTROL_ROOT" branch --show-current)"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
BASE_BRANCH="${BASE_BRANCH:-origin/main}"
FIRST_BRANCH="${FIRST_BRANCH:-$CURRENT_BRANCH}"
SECOND_BRANCH="${SECOND_BRANCH:-origin/exp2_OSDI_Results}"
INTEGRATION_BRANCH="${INTEGRATION_BRANCH:-integration/a100-merge-$RUN_ID}"
INTEGRATION_WORKTREE="${INTEGRATION_WORKTREE:-$CONTROL_ROOT/../Djinn-integration-a100-$RUN_ID}"
RESULTS_DIR="${RESULTS_DIR:-$CONTROL_ROOT/results/a100_pipeline/integration_$RUN_ID}"
BASELINE_LATEX="${BASELINE_LATEX:-$CONTROL_ROOT/Paper/Texts/Sec6_Evaluation.tex}"
RUN_FINAL_VALIDATION="${RUN_FINAL_VALIDATION:-1}"
PUSH_INTEGRATION_BRANCH="${PUSH_INTEGRATION_BRANCH:-0}"
KEEP_WORKTREE="${KEEP_WORKTREE:-1}"

mkdir -p "$RESULTS_DIR"

cleanup_worktree() {
  if [[ "$KEEP_WORKTREE" == "0" && -d "$INTEGRATION_WORKTREE" ]]; then
    log "Removing temporary worktree $INTEGRATION_WORKTREE"
    git -C "$CONTROL_ROOT" worktree remove --force "$INTEGRATION_WORKTREE" >/dev/null 2>&1 || true
  fi
}
trap cleanup_worktree EXIT

print_conflict_help() {
  local label="$1"
  local conflict_file="$RESULTS_DIR/conflicts_${label}.txt"
  git -C "$INTEGRATION_WORKTREE" diff --name-only --diff-filter=U | tee "$conflict_file" >&2

  log "Merge conflicts detected while merging $label."
  log "Conflict list saved to $conflict_file"
  log "Review each conflict in the integration worktree:"
  log "  cd $INTEGRATION_WORKTREE"
  log "  git status --short"
  log "  git diff --merge -- <path>"
  log "For ML config conflicts, prefer manual reconciliation, then run:"
  log "  git add <config.yaml|config.json>"
  log "For binary model artifacts, do not merge by guesswork. Choose one side only after checksum review:"
  log "  git checkout --ours -- <weights-or-checkpoint>"
  log "  git checkout --theirs -- <weights-or-checkpoint>"
  log "  git add <weights-or-checkpoint>"
  log "When all conflicts are resolved:"
  log "  git commit"
}

detect_weight_artifacts() {
  local artifact_list="$RESULTS_DIR/staged_model_artifacts.txt"
  git -C "$INTEGRATION_WORKTREE" diff --cached --name-only -- \
    '*.pt' '*.pth' '*.ckpt' '*.bin' '*.safetensors' '*.onnx' \
    > "$artifact_list" || true
  if [[ -s "$artifact_list" && "${ALLOW_WEIGHT_ARTIFACTS:-0}" != "1" ]]; then
    log "Staged model/checkpoint artifacts detected. Keeping weights out of normal git merges is safer."
    cat "$artifact_list" >&2
    log "Set ALLOW_WEIGHT_ARTIFACTS=1 only after reviewing storage/LFS policy and checksums."
    exit 21
  fi
}

merge_one() {
  local branch="$1"
  local label
  label="$(echo "$branch" | tr '/:' '__')"

  log "Merging $branch into $INTEGRATION_BRANCH"
  if ! git -C "$INTEGRATION_WORKTREE" merge --no-ff --no-commit "$branch"; then
    print_conflict_help "$label"
    exit 20
  fi

  if git -C "$INTEGRATION_WORKTREE" diff --quiet && git -C "$INTEGRATION_WORKTREE" diff --cached --quiet; then
    log "No changes to commit after merging $branch"
    return
  fi

  detect_weight_artifacts
  git -C "$INTEGRATION_WORKTREE" status --short | tee "$RESULTS_DIR/status_after_${label}.txt"
  git -C "$INTEGRATION_WORKTREE" commit -m "Merge $branch into A100 integration branch"
}

log "Fetching latest refs"
git -C "$CONTROL_ROOT" fetch --prune origin

if [[ ! -d "$INTEGRATION_WORKTREE" ]]; then
  log "Creating integration worktree $INTEGRATION_WORKTREE from $BASE_BRANCH"
  git -C "$CONTROL_ROOT" worktree add -B "$INTEGRATION_BRANCH" "$INTEGRATION_WORKTREE" "$BASE_BRANCH"
else
  log "Using existing integration worktree $INTEGRATION_WORKTREE"
fi

git -C "$INTEGRATION_WORKTREE" status --short --branch | tee "$RESULTS_DIR/initial_status.txt"

merge_one "$FIRST_BRANCH"
merge_one "$SECOND_BRANCH"

git -C "$INTEGRATION_WORKTREE" log --oneline --decorate -n 20 > "$RESULTS_DIR/integration_log.txt"
git -C "$INTEGRATION_WORKTREE" status --short --branch | tee "$RESULTS_DIR/final_status_before_validation.txt"

if [[ "$RUN_FINAL_VALIDATION" == "1" ]]; then
  log "Running final A100 validation on integration branch"
  REPO_DIR="$INTEGRATION_WORKTREE" \
  RESULTS_DIR="$RESULTS_DIR/final_validation" \
  BASELINE_LATEX="$BASELINE_LATEX" \
  RUN_EXP1="${FINAL_RUN_EXP1:-1}" \
  RUN_EXP2="${FINAL_RUN_EXP2:-1}" \
  RUN_EXP3="${FINAL_RUN_EXP3:-1}" \
  RUN_ABLATION="${FINAL_RUN_ABLATION:-0}" \
  COMPARE_MODE="${COMPARE_MODE:-no-regression}" \
  TOLERANCE_PCT="${TOLERANCE_PCT:-0}" \
  "$SCRIPT_DIR/run_current_a100_baseline.sh"
fi

if [[ "$PUSH_INTEGRATION_BRANCH" == "1" ]]; then
  log "Pushing integration branch $INTEGRATION_BRANCH"
  git -C "$INTEGRATION_WORKTREE" push -u origin "$INTEGRATION_BRANCH"
fi

cat > "$RESULTS_DIR/next_steps.txt" <<EOF
Integration branch: $INTEGRATION_BRANCH
Integration worktree: $INTEGRATION_WORKTREE

After validation and review, merge through your normal protected-main path, for example:

  cd "$INTEGRATION_WORKTREE"
  git push -u origin "$INTEGRATION_BRANCH"

Then open a PR from $INTEGRATION_BRANCH to main, or if your repo permits direct fast-forward:

  cd "$CONTROL_ROOT"
  git fetch origin
  git checkout main
  git pull --ff-only origin main
  git merge --ff-only "$INTEGRATION_BRANCH"
  git push origin main
EOF

log "Integration merge workflow complete"
log "  branch:  $INTEGRATION_BRANCH"
log "  worktree: $INTEGRATION_WORKTREE"
log "  results:  $RESULTS_DIR"

