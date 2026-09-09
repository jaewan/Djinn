#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib.sh"

CONTROL_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
REMOTE_BRANCH="${REMOTE_BRANCH:-origin/exp2_OSDI_Results}"
LOCAL_BRANCH="${LOCAL_BRANCH:-verify/exp2-a100-$RUN_ID}"
WORKTREE_DIR="${WORKTREE_DIR:-$CONTROL_ROOT/../Djinn-exp2-a100-$RUN_ID}"
RESULTS_DIR="${RESULTS_DIR:-$CONTROL_ROOT/results/a100_pipeline/remote_exp2_$RUN_ID}"
BASELINE_LATEX="${BASELINE_LATEX:-$CONTROL_ROOT/Paper/Texts/Sec6_Evaluation.tex}"
KEEP_WORKTREE="${KEEP_WORKTREE:-1}"

mkdir -p "$RESULTS_DIR"

cleanup_worktree() {
  if [[ "$KEEP_WORKTREE" == "0" && -d "$WORKTREE_DIR" ]]; then
    log "Removing temporary worktree $WORKTREE_DIR"
    git -C "$CONTROL_ROOT" worktree remove --force "$WORKTREE_DIR" >/dev/null 2>&1 || true
  fi
}
trap cleanup_worktree EXIT

log "Fetching remote branches"
git -C "$CONTROL_ROOT" fetch --prune origin

log "Creating verification worktree"
if [[ -d "$WORKTREE_DIR" ]]; then
  log "Worktree directory already exists: $WORKTREE_DIR"
  git -C "$WORKTREE_DIR" fetch --prune origin
else
  git -C "$CONTROL_ROOT" worktree add -B "$LOCAL_BRANCH" "$WORKTREE_DIR" "$REMOTE_BRANCH"
fi

git -C "$WORKTREE_DIR" branch --set-upstream-to="$REMOTE_BRANCH" "$LOCAL_BRANCH" >/dev/null 2>&1 || true
git -C "$WORKTREE_DIR" pull --ff-only

log "Remote branch materialized"
git -C "$WORKTREE_DIR" status --short --branch | tee "$RESULTS_DIR/branch_status.txt"
git -C "$WORKTREE_DIR" rev-parse HEAD > "$RESULTS_DIR/branch_head.txt"

log "Running A100-adapted exp2 verification against $REMOTE_BRANCH"
REPO_DIR="$WORKTREE_DIR" \
RESULTS_DIR="$RESULTS_DIR/exp2" \
BASELINE_LATEX="$BASELINE_LATEX" \
"$SCRIPT_DIR/run_exp2_a100_adapted.sh"

log "Remote branch A100 verification complete"
log "  worktree: $WORKTREE_DIR"
log "  results:  $RESULTS_DIR"

