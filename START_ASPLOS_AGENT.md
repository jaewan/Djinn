# Djinn work entry point

Read [current status](docs/DJINN_CURRENT_STATUS.md),
[the implementation plan](docs/DJINN_IMPLEMENTATION_PLAN.md),
[deployment contracts](docs/CONSOLIDATED_PROFILES_20260922.md), and
[reproduction instructions](REPRODUCING.md) before changing code or interpreting
measurements. [Cleanup and recovery](docs/REPOSITORY_CLEANUP_20261003.md) records
the October 3 consolidation and the external backup of removed documents/code.

The latest research decisions pause automatic expansion. Old ASPLOS/NSDI plans,
next-session notes and completed experiment protocols are historical evidence,
not standing instructions to rerun campaigns. Follow the user's current task.

The implementation separates managed tensor execution from model execution.
Preserve exact session/incarnation authority, alias semantics, completion joins,
unknown-completion quarantine and no-replay handling of ambiguous mutations.
Do not treat an inventory sample as admission authority or CPU tests as CUDA
qualification. Compatibility routes have distinct contracts.

This is a dirty evidence-bearing worktree. Inspect `git status`; preserve existing
tracked and untracked changes. Do not reset the tree or use `git clean -fdx`.
Frozen source, raw results and failed gates must retain their identities.

The pinned local interpreter is
`/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`.
Its editable installation may point at another checkout: set the source root and
verify `djinn.__file__`. Do not change dependencies merely to make a test pass.
Use CPU checks for metadata/cleanup changes; GPU qualification is a separate task
when execution behavior changes. Check GPU occupancy before launching device work.

Report precisely what changed, the source tested, failures and limitations.
Historical plans and peer-review summaries do not themselves authorize a new
experiment or strengthen a scientific claim.
