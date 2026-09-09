# Source publication handoff — 2026-09-09

Status: **source committed on `asplos-resubmission`; a real fresh local clone
passes the bounded CPU gate; the owner has supplied `https://github.com/jaewan/Djinn`
as the GitHub destination**. Remote publication must be verified separately.
Use `REPRODUCING.md` for organization and environment boundaries, and master
plan §§14.53–14.55 for the experiment/publication gates. The preview results
below are historical and must not be read as a test of a later Git commit.

## Findings before changes

- HEAD `3d4e6b7fb740779758253cd46df1bd323e3ab11d` does not identify the current
  implementation. There were 40 modified tracked paths and one tracked deletion.
- Git's normal status grouped 1,406 untracked entries. A file-level sweep found
  489,258 untracked files; 487,934 were under `artifacts/`. Do not confuse the
  grouped status count with files or interpret ignored entries as committed.
- Seven new `djinn/server/` modules were untracked: continuation contract and
  executor, generation projection/workspace, head continuation, model turnover,
  and state-program effects. New evaluation runners/reducers were also untracked.
- The only parent remote, `origin`, was a local bundle. No GitHub destination
  was configured or verified by this task.
- `OSDI_Paper/` was a separate Git repository; `reviews.txt` was untracked within
  it. Neither paper repository nor review file was published or modified.
- The existing tracked checkout contained about 3.18 GB of files, overwhelmingly
  historical artifacts. Two distinct blobs over 100 MiB are reachable from HEAD.
  Deleting them in a new commit would not remove them from history.

## Organization performed

1. Extend `.gitignore` for credentials, assistant state, environments and raw
   captures. Previously tracked artifacts remain tracked; all raw files remain
   in place. Ignore rules are not backups and do not make `git clean -fdx` safe.
2. Point the root README to the current plan and `REPRODUCING.md` instead of
   presenting older hero-result indexes as current authority.
3. Record the observed Python 3.11 / torch 2.8.0+cu128 / Transformers 4.44.2
   direct dependency set in `requirements/replay-py311-cu128.txt`. This is not a
   complete transitive lock or a newly tested installation.
4. Add `scripts/replay_source_packet.py` and focused tests. It exports current
   source without changing Git's index/history, preserves file hashes, refuses
   recognized secret patterns and verifies source-only imports in isolation.
   It is not a complete secret audit, archival backup or GitHub clone.

## Executed preview

First preview:
`/home/anna_yoon/djinn_source_preview_20260909_SZEmGtGS/source`.
Its 1,655 declared files total 20,112,601 bytes; manifest SHA256:
`00443197964da8070e116f1920f5353b1c9db6473344fddb66a9c80d02bf3c06`.
This preview predates this final handoff/plan note. It is kept intact; these
numbers identify that capture, not a future published tree.

- 13 selected entry points imported; all 147 loaded Djinn/evaluation source
  modules resolved within the preview, not the developer's editable installation.
- Four focused files passed: 46 primary tests plus 31 subtests. The test process
  independently checked all 84 loaded Djinn/evaluation modules belonged to the copy.
- CUDA remained uninitialized; no model weights were loaded and no GPU job ran.
- The preview's complete manifest verified again after the tests. Test XML is
  outside the immutable source directory, beside the preview.
- Existing environment packages were reused. This does not certify installation
  from the package indexes, every historical test, or H100 execution.

## Selected publication decision

Prepare a source-only snapshot on **`asplos-resubmission`**, a new root branch,
preserving the original research history and data untouched.
Record original HEAD, the snapshot's source manifest and the relation to the
existing sealed experiment sources. Do not pretend the snapshot recovers missing
historical code or that a newly committed runtime inherits old pilot admission.

The owner authorized committing and kept the paper out of scope. The GitHub
destination was initially missing and was subsequently supplied as
`https://github.com/jaewan/Djinn`; no push is inferred from that selection. The local
publication step must create the branch, inspect its reachable blobs, and test
a real fresh clone (not another directory copy) before reporting the exact
commit. Use `smoke-checkout` for this gate; it rejects dirty source and import
fallback. No force-push, LFS migration or old-history rewrite is selected.

The source inventory now also includes `state_census/` and `Evaluation/`, which
were omitted from the earlier preview policy despite references from existing
tests/utilities. Two selection regression cases and clean-checkout guard tests
cover that correction. The H100 runtime/driver guidance is in
`docs/H100_ENVIRONMENT.md`; publication does not close the separate H100 profile
and same-hardware qualification. Model assets, raw evidence and credentials
remain external inputs.

## Executed source publication

Root commit: `e90d4c6d816783aff4fb353fd629398dfafa7249`.
It imports 1,681 source files plus two import-provenance files (1,683 tracked
files). `SOURCE_PACKET_MANIFEST.json` is the frozen import manifest, not a
claim about every later commit. Import-manifest SHA256:
`c836195092ab5791890b66ea639ec78e706ed60816f4f390408d75628c116692`.

All 1,681 source files were byte-checked against the preserved research tree
before committing. Recognized-secret scans returned no findings; that is not a
complete security proof. No credentials, raw captures, checkpoint weights or
nested paper Git link were included. The root has no historical parents, and
its reachable object audit found 1,681 distinct blobs, largest 929,770 bytes,
with none over 100 MiB. The root clone's pack is approximately 6 MiB.

The fresh clone was made with `git clone --no-local --single-branch --branch
asplos-resubmission`, at `/home/anna_yoon/Djinn_asplos_submission`. This exercises
Git object transfer rather than copying a dirty source directory or sharing
its object store. Results at the source-import commit:

- 15 entry points imported; all 167 loaded project modules came from the clone.
- Five focused files: **73 primary tests and 31 subtests passed**, no failures
  or skips. All 92 loaded project modules in the test process came from the clone.
- Both checks used isolated Python import setup; CUDA stayed uninitialized.
- The tracked checkout stayed clean. Existing environment dependencies were
  reused; no fresh dependency installation or GPU qualification is claimed.

The first clone test command omitted `--import-mode=importlib` and failed
collection for a namespace-package relative import. Both original source and
clone lack that package's `__init__.py`; no missing source was patched over.
The corrected command matches the existing acquisition runners. Both XML files
remain under `/home/anna_yoon/djinn_asplos_source_import_20260909_BySlDXhf/`
(`clone_focused.xml` and `clone_focused_importlib.xml`). The first object-size
audit also used unstripped object/path lines and yielded no counted blobs;
the accepted audit passes only nonempty SHA-only input and rejects zero blobs.

This follow-up records clone evidence and commands only; it does not change
the imported runtime or tests. The branch's later Git commit is the authority
for the current documentation. An independently verified Git bundle can carry
this single branch to the H100 host before GitHub is configured; neither a
local branch nor a bundle is an online publication.

## Path-portability follow-up

The root setup/test commands and selected imports are clone-relative. Old
captures retain absolute paths intentionally. Some actual launcher dependencies
are still machine-specific: the exclusive wrapper overrides the HF cache with
the A40 user's path and has fixed lock locations; the forward-overhead preparer
has a user-specific cache fallback. `REPRODUCING.md` now separates these from
historical provenance and explains that new H100 scopes/qualification are
required. This follow-up changes documentation only, not runtime, guard
semantics or evidence, and does not claim H100 launch readiness.
