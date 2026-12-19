# PR Summary — Issue #1027

## Summary

`scripts/check-family-script-copies.sh --workspace DIR` is a bounded,
read-only check that a NEAT-AI family workspace has finished the #1001
cut-over. It exits 1, listing every finding, when a listed sibling's copy of
`auto-version.sh`, `spell-check.sh` or `test-build-cleanup.sh` is missing or
differs in any byte from this repository's copy, when Lamarck or
Backpropagation still carries its own bump script, or when a checkout is
missing. It exits 0 on a clean workspace and 2 on a usage or dependency error.
It is modelled on `scripts/check-compaction-ownership.sh` (#780), and
`tests/scripts/family_script_copies.bats` is its gate.

Closes #1027. Part of #1001.

## Spec

### Intent and Rationale

- This turns #1001's first two acceptance criteria into one command, so the
  owner step on #1001 (run it against a full family checkout and record exit 0)
  has something to run.
- It checks what lands, not each sibling's `family-sync` list, which stays
  sibling-owned.

### Essential Design Decisions

- **Two policy lists, one definition each, in the script.** `EXPECTED_COPIES`
  and `RETIRED_FILES` hold `<repository> <path>` pairs. The checkouts are not a
  third list: `--list-checkouts` derives them from the two lists, so a
  repository cannot be expected to carry a file yet be skipped as a checkout.
- **Working tree and `HEAD` are both compared.** As in the compaction check, an
  uncommitted re-copy or deletion does not establish what a sibling has landed,
  and an edited file on disk is still a differing copy. Each finding says which
  side it is on, for example `(working tree)` or `(HEAD)`.
- **Bytes are compared by git blob id**, computed with
  `git hash-object --no-filters` inside the sibling (so its object format is
  used and its attributes cannot rewrite either side), against the `HEAD` blob
  from `git ls-tree`. Equal ids mean equal bytes. This needs only `git`.
- **A symlink is never a copy**, on disk or committed (mode `120000`), even when
  it points at core's file.
- **A missing canonical file in this repository is exit 2**, not a pass or a
  sibling finding, because every comparison would be meaningless.
- **The script name is not `check-canonical-copies.sh`**, which is
  NEAT-AI-Backpropagation's own drift gate.

### Undiscoverable Facts

- Predict is not on the expected-copies list. Its `spell-check.sh` is a
  variant, and #1001 does not say whether Predict adopts the canonical copy.
- `auto-version.sh` is listed for Backpropagation and Lamarck as well as
  Forests, Ockham, Rebase and Refinery, per the #1001 inventory: once they cut
  over to the changed-paths mode, they carry the copy.

## Evidence

`bats tests/scripts/family_script_copies.bats` passes 14 of 14 with the real
`bats`, and `shellcheck -s bash scripts/check-family-script-copies.sh` is
clean. The first write-up of this PR ran without either tool and used a
throwaway bats stand-in kept outside the repository for the two mutation runs
below; those tests are unchanged, so the results carry over.

| Run | Result |
|-----|--------|
| Live script | 14 of 14 pass |
| Byte comparison gutted to always pass (working tree `elif false`, `HEAD` blob-id test removed) | 3 fail: the one-byte drift test, the committed drift test, and the several-findings test |
| Retired-file check gutted (`if false`) | 3 fail: the retired script present test, the committed retired script test, and the several-findings test |

Both mutations were made in copies outside the repository and never touched
the committed script.

Review round: the standalone test that only checked `--list-*` for exit 0 and
non-empty output was replaced by "the listings are the policy the check
enforces". It asserts the relationships the listings owe the check: every
`--list-copies` entry is `<repository> <path>` with `<path>` a regular,
non-symlink file in this repository, every `--list-retired` entry is
`<repository> <path>` with no such file in this repository, and
`--list-checkouts` is exactly the sorted, unique repositories of the other two.
It restates no repository or file. Mutations on copies of the script, each
turning that test red: `--list-checkouts` printing an unrelated line; an
expected copy naming a path core does not have (`scripts/nope.sh`); a retired
entry naming a file core does have (`scripts/auto-version.sh`). None was
committed.

By hand, on a seven-checkout synthetic workspace: clean gives exit 0; a
same-length one-byte change in Ockham's `auto-version.sh`, a deleted
`spell-check.sh` in scorer, an untracked `bump-lamarck-version.sh` in Lamarck
and a removed Rebase checkout, together, give exit 1 with all four findings; no
arguments and a nonexistent workspace give exit 2 with usage; the script copied
into a tree without the canonical files gives exit 2.

## Acceptance Criteria

- [x] Exit 1 naming the repository and the file for each finding kind, exit 0
  on a clean synthetic workspace.
- [x] Each policy list is defined once, in the script; the suite reads them
  through `--list-*` and does not restate them.
- [x] Mutation evidence recorded above; both mutations were reverted (never
  committed).
- [x] The new bats suite and shellcheck pass locally; the full `./quality.sh`
  runs in CI.

## Test Plan

- `bash -n scripts/check-family-script-copies.sh`
- `bats tests/scripts/family_script_copies.bats` (CI `quality` job and
  `./quality.sh`, which run `bats tests/scripts`)
- `shellcheck -s bash scripts/check-family-script-copies.sh` (CI)
- Locally, from this repository: `scripts/check-family-script-copies.sh --workspace ..`
