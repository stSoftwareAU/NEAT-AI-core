## Summary

PR #1023 made NEAT-AI-core the one home of `auto-version.sh`, `spell-check.sh`
and `test-build-cleanup.sh`, and added `neat_cli::readme_contract`. One gap
remained: the issue asks for `auto-version.sh` to be "generic over crate name,
so Backpropagation and Lamarck can drop their own bump scripts". Those scripts
decide whether to bump from changed build paths against a git base ref, and the
shared script could not do that.

This PR adds that mode:

```text
auto-version.sh --base-ref <ref> [--check] [--lockfile <file>] <manifest> <path>...
```

It uses the same exit codes their `version-increment` workflows read: 0 bumped,
1 no bump needed, 2 error. Both modes now share one bump routine, `apply_bump`.

The sibling cut-overs are still outstanding: the `family-sync` lists, the
re-copies, deleting the local variants, and Backpropagation and Lamarck
switching to this mode. They live in repositories this repository does not
declare. Part of #1001.

## Spec

### Intent and Rationale

- `bump-lamarck-version.sh` and `bump-backpropagation-version.sh` do the same
  job:
  - They read the base version with `git show <ref>:<manifest>` and refuse a
    downgrade with exit 2.
  - They skip with exit 1 when the version is already ahead, or when
    `git diff <ref>...HEAD -- <paths>` is empty.
  - Otherwise they bump the patch in the manifest and in that crate's
    `Cargo.lock` entry.

  The new mode does exactly this with the path list passed in, so each sibling
  only has to rename the script its workflow calls and pass its paths.
- The two existing modes are unchanged, still exiting 1 on error, because
  Forests, Ockham, Rebase and Refinery call them.

### Essential Design Decisions

- **Every failure in the new mode exits 2.** Exit 1 means "no bump needed", so
  each write step (`mktemp`, `mv`, the changed-file listing) goes through `die`.
  A failed `git diff`, such as one with no merge base, is never read as
  "changes" or "no changes". It exits 2 and quotes git's own first stderr line.
- **The decision is on versions and paths only.** Backpropagation's "skip when
  an auto-increment commit exists" rule is not carried over. This follows
  Lamarck's versions-only rule: a branch whose base caught up is bumped again.
  An unreadable base version is refused (exit 2), as Lamarck does, where
  Backpropagation's script carries on without the version checks.
- **`--base-ref` is required, with no `origin/Develop` default.** Both siblings'
  workflows already pass it.
- **`--check` with `--lockfile` dry-runs the lockfile rewrite.** A lockfile the
  real run would refuse is refused by `--check` too.

### Undiscoverable Facts

- **Intent revalidation:** unverified — reviewed Develop@c73af587d529 — since
  2026-12-15T23:10:45Z (issue opened). The worker's check was unverified, so I
  read the history myself. The one commit since the issue opened that touches
  the named scripts is c73af58, which is PR #1023 for this same issue and
  delivered its core half. This repository has no INTENT.md. Classification:
  **partially superseded**. #1023 delivered the canonical copies and the shared
  tests, and this PR delivers the remainder that can be done here.
- **Sibling contract, as read with `gh api` from each `Develop`:**
  - Lamarck's `.github/workflows/version-increment.yml` calls
    `./scripts/bump-lamarck-version.sh --base-ref "origin/${PR_BASE_REF}"`.
  - That workflow treats exit 1 as "no change" and any other non-zero exit as a
    failure.
  - Backpropagation's script takes its paths from
    `scripts/build-affecting-paths.sh`.
- **No tracking issues in the siblings:** on 2026-12-17, none of Lamarck,
  Backpropagation, Forests, Ockham or scorer had an open issue for the cut-over.

## Evidence

Script and documentation change only; no UI surface.

```mermaid
flowchart TD
    A["auto-version.sh --base-ref REF ... manifest paths..."] --> B{"base version<br/>readable at REF?"}
    B -- no --> E2["exit 2"]
    B -- yes --> C{"head vs base"}
    C -- behind --> E2
    C -- ahead --> E1["exit 1: no bump needed"]
    C -- equal --> D{"git diff REF...HEAD -- paths"}
    D -- "git error" --> E2
    D -- empty --> E1
    D -- changed --> F{"--check?"}
    F -- yes --> E0c["exit 0: would bump<br/>(lockfile dry-run)"]
    F -- no --> G["apply_bump: manifest + lock entry"] --> E0["exit 0: bumped"]
    G -- "write fails" --> E2
```

**Remaining cut-over.** This runs in each sibling, and an operator can route it
with `route-issue`.

**Ordering: the sibling step cannot start before this PR merges.** The siblings
copy the canonical scripts from NEAT-AI-core `Develop` and gate drift against
those bytes. Backpropagation's `scripts/check-canonical-copies.sh` fetches
`https://raw.githubusercontent.com/stSoftwareAU/NEAT-AI-core/Develop/scripts`,
and its `family-sync.yml` copies from the same URL (read from the local checkout
at 39ff513 on 2026-12-17). Until this PR is on `Develop`, `Develop`'s
`auto-version.sh` has no `--base-ref` mode. A sibling that copied this branch's
script now would fail its own drift gate, and one that copied `Develop`'s could
not replace its bump script.

- **NEAT-AI-Lamarck:**
  - Copy `scripts/auto-version.sh` from core `Develop` and add it to
    `scripts/family-sync.sh`.
  - Replace the call in `version-increment.yml` with
    `./scripts/auto-version.sh --base-ref "origin/${PR_BASE_REF}" --lockfile Cargo.lock lamarck/Cargo.toml lamarck/src lamarck/Cargo.toml Cargo.lock`.
  - Delete `bump-lamarck-version.sh` and its test.
- **NEAT-AI-Backpropagation:** do the same, passing the output of
  `build_affecting_pathspecs` as `<path>...`. Then delete
  `bump-backpropagation-version.sh`.
- **Forests, Ockham, Rebase, Refinery, scorer and Predict:** add the three names
  to each `family-sync` list and re-copy.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Each script above has one canonical copy here and the
  family-sync job fails when a sibling's copy differs. — evidence:
  `scripts/auto-version.sh`, `scripts/spell-check.sh` and
  `scripts/test-build-cleanup.sh`, each with a COPY CONTRACT header (from #1023)
  — reviewer: partial — reason: external: the family-sync job and its drift gate
  are each sibling's own (in Backpropagation, `family-sync.yml` and the
  `CANONICAL_SCRIPTS` list in `scripts/check-canonical-copies.sh`). Each sibling
  must add the three names there. This repository does not declare those
  repositories, so this run cannot push to them, and the sibling step must wait
  for this PR to merge (see "Ordering" under Evidence).
- **missing** — Backpropagation and Lamarck bump versions with the shared
  `auto-version.sh`. — reviewer: missing — reason: external: the core side is
  done in this diff. The changed-paths mode and its tests are in
  `tests/scripts/auto_version.bats`, the tests named `paths mode: …`. The switch
  itself is a workflow edit and a script deletion in
  stSoftwareAU/NEAT-AI-Lamarck and stSoftwareAU/NEAT-AI-Backpropagation, listed
  under Evidence, and it can only start once this PR is on `Develop`.
- **partial** — `./quality.sh` passes in each repo touched. — evidence:
  `./quality.sh < /dev/null`, exit 0 ("All quality checks passed!") on 8c2682f,
  with the new bats tests in the run — reviewer: partial — reason: external: the
  reviewer saw no gate run in the diff, and it passed here. The sibling
  repositories are not touched yet, so their gates run with their cut-overs.
- **unrequested** — the `--check` dry-run flag and the 0/1/2 exit-code contract
  of the new mode — reviewer: unrequested — reason: these are the exact contract
  of the two `bump-*-version.sh` scripts the issue wants dropped. Lamarck's
  `version-increment.yml` branches on exit 1, so without them the switch would
  break that workflow.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no CODING-STANDARDS.md, so the reviewer used AGENTS.md and
the fleet rules (fail loud, bash 3.2 and BSD portability, behaviour tests, no
fixed `/tmp` paths, docs agree with code).

- **violation** — Fail loud: in the new mode a failed `mv` or `mktemp`, or the
  listing pipeline, exited 1 under `set -e`. Exit 1 means "no bump needed", so a
  failed write would have been read as success. — evidence:
  `scripts/auto-version.sh:134` — reason: fixed in this diff. Each step now ends
  `|| die …` (exit 2). The new test "paths mode: a manifest that cannot be
  written exits 2, not 1" failed with status 1 before the fix and passes now.
- **clean** — areas checked and found compliant:
  - docs agree with the code (the AGENTS.md bullet, both README rows and the
    script's Usage header);
  - the named tests exist;
  - the tests build real git repositories under `$BATS_TEST_TMPDIR`, with no
    stubs of other repositories' scripts;
  - the temp files go through one EXIT trap;
  - bash 3.2 and BSD-safe constructs;
  - behaviour tests check status, stdout, stderr and byte-for-byte files, and
    the path filter is tested both ways;
  - the atomic write was kept in `apply_bump`;
  - the copy contract is respected;
  - Australian English;
  - no existing test was edited.
- **optional items taken:**
  - `--check` now dry-runs the lockfile rewrite.
  - `--base-ref`, `--check` or `--lockfile` given after the manifest is a usage
    error.

  Both have tests.
- **optional items left:**
  - `parse_field` reads the first `version = "…"` line, as `manifest_field`
    already did.
  - The no-merge-base test relies on git's `no merge base` wording. The test
    observed it from the real git; Apple's git 2.39 uses the same wording.

## Test Plan

- `tests/scripts/auto_version.bats` gains 14 tests, all `paths mode: …`. Each
  builds its own git repository in `$BATS_TEST_TMPDIR`. They cover:
  - a source change at an equal version, which bumps the manifest and only the
    crate's lock entry (a same-version dependency line and another lock package
    stay at 1.2.3);
  - `--check`, which writes nothing;
  - a change outside the path list (exit 1), with a positive control that adds
    `docs` to the paths (exit 0);
  - already ahead (exit 1);
  - a downgrade (exit 2);
  - an unknown base ref (exit 2);
  - a manifest absent at the base ref (exit 2);
  - no merge base (exit 2, quoting git's `no merge base`);
  - a lockfile with no entry for the crate, both bumping and with `--check`
    (exit 2, both files unchanged);
  - an unwritable manifest directory (exit 2 with `could not write`, plus a
    writable control that exits 0; skipped as root);
  - usage errors, including an option after the manifest, with a `--` control.
- **Red runs:** the first 11 new tests failed against the unchanged script. The
  last 3 failed against the first version of the mode, on `[ "$status" -eq 2 ]`.
  All of them pass now.
- **Existing tests:** none was edited. The 14 tests of the old modes still pass
  and cover the code moved into `apply_bump`.
- `bats tests/scripts/auto_version.bats < /dev/null`: 28 of 28 passed on
  8c2682f. `shellcheck scripts/auto-version.sh` and `bash -n` were clean.
- `./quality.sh < /dev/null`: exit 0 on 8c2682f.
- **Not done or not checked:**
  - The sibling cut-overs above.
  - The script was not run on a macOS host. Its bash 3.2 and BSD safety was
    reviewed, not executed there.
