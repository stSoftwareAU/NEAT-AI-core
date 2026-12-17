## Summary

NEAT-AI-core is now the one home of `scripts/auto-version.sh`,
`scripts/spell-check.sh` and `scripts/test-build-cleanup.sh`. Each carries a
COPY CONTRACT header like `runlib.sh`'s. `auto-version.sh` and `spell-check.sh`
each get one shared bats gate, replacing the per-repo
`<crate>/tests/auto_version.rs` copies. The README flag-contract check that
Forests and Ockham each copy is now `neat_cli::readme_contract`.

The sibling side lives in other repositories that this repository's manifests do
not declare, so it stays open. That work is adding the names to each sibling's
own `family-sync` list, re-copying, deleting the local variants, and moving
Backpropagation and Lamarck to `auto-version.sh`. Part of #1001.

## Spec

### Intent and Rationale

- The three scripts were copied around the family with no owner, so they would
  drift. Giving them the same one-home contract as `runlib.sh` /
  `family-pins.sh` lets each sibling's existing `family-sync` job fetch them
  from `Develop`.
- The README flag check becomes a library helper, not a script: `neat-cli` is
  the native-only crate the issue names for cancel/logging, and both consumers
  already run it as a Rust test.

### Essential Design Decisions

- `.cargo/config.toml` (`target-cpu=native`) is **not** given a canonical copy
  here. AGENTS.md "Build profiles" says "Never add `-C target-cpu=native` to
  this repo", and `tests/scripts/rust_build_profiles.bats` fails on that flag
  under `.cargo/` or `scripts/`. The issue title lists the file, but the
  standard wins; the README "Build profiles" section still documents the snippet
  a consumer uses.
- `auto-version.sh` is generic over the crate: the package name and version come
  from the manifest given. It is **not** a drop-in for `bump-lamarck-version.sh`
  / `bump-backpropagation-version.sh`. Those decide on changed build paths
  first, use exit codes 0/1/2, and take `--base-ref`. Each of those repositories
  keeps its path check and calls the shared script for the bump itself, as part
  of its own cut-over.
- The canonical copies differ from the sibling copies in a few ways:
  - Each gains the COPY CONTRACT header.
  - Citations of other repositories' issues (`Issue #22`, `Issue #45`) are
    dropped.
  - `spell-check.sh` uses `#!/usr/bin/env bash` and no longer points at a README
    "Spell check" section, which a family repository may not have.
  - Two defects found in review are fixed (see Standards Review).

  So each sibling's first re-copy changes bytes, which is the point of the
  contract.
- `test-build-cleanup.sh` exercises a sibling's own `quality.sh` and
  `scripts/report-experiments.sh`, which core does not have. It runs in the
  sibling, and its only checks here are CI's shellcheck and `bash -n` over
  `scripts/`.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@f97b9f545c4e — since
  2026-12-15T23:10:45Z (issue opened). The worker's check was unverified. None
  of the files the issue names exist on this repository's `Develop`, and this
  repository has no INTENT.md, so no newer change contradicts the issue.
  Classification: **actionable**.
- The `family-sync` job lives in each sibling (for example
  `scripts/family-sync.sh` in NEAT-AI-scorer lists
  `CANONICAL_NAMES=("runlib.sh" "family-pins.sh" "cargo-build-cleanup.sh")`).
  "Fails when a sibling's copy differs" therefore needs each sibling to add the
  new names to its own list.
- The sibling copies were read with `gh api` from `Develop`:
  - `scripts/spell-check.sh` from Forests (identical in Backpropagation,
    Lamarck, Ockham and scorer, with a variant in Predict).
  - `scripts/auto-version.sh` from Forests.
  - `scripts/test-build-cleanup.sh` from Forests and Lamarck (identical).

## Evidence

Backend/CLI and script change only; no UI surface.

```mermaid
flowchart LR
    C["NEAT-AI-core Develop<br/>scripts/auto-version.sh<br/>scripts/spell-check.sh<br/>scripts/test-build-cleanup.sh"] --> S["each sibling's own<br/>scripts/family-sync.sh"]
    S --> D["byte-for-byte copy<br/>in the sibling"]
    N["neat-cli readme_contract"] --> T["Forests / Ockham<br/>tests/readme_contract.rs"]
```

Routing of the remainder: the sibling work belongs to
stSoftwareAU/NEAT-AI-Backpropagation, NEAT-AI-Forests, NEAT-AI-Lamarck,
NEAT-AI-Ockham, NEAT-AI-scorer, NEAT-AI-Rebase, NEAT-AI-Refinery and
NEAT-AI-Predict. This repository's manifests do not declare any of them, so this
run pushed nothing there.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Each script above has one canonical copy here and the
  family-sync job fails when a sibling's copy differs. — evidence:
  `scripts/auto-version.sh`, `scripts/spell-check.sh`,
  `scripts/test-build-cleanup.sh`, `neat-cli/src/readme_contract.rs` — reviewer:
  partial — reason: the three scripts and the flag-contract helper are canonical
  here, but the family-sync job is each sibling's own `scripts/family-sync.sh`.
  Adding these names to it is work in those repositories, which this repository
  does not declare and this run cannot push to. `.cargo/config.toml` is
  deliberately kept out (see Essential Design Decisions).
- **missing** — Backpropagation and Lamarck bump versions with the shared
  `auto-version.sh`. — reviewer: missing — reason: this is a cut-over in
  stSoftwareAU/NEAT-AI-Backpropagation and stSoftwareAU/NEAT-AI-Lamarck, each
  keeping its build-path check and exit-code contract and calling
  `scripts/auto-version.sh <manifest> <base-version> [lockfile]` for the bump.
  Neither repository is declared by this repository's manifests.
- **partial** — `./quality.sh` passes in each repo touched. — evidence:
  `./quality.sh < /dev/null` exit 0 on this branch after the final code commit
  (ed4556b) — reviewer: missing — reason: the reviewer could not run the gate;
  it passed here. The sibling repositories are untouched, so their gates belong
  to their cut-overs.
- **unrequested** — `readme_contract::section` and `help_text` beside the flag
  checks — reviewer: unrequested — reason: both are shared verbatim by the two
  consumers' copies (`section` in both, `help_text` replacing each copy's
  `--help` runner); without them each consumer would keep its own copy.
- **unrequested** — the `spell-check.sh` shebang changed to
  `#!/usr/bin/env bash`, and sibling-issue citations were dropped — reviewer:
  unrequested — reason: the canonical copy should not cite another repository's
  issue numbers; env bash matches the other family scripts.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — Fail loud: a bad lockfile left the manifest already bumped,
  and a re-run then reported "already ahead" — evidence:
  `scripts/auto-version.sh:136` — reason: fixed in this diff. Both files are
  rewritten to temp files before either is moved; the three lockfile-failure
  tests now assert both files are unchanged, and they failed against the old
  script.
- **violation** — macOS bash 3.2: `"${args[@]}"` on an empty array under
  `set -u` — evidence: `scripts/test-build-cleanup.sh:73` — reason: fixed in
  this diff (`${args[@]+"${args[@]}"}`).
- **violation** — Docs agree with code: the usage text and the typo message
  pointed at a README "Spell check" section core does not have — evidence:
  `scripts/spell-check.sh:34` — reason: fixed in this diff. Both now name
  `.codespellrc`, and the typos test asserts it.
- **clean** — the copy-contract headers and the README/AGENTS.md entries match
  the scripts; TDD (new bats gates and a Rust gate); "what" tests with literal
  expected values and a same-version decoy lockfile entry (oracle rule 3); temp
  paths stay inside `BATS_TEST_TMPDIR` / a per-test temp dir; no
  `target-cpu=native`; `help_text` fails loud; an additive public API only (no
  three-phase flow needed); Australian English; shellcheck clean. The reviewer's
  optional notes (`manifest_field` reads the first `version =` line rather than
  scoping to `[package]`, which is unchanged from the sibling copy; `section`
  matches the heading as a substring, as the consumers' copies did) are left as
  inherited behaviour.

## Test Plan

- `tests/scripts/auto_version.bats` (new, 14 tests) covers:
  - `--print`, and `--print` on a malformed version.
  - A patch bump with the manifest and exactly the crate's own lockfile entry
    rewritten (two other packages share the version).
  - Two crate names.
  - A `v`-prefixed base.
  - Head ahead of base, with both files unchanged byte for byte.
  - A downgrade.
  - A lockfile with no entry, two entries, or no lockfile at all, each leaving
    both files unchanged.
  - A malformed base, a missing manifest, and the wrong argument count.
  - A same-version `[dependencies]` line left untouched.

  The three lockfile-failure tests failed against the pre-fix script
  ("Cargo.toml … differ: byte 40, line 3") and pass now.
- `tests/scripts/spell_check.bats` (new, 8 tests) uses a codespell shim
  recording its working directory. It covers:
  - A clean run in the `--root` directory.
  - The default root being the repository that holds the script.
  - Typos (exit 1, "typos detected", names `.codespellrc`).
  - Codespell missing.
  - A missing root, `--root` with no value, and an unknown option.
  - `--help`.
- `neat-cli/tests/readme_contract.rs` (new, 8 tests) covers:
  - `long_flags`, with the Forests fixture plus mid-word, upper-case and
    trailing-dash cases.
  - `section`: stops at the next heading, absent heading, last section.
  - `undocumented_flags` and `unknown_flags`, with literal expected lists and
    the foreign-flag excuse.
  - `help_text` concatenating top-level and subcommand `--help` from a script
    fixture, and returning `Err` naming a failing subcommand.
- No existing test was edited.
- `bats tests/scripts/auto_version.bats tests/scripts/spell_check.bats < /dev/null`:
  22 passed, re-run after the last `auto-version.sh` header edit (the dropped
  `Issue #45` citation; `grep -n 'Issue #' scripts/auto-version.sh` now shows
  only `#1001`), with shellcheck clean.
- `cargo test -p neat-cli --test readme_contract < /dev/null`: 8 passed.
- `./quality.sh < /dev/null`: exit 0 ("All quality checks passed!") on ed4556b.

Not done or not checked: the sibling cut-overs above. The scripts were not run
on a macOS host; the bash 3.2 fix was reviewed, not executed under 3.2.
`test-build-cleanup.sh` was not executed (it needs a sibling's files).
