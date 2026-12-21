## Summary

Extend the existing family-copy diagnostic to require core's Deno pin and
checker in the five Deno siblings and reject superseded standalone helpers.
Record default-branch adoption and the separate sibling migrations. Part of
#1059.

## Spec

### Intent and Rationale

- Reuse the canonical pair delivered by PR #1063 and the existing copy checker;
  matching hand-maintained pins do not establish automatic distribution.

### Essential Design Decisions

- Keep `2.9.9` and the existing `2.9.x` restriction. The Deno consumer list in
  `scripts/check-family-script-copies.sh` derives both expected paths per
  sibling.
- Compare working-tree bytes and committed `HEAD`; an uncommitted refresh is
  insufficient evidence. Retire standalone checks, preserving multipurpose
  Examples/Explore tests and Examples' composite action.
- Sibling changes belong in their owning repositories. The migration record
  identifies existing sync mechanisms, required CI and protection to keep;
  this core commit cannot land those changes.
- Separate Spec and Standards reviewer sub-agents reviewed the branch diff.
  Spec received only the diff and issue body; Standards received only the diff
  and notice that this repository has no `CODING-STANDARDS.md`.

### Undiscoverable Facts

- Supplied record, before manual revalidation:

  > Intent revalidation: unverified — reviewed Develop@8801efd41f29 — since
  > 2026-12-20T07:17:13Z (issue opened) — NOT verified:
  > `.github/actions/setup-deno-env/action.yml` is not a file at that path on
  > Develop and no commit since the issue was opened touched it, so it was not
  > checked; `.github/setup_deno_env_action_test.ts` is not a file at that path
  > on Develop and no commit since the issue was opened touched it, so it was
  > not checked; `.github/workflows/family-sync.yml` is not a file at that path
  > on Develop and no commit since the issue was opened touched it, so it was
  > not checked; `cargo-build-cleanup.sh` is named without a directory and is
  > not a file at the root of Develop, so it was not checked; `family-pins.sh`
  > is named without a directory and is not a file at the root of Develop, so it
  > was not checked; `runlib.sh` is named without a directory and is not a file
  > at the root of Develop, so it was not checked;
  > `scripts/check-workflow-deno-pin.sh` is not a file at that path on Develop
  > and no commit since the issue was opened touched it, so it was not checked;
  > `test/ci/DenoVersionPin.ts` is not a file at that path on Develop and no
  > commit since the issue was opened touched it, so it was not checked;
  > `tests/workflow_helpers_test.ts` is not a file at that path on Develop and
  > no commit since the issue was opened touched it, so it was not checked;
  > `tests/workflow_setup_deno_consistency_test.ts` is not a file at that path
  > on Develop and no commit since the issue was opened touched it, so it was
  > not checked

- Classification: **Partially superseded**. Manual GitHub API checks covered 14
  core paths and 38 sibling paths since issue creation, resolving script
  directories and sibling-owned paths. The only returned commit was
  `8826e57986f9bb9c45c207472dfc9b2abefd9e7d` / PR #1063, whose changes and PR
  were read. Its canonical checker and copy contract are already met and
  retained. Root `INTENT.md` was absent from the 14 inventoried repository
  trees.
- The inventory covers all 14 active `NEAT-AI*` repositories. None of the five
  Deno siblings had adopted the shared checker at the recorded revisions. GitHub
  branch rules were read to identify their required checks.

## Evidence

- Shell/CLI change; `docs/research/deno-pin-adoption.md` records revisions,
  installation entry points, existing adoption and each sibling's migration.
- The canonical checker accepted the six repositories' downloaded workflow and
  composite-action YAML: 19 setup steps. Fresh sparse Develop checkouts at the
  recorded revisions matched the API inventory.
- The real family-copy command exited 1 as expected: the shared checker is
  missing in all five siblings, and standalone NEAT-AI/Lamarck checks remain.
  Existing non-Deno copy drift was also reported. This is adoption evidence, not
  a claim that downstream distribution is complete.
- #1059: Give the family Deno pin one home: canonical .deno-version and pin
  check, carried by family-sync.

```mermaid
flowchart LR
    C["core: canonical pin and checker"] --> G["existing copy diagnostic"]
    S["five sibling checkouts"] --> G
    G --> R["missing or stale copies and retired helpers"]
    C -. "pending sibling family-sync migrations" .-> S
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — A Deno upgrade is one change in NEAT-AI-core, and family-sync
  carries it to every Deno repo. — evidence:
  `scripts/check-family-script-copies.sh` requires the canonical pair in five
  siblings; `tests/scripts/family_script_copies.bats` exercises stale copies.
  — reviewer: partial — reason: the diff adds a read-only diagnostic, with no
  family-sync changes that distribute either file. NEAT-AI, Examples, Explore,
  Lamarck and Refinery still need their own sync and required-CI migrations;
  documentation and matching pins do not establish automatic distribution.
- **partial** — One shared pin check replaces the four per-repo helpers. —
  evidence: `scripts/check-family-script-copies.sh` rejects the standalone
  NEAT-AI/Lamarck helpers; `tests/scripts/family_script_copies.bats` exercises
  rejection of Lamarck's checker. — reviewer: partial — reason: no sibling
  helper is removed or migrated, no Examples/Explore pin assertions are
  replaced, and no downstream execution of the shared checker is wired in
  this diff. Requiring matching files cannot establish replacement.
- **unrequested** — Replace the checkout iteration's `mapfile` array with a
  process-substitution `while` loop. — evidence:
  `scripts/check-family-script-copies.sh` changes the iteration structure.
  — reviewer: unrequested — reason: this incidental refactor has no
  demonstrated connection to either criterion; the reviewer found no defect
  in it. It predates this summary repair and is retained under the instruction
  to leave already quality-gated code unchanged.

The executor sub-agent confirmed that the outstanding sync workflows, callers
and helpers are absent from core and belong to sibling repositories. No core
code change can land those migrations. Both criteria remain partial; neither
the author nor the reviewer claims they are met.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Diff-level consistency of Deno copy-policy expansion,
  retired-helper scope, behavioural tests and documentation; the independent
  Standards reviewer found no demonstrable defect in the supplied diff.

Scope limitation: `CODING-STANDARDS.md` is absent from the working tree and
base branch. The reviewer received that absence notice, not substitute
standards, so full standards compliance could not be assessed. The reviewer
did not execute tests or independently verify external inventory claims.

## Test Plan

- `tests/scripts/family_script_copies.bats`: five added outcome tests cover
  stale pin/checker bytes, a retired checker, stale committed pins after a disk
  refresh, and permitted multipurpose files remaining untouched. The first three
  were observed failing against unchanged base production code (exit 0 instead
  of 1), then passing after the policy extension.
- Existing assertions are retained. Fixture directory creation now supports
  root-level files and the retired helpers' parent directories; existing
  missing-copy, per-copy drift, symlink, HEAD and multiple-finding tests still
  run.
- `timeout 180 bats tests/scripts/family_script_copies.bats tests/scripts/workflow_deno_version_pin.bats < /dev/null`:
  passed, 31 tests. The unchanged checker suite protects workflow and composite
  validation, checkout ordering, malformed/missing pins and vacuous sweeps.
- Shellcheck, Bash syntax, Markdown lint, codespell and `git diff --check`
  passed.
- `timeout 900 ./quality.sh < /dev/null`: passed, including the shell suite,
  TypeScript/style checks, dependency audits, Rust tests/doctests, docs and
  release build. Its opt-in downstream compilation was skipped by default;
  optional dependency upgrading was skipped because cargo-edit was unavailable.
- Retry executor validation: the same targeted Bats command passed all 31
  tests, and `timeout 30 bash scripts/check-deno-pin.sh --root . < /dev/null`
  passed against core's six setup steps. No production code or tests changed
  in this retry.
- Retry full validation: `timeout 900 ./quality.sh < /dev/null` passed again,
  including Rust tests, doctests, documentation and the release build, with
  the same optional-check skips described above.

## Merge verification

Remote CI and the worker's pre-PR verification have not been observed.

Not performed: sibling edits or quality gates, opt-in downstream compilation,
or a push (not assigned to this pass). Remaining
risk: the issue's distribution and replacement criteria await sibling adoption;
#1059 remains open.
