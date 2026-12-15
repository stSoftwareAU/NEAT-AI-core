# Zero-edge acceptance record re-verified at v0.44.9 (Issue #909)

## Summary

Re-verifies the #909 acceptance record on the current core head and records the
result. The core regression guard and the family record already landed in PR
#989 (`6e066e9`); this PR adds section 8 to
`docs/research/compaction-zero-edge-acceptance-2026-12-15.md` with the re-check
at `f0f94ce` (v0.44.9) and names the owning repository for the one uncovered
producer. No code changes.

Two items the tracker requires before it closes cannot be done from this
repository, so this PR is Part of #909.

## Spec

### Intent and Rationale

- #909 is an acceptance tracker that requires recorded evidence for each
  repository. The record was written at `b63daf4`; this re-checks it on the head
  that ships the guard, so the evidence matches a released tag.

### Essential Design Decisions

- NEAT-AI-Examples is a consumer, not a dependency declared in this repo's
  manifests, so no branch was pushed there. The record names it as the owning
  repository and points to the ready issue draft in its section 7.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f0f94cece325 — since
  2026-12-05T00:34:53Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: partially superseded — PR #989
  (`6e066e9`) already delivered the core guard, the measurements and the family
  record; this PR adds only the re-verification.
- Every dependency issue #909 lists is closed (Backpropagation #220 as not
  planned, covered by the owner's triage comment on #909).
- This run's `gh` writes are limited to NEAT-AI-core. A `gh issue create` in
  NEAT-AI-Examples was refused with `WRITE_REPO_BLOCKED`, although the token's
  repository permissions include `push` and `triage`.

## Evidence

Documentation only. Checks run on 2026-12-15 against the head:

- `cargo test -p neat-core --test zero_edge_acceptance --test
  compact_no_zero_manufacture`:
  13 and 4 passed.
- `wasm-bundle.yml` run 49654132837 at `f0f94ce`: success.
- `gh issue view` on core #908, #893, #894, #895, NEAT-AI #4208, Forests #160,
  Lamarck #301, Rebase #150, Ockham #304, Discovery #2590 and Backpropagation
  #220: all closed.
- Pins read through `gh api` at each `Develop` head: NEAT-AI `83b97ed`, Predict
  v0.30.2, Refinery `^7.0.16`, Examples JSR NEAT-AI 8.0.4.
- NEAT-AI-Examples at `ffa9624`: no `compact` or `finaliseExactZero` call in the
  three producer files, and no zero-edge issue.
- `gh api repos/<r> --jq .private` for each repository in
  `scripts/downstream-consumers.txt`: all seven `false`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — If any producer is not covered, raise linked implementation
  issue in that repo before closing this tracker. — reviewer: missing — reason:
  external: NEAT-AI-Examples is not covered (record section 4). This run tried
  `gh issue create` there with the section 7 draft, and the run's write guard
  refused it (`WRITE_REPO_BLOCKED`, allowlist NEAT-AI-core only). An operator
  files the draft unchanged with the worker's `route-issue` command and links
  it from #909.
- **missing** — Private consumers validate separately without publishing
  private data. — reviewer: missing — reason: external: no private consumer is
  visible to this run (all seven registered consumers report `private=false`)
  and none has reported. Each one runs record section 7 in its own environment
  and reports only pass/fail, its tag and counts.

## Test Plan

- No tests added or changed. The existing guard
  `neat-core/tests/zero_edge_acceptance.rs` (13 passed) and
  `neat-core/tests/compact_no_zero_manufacture.rs` (4 passed) were run on the
  head.
- `npx --no-install markdownlint-cli2` on the record: 0 issues.
- `./quality.sh < /dev/null` on the head: passed ("All quality checks passed!").
