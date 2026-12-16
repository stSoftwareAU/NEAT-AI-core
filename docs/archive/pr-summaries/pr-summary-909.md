# Zero-edge acceptance record re-verified at v0.44.11 (Issue #909)

## Summary

Closes the two items the #909 acceptance record left unverified, and re-checks
the rest at the current core head. This PR adds section 9 to
`docs/research/compaction-zero-edge-acceptance-2026-12-15.md` and points
sections 3, 5 and 7 at it. No code changes.

- NEAT-AI's pinned `assetSha256` equals the GitHub-computed digest of the wasm64
  bundle asset it pins.
- NEAT-AI 9.1.4 (the first release with a #908 bundle) and later are on JSR.

Two items the tracker requires before it closes cannot be done from this
repository, so this PR is Part of #909.

## Spec

### Intent and Rationale

- #909 asks to "Verify existing migration releases and current pinned
  dependencies, including WASM/native parity" and to record evidence for each
  repository. The record had two gaps there: the bundle digest and JSR
  availability. Both can be checked by API reads, so this run checked them.

### Essential Design Decisions

- The digest comes from the release asset's `digest` field, because the sandbox
  still refuses the asset download. The record says so rather than claiming a
  locally computed hash.
- NEAT-AI-Examples is a consumer, not a dependency this repo's manifests
  declare, so no branch was pushed there.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@8bfec6f60cc8 — since
  2026-12-05T00:34:53Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: partially superseded — PRs #989
  (`6e066e9`) and #992 (`35fb7ac`) already delivered the core guard, the
  measurements and the family record; this PR adds only section 9.
- NEAT-AI-Examples still has no zero-edge issue (newest is #899, closed), and
  this run's `gh` writes are limited to NEAT-AI-core.

## Evidence

Documentation-only change; no code or UI files are touched.

- `gh api repos/stSoftwareAU/NEAT-AI-core/releases/assets/876138800 --jq .digest`
  returns
  `sha256:a500725878b2f7ad44601befb57b3ae1a9246b0210a8d449e9a01bd56c9248c0`, the
  `assetSha256` in NEAT-AI `deno.json` at `456a319`.
- `https://jsr.io/@stsoftware/neat-ai/meta.json` lists `9.1.4` and `latest`
  `9.1.24`.
- `cargo test -p neat-core --test zero_edge_acceptance --test
  compact_no_zero_manufacture`
  at `8bfec6f`: 13 and 4 passed.

## Acceptance Criteria

- **missing** — "If any producer is not covered, raise linked implementation
  issue in that repo before closing this tracker." — reason: external: an
  operator files the section 7 draft in `stSoftwareAU/NEAT-AI-Examples` with the
  worker's `route-issue` command and links it from #909; this run's `gh` writes
  are refused outside NEAT-AI-core.
- **missing** — "Private consumers validate separately without publishing
  private data." — reason: external: each private consumer runs the section 7
  procedure in its own environment and reports only pass/fail, its pinned tag
  and counts; none is visible to this run.

## Test Plan

- No test added or edited; the change is documentation only.
- `cargo test -p neat-core --test zero_edge_acceptance --test
  compact_no_zero_manufacture`
  on the head: 13 and 4 passed.
- `./quality.sh < /dev/null` on `5f6eda4`: exit 0 ("All quality checks
  passed!").
