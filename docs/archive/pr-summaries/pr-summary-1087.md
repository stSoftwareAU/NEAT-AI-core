## Summary

Removed the 17 retired legacy compaction harness scripts (5,791 lines). Research
documents retain their measurements and caveats, link the final pre-removal
checkout and identify the retained results' writing commits.

Closes #1087. Part of #1086.

## Spec

### Intent and Rationale

- The migration harness has no retained executable callers. Golden captures,
  Rust parity tests, stored reports and active WASM parity scripts stay
  unchanged.

### Essential Design Decisions

- Preserve historical references in PR summaries 778 and 830 and the provenance
  comment in `neat-core/tests/compact_legacy_unused.rs`; they are not
  dependencies.
- Distinguish the archive SHA from the recorded TypeScript/scorer revisions and
  capture-producing commits. Exact pre-commit recorder working trees were not
  recorded.
- Use the existing `version-increment` CI job documented in `RELEASING.md` for
  the parent issue's required version bump.
- No delegation or reviewer agents were used, as explicitly required by this
  executor task. The review below is the executor's own check, not independent
  review.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@b9d1cdee2395 — since
  2026-12-27T02:35:12Z (issue opened) — NOT verified:
  `benchmark_legacy_compaction.ts` is named without a directory and is not a
  file at the root of Develop, so it was not checked;
  `capture_legacy_compaction.ts` is named without a directory and is not a file
  at the root of Develop, so it was not checked; `ci.yml` is named without a
  directory and is not a file at the root of Develop, so it was not checked
- **Actionable:** independently queried Develop history through `gh api` for all
  17 actual script paths, `.github/workflows/ci.yml` and `INTENT.md` since issue
  creation; all returned no changes. No `INTENT.md` is tracked. Develop matched
  `b9d1cdee23954193fd07add3e46b089439ee027f`, the verified archive revision.
- Each of the 19 indexed retained JSON files matches the blob ID in its latest
  writing commit; multi-change captures also link earlier writing commits.
- #1087: Archive the legacy compaction harness. #1086: Move the scripts of
  NEAT-AI-core off Deno. Both issue bodies were read in this run.

## Evidence

- `docs/research/compaction-baseline.md` records result provenance and reference
  audit exceptions. All 17 affected research documents link the immutable
  archive.
- Diff audit confirms no changes under `.github/`, `neat-core/tests/`, `tests/`,
  or to retained scripts and result payloads. Original research text is
  unchanged apart from historical headings and the added notices/provenance.
- Repository maintenance only; no visual surface or new runtime input,
  dependency, privilege or injection boundary.

## Acceptance Criteria

Executor assessment; independent reviewer verdicts are unavailable because this
run explicitly prohibits delegation.

- **met** — The compaction parity tests that CI runs are untouched and pass. —
  evidence: `tests/wasm_compact_parity_test.ts` and
  `neat-core/tests/compact_creature_json.rs` passed through the targeted Deno
  run and the complete quality gate respectively; their files are unchanged.
- **met** — The stored results stay, each with the commit that made them. —
  evidence: the provenance table in `docs/research/compaction-baseline.md`,
  verified commit blob IDs and unchanged golden/report payloads.

## Standards Review

- **clean** — Executor checked exact deletion scope, historical-reference
  exceptions, immutable provenance, retained regression protection, Australian
  English in additions, and the staged paths. No new implementation or test API.
- Independent Spec and Standards reviews were not run: executor task prohibits
  delegation.

## Test Plan

- No tests added, modified or removed. This retires an unused research harness;
  existing parity/regression coverage remains intact. No failing-first claim.
- `./scripts/typescript-check.sh < /dev/null`: passed, 22 TypeScript files.
- `deno lint` and `deno fmt --check`: passed, 25 files each.
- `deno test --allow-read tests/wasm_compact_parity_test.ts tests/wasm_prune_parity_test.ts tests/wasm_score_verified_parity_test.ts`:
  passed, 73 tests.
- `timeout 900 ./quality.sh < /dev/null`: passed, including shell checks, Deno
  checks, dependency audits, Rust build/lint/check, workspace integration tests,
  doctests, isolation check, documentation and release build.
- `git diff --check`: passed. Research relative links resolve.

## Merge verification

- Pending: CI execution, automatic version increment and normal code review.
- Not run locally: opt-in downstream consumer compilation and built WASM bundle
  replay. The gate retained its existing ignored Rust test and optional-tool
  skips.
- Remaining provenance limit: exact pre-commit recorder execution revisions were
  not recorded; committed writing changes and measured source revisions are
  linked.
