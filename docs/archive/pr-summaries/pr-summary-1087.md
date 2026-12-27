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
- Independent Spec and Standards reviewer sub-agents reviewed the diff from
  `origin/Develop` (`b9d1cdee23954193fd07add3e46b089439ee027f`) to `bb94d32`.
  Spec received only that diff and issue #1087's body. Standards received the
  diff and checked for `CODING-STANDARDS.md`, which is absent; its observations
  therefore do not establish repository standards compliance.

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

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — The compaction parity tests that CI runs are untouched and pass. —
  evidence: no tests or CI configuration change in the reviewed diff; the
  targeted Deno run and complete quality gate reported below passed — reviewer:
  partial — reason: the author's met status includes the previously reported
  execution results; the reviewer independently confirmed only untouched files,
  since the permitted diff contains no execution logs or CI results and test
  passage remains unverified by that reviewer.
- **met** — The stored results stay, each with the commit that made them. —
  evidence: no golden JSON or report payload changes; the 19-result provenance
  table in `docs/research/compaction-baseline.md` and individual research
  notices link writing commits — reviewer: met — reason: the reviewer confirms
  preservation and attribution from the diff, but cannot authenticate the cited
  commits or blob comparisons from that input; exact recorder execution
  revisions remain unrecorded, as documented.
- **met** — Delete the retired harness and record its last containing commit in
  the research documents. — evidence: all 17 harness scripts are deleted and all
  17 changed research documents identify the supplied diff base
  `b9d1cdee23954193fd07add3e46b089439ee027f` as the final pre-removal revision —
  reviewer: met
- **partial** — Check that nothing but documents under `docs/research` mentions
  them. — evidence: `docs/research/compaction-baseline.md` reports reference
  audit exceptions in two archived PR summaries and a Rust provenance comment;
  this summary also mentions removed scripts — reviewer: partial — reason: the
  literal research-only condition is not satisfied; historical references were
  deliberately preserved, and the absence of executable dependencies cannot be
  independently reproduced from the reviewer's diff-only input.
- **unrequested** — Add `docs/archive/pr-summaries/pr-summary-1087.md`. —
  evidence: the added process, validation and acceptance report goes beyond
  deleting the harness and annotating research documents — reviewer: unrequested
  — reason: the executor workflow requires this report and the current task
  explicitly requires its independent review sections; its claims are not
  independent verification.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **Limited — repository standards unavailable.** The independent reviewer read
  the entire diff and confirmed `CODING-STANDARDS.md` is absent from the tracked
  tree and repository root. Repository standards compliance cannot be assessed;
  no sibling's standards were substituted.
- **clean** — The independent reviewer's observations: executable changes only
  delete the 17 legacy harness scripts; remaining additions are documentation.
  No Rust implementation, public API, tests, workflows or retained result
  payloads change. Historical notices consistently identify an immutable archive
  and distinguish it from result-writing and measured-source revisions. No
  concrete defect was found on added or changed lines within the permitted
  evidence. These observations are limited by the unavailable standards file.
- **Summary maintenance** — The reviewer identified stale claims that delegation
  was prohibited and independent reviews were unavailable. This summary now
  records both independent reviews and their limitations. No implementation
  breach was reported; no code changes or test reruns were required.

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
