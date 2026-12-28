## Summary

Moved the Mermaid checker to standard-library Python and switched the local and
Markdown CI scans to it. Removed the superseded TypeScript implementation;
retained its 14 tests through a temporary subprocess bridge.

Part of #1088

## Spec

### Intent and Rationale

- #1086 requires two PRs per port: logic first, tests second. This is the first
  PR; the test migration is deliberately reserved for the second.
- Python owns fence extraction, validation, traversal and diagnostics. The
  TypeScript bridge only transports calls and results for the existing tests.

### Essential Design Decisions

- Preserve the existing structural check, including validation precedence,
  recognised diagram keywords, entity handling and directory exclusions.
- Preserve JavaScript whitespace, ASCII entity matching, newline handling and
  UTF-16 path sorting rather than changing behaviour during the port.
- Keep Deno setup/cache steps until the TypeScript tests and bridge are retired
  in the second PR. No test assertions were dropped.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@3fe6baaea42d — since
  2026-12-27T02:35:14Z (issue opened) — NOT verified: `markdown-lint.yml` is
  named without a directory and is not a file at the root of Develop, so it was
  not checked. Classification: **actionable** after direct GitHub API checks
  found no subsequent commits for the checker, tests, actual workflow path,
  `quality.sh` or `INTENT.md`; the checkout has no `INTENT.md`.
- Executor instructions explicitly prohibit delegation, so independent reviewer
  agents were not dispatched. Review findings below are self-assessed, with no
  independent-review provenance claimed.

## Evidence

- CLI/workflow change; no visual surface changed.
- Original baseline: 14 TypeScript tests passed. Both implementations returned
  the identical 396 Markdown paths and zero findings before retirement, so there
  were no finding paths or line numbers to list. Both CLIs exited 0 with
  `check-mermaid: all Mermaid blocks passed`.
- An additional temporary differential comparison of 281 fence/type/entity,
  precedence, whitespace and newline cases returned identical blocks, findings
  and formatted diagnostics. No differences were observed; this is parity
  evidence, not a full Mermaid grammar audit.
- The actual workflow command returned exit 1 for a broken sequence message,
  naming `./bad.md:1 (sequenceDiagram): Line 2:` and `unescaped ';'`. Replacing
  the semicolon with an em dash returned exit 0 and the success message.
- Issue provenance checked: #1088 — Port the Mermaid check to Python; #1086 —
  Move the scripts of NEAT-AI-core off Deno.

```mermaid
flowchart LR
    T[Existing TypeScript assertions] --> B[Temporary test bridge]
    B --> P[Python checker]
    Q[quality.sh scan] --> P
    W[Markdown workflow scan] --> P
    P --> D[Findings and exit status]
```

## Acceptance Criteria

Self-assessed; independent review was not run because delegation was prohibited.

- **met** — Every case in `tests/check_mermaid_test.ts` passes against the
  Python. — evidence: all 14 original tests pass through
  `tests/check_mermaid_bridge.ts`.
- **met** — Both report the same files and lines on this repository. — evidence:
  identical 396-path corpus and empty findings; 281 differential cases also
  preserve finding lines and diagnostic text.
- **partial** — Port the script and its tests, using only the Python standard
  library. — evidence: `scripts/check_mermaid.py`; reason: the required first PR
  moves logic only. The second PR must port all 14 cases to `unittest`, remove
  the TypeScript tests/bridge and remove workflow Deno setup/cache steps.

## Standards Review

Independent review not run: the executor instruction says “Do not delegate”.
Self-review checked scope, standard-library-only production dependencies,
unchanged TypeScript assertions, explicit failure propagation, scan parity,
Australian English, documentation references and staged-path safety.

## Test Plan

- `deno test --allow-read --allow-write --allow-run=python3 tests/check_mermaid_test.ts`
  — passed, 14 tests. Before adding Python, the same bridged suite failed with
  `ModuleNotFoundError: No module named 'check_mermaid'`; the original baseline
  passed. This is a port, not a diagnosed bug fix.
- `tests/check_mermaid_test.ts` changes only the import and documented command;
  every original assertion remains. `tests/check_mermaid_bridge.ts` contains
  transport and result types, with no duplicate checker implementation.
- `bats tests/scripts/markdown_lint_workflow.bats tests/scripts/docs_ci_blind_spots.bats`
  — passed, 29 tests. Old TypeScript-command expectations move to Python;
  unconditional execution, repository ownership and successful tree scanning
  remain protected. Broken-diagram checks now require exit 1 and cause text.
- Added workflow contract acceptance/refusal cases and execution of the actual
  workflow scan against broken and repaired Markdown. YAML block scalars and
  whitespace variants pass; missing, conditional, ignored-failure, old-runtime
  and shell-masked scans are rejected.
- Corpus comparison covered the repository Markdown, including the PR archive;
  no parity false positives or false negatives were observed. This preserves the
  existing scan exclusions and narrow structural validation contract.
- `deno lint` and `deno fmt --check` on the two test transport files passed.
- `./quality.sh < /dev/null` — passed, including shell tests, TypeScript checks,
  Mermaid/parity checks, codespell, both lockfile audits, Rust workspace tests,
  Clippy, doctests, documentation and debug/release builds.
- Applied `scripts/next-version.sh` and
  `scripts/lockfile-freshness.sh --update`; both lockfiles resolve successfully.
- Historical PR summaries retain their historical TypeScript command evidence;
  current AGENTS/workflow/local-gate references name Python.

## Merge verification

Hosted CI and independent review remain pending. No push or PR creation was
assigned to this executor.

## Not performed / remaining risks

Second PR: Python test migration and retirement of the temporary bridge and
workflow Deno setup/cache. The local quality gate skipped downstream consumers
(opt-in locally), the optional cargo-cyclonedx test (tool absent) and optional
cargo-edit upgrades (tool absent). Hosted CI was not run here. The checker
retains its existing structural scope; it is not a full Mermaid parser.
