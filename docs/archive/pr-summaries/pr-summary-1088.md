## Summary

Ported the Mermaid checker and all fourteen original tests to Python using only
its standard library. Local and Markdown CI gates now run Python directly; the
TypeScript implementation, test bridge and tests are removed, along with unused
Deno setup/cache steps in the Markdown workflow.

Part of #1088

## Spec

### Intent and Rationale

The current completion request finishes the test migration in this branch.
`scripts/check_mermaid.py` owns extraction, validation, traversal and
diagnostics. The port preserves the existing narrow structural contract,
JavaScript whitespace/entity semantics, newline handling and UTF-16 path
ordering.

### Essential Design Decisions

- Use standard-library `unittest` with the fourteen original fixtures and
  assertions. No subprocess bridge or duplicate production checker remains.
- Run the checker unconditionally and propagate its exit status in both gates.
- Derive the documentation assertion's checker path from the actual workflow
  command. Exercise that same assertion with a changed workflow and stale prose,
  then restore agreement by updating the prose.

### Undiscoverable Facts

Core has no `CODING-STANDARDS.md`. The independent Standards review uses the
fleet file from the sibling VibeCoder checkout. The reviewers receive separate
restricted inputs: diff plus issue body, or diff plus that standards file.

## Evidence

- Original baseline: fourteen TypeScript cases passed against the Python port
  through the temporary bridge before its retirement.
- Current run:
  `python3 -m unittest discover -s tests -p check_mermaid_test.py
  < /dev/null`
  passed all fourteen migrated cases.
- Current independent corpus comparison: a temporary harness imported the
  original TypeScript checker from base
  `3fe6baaea42db749a2891a2fb7e6ce5ca128562b` and compared its
  `collectMarkdownFiles` and `checkTree` JSON results with Python's
  `collect_markdown_files` and `check_tree`. Both returned the same 397 Markdown
  paths in the same order and zero findings. Thus there are no repository
  finding lines to enumerate. This checks repository parity, not the entire
  Mermaid grammar.
- Earlier differential comparison covered 281 fence/type/entity, precedence,
  whitespace and newline cases with identical findings and diagnostic text.
- Current focused Bats run: thirty workflow/documentation tests passed,
  including execution of the actual workflow command against broken and repaired
  Markdown. The broken diagram exits 1 with its file, fence line, body line and
  cause; the repaired diagram exits 0.

```mermaid
flowchart LR
    T[Python unittest fixtures] --> P[Python checker]
    Q[quality.sh scan] --> P
    W[Markdown workflow scan] --> P
    P --> D[Findings and exit status]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Every case in `tests/check_mermaid_test.ts` passes against the
  Python. — evidence: `tests/check_mermaid_test.py`, fourteen passing cases —
  reviewer: met
- **met** — Both report the same files and lines on this repository. — evidence:
  the independent 397-path comparison described above — reviewer: met
- **met** — Port the script and its tests, using only the Python standard
  library. — evidence: `scripts/check_mermaid.py`, `tests/check_mermaid_test.py`
  — reviewer: met
- **met** — Change `markdown-lint.yml` and `quality.sh` to run it. — evidence:
  `.github/workflows/markdown-lint.yml`, `quality.sh` — reviewer: met
- **met** — `markdown-lint.yml` goes red on a broken diagram. — evidence:
  `tests/scripts/markdown_lint_workflow.bats` executes the actual scan command
  against broken and repaired files — reviewer: met
- **unrequested** — Cargo dependency upgrades and workspace patch bump —
  reviewer: unrequested — reason: pre-existing automated maintenance commits on
  this branch; no further dependency changes in this completion pass.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Standard-library dependencies, removal of superseded TypeScript,
  preservation of all fourteen behavioural cases, explicit failure propagation
  and actual workflow command execution.
- **clean** — Workflow contract tests reuse the live assertion; documentation
  pins derive the checker path from checked-in YAML and the live drift test
  rejects stale prose and accepts matching updates.
- **clean** — Current documentation references follow the Python migration; the
  Deno census test derives its expectation independently from live YAML and
  refuses zero steps. Standards re-review confirmed no new violations.

Reviewer inspected the diff and fleet standards only; tests were not run by that
reviewer.

## Test Plan

- Python unittest: fourteen cases green. Temporarily shifting diagnostic body
  lines by one made three tests fail; reverting the mutation restored green.
- Focused Bats: forty-two cases green with stdin from `/dev/null`. The new live
  documentation assertion regression failed against the previous literal
  filename check, then passed after deriving the path from the workflow.
  Changing only the workflow path fails; updating the documentation restores
  agreement. The unconditional-gate prose assertion remains.
- Full quality initially caught the historical Deno setup count floor (six, now
  five after the Mermaid removal). The test now compares the checker's count
  with an independent nonzero census of live YAML. Its twelve cases pass; the
  Spec reviewer classifies the adjustment as necessary scope, reviewer: met.
- `git diff --check`: passed.
- Full `./quality.sh < /dev/null`: passed on the completed port, including all
  969 shell tests, TypeScript checks, Mermaid validation, workspace tests,
  lockfile audits, Clippy, doctests, documentation and debug/release builds.
- Both local and hosted Mermaid invocations were updated; current README and
  AGENTS references were swept. Historical summaries retain historical commands.

## Merge verification

Hosted CI is pending. This pass commits only; PR creation and auto-merge belong
to the worker.

## Not performed / remaining risks

Hosted CI was not run here. The checker retains its existing structural scope;
it is not a full Mermaid parser. The quality run skipped opt-in local downstream
consumers and optional absent cargo-cyclonedx/cargo-edit tools.
