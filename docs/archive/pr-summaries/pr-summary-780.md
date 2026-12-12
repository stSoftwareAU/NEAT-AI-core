## Summary

The compaction ownership guard now catches a retired TypeScript rewrite that was
moved to a new file, not just one left at its old path. This PR also adds a 12
December 2026 family evidence snapshot for the migration acceptance gate. Pins
and controlled-hardware performance are still open, so this PR does not close
the gate. Part of #780.

- `scripts/check-compaction-ownership.sh` gains `RETIRED_SYMBOLS`, the 11
  functions the eight retired files exported, read from NEAT-AI `7c9b2bc`, the
  parent of the deletion commit.
  - It rejects a line-start `function` declaration or a `const`/`let`/`var`
    binding of any of those names in JS/TS files. The scan covers the committed
    `HEAD` and the working tree, untracked files included.
  - Comments, including multi-line `/* … */` blocks, are stripped before the
    match (`git grep` only nominates candidate files), so a retired name quoted
    in a block comment is not a definition. Line numbers are preserved.
  - A `git grep` error fails closed.
  - `--list-retired-symbols` prints the policy.
- `docs/research/compaction-ownership-gate.md` describes the new scan, its
  detection boundary, and the procedure for adding future retirements: the path
  and its exported names, each with a rejection test.
- `docs/research/compaction-family-evidence-2026-12-12.md` records:
  - the guard run over fresh `Develop` clones of all fourteen repositories;
  - the corpus and positive-control results;
  - each consumer's resolved core pin;
  - default-branch CI status, including NEAT-AI-Predict's PR-only CI: its
    `Develop` tree is identical to PR #71's head, where all eleven workflows
    passed;
  - the release path and rollback lever for each of six stages;
  - what is still outstanding.

## Spec

### Intent and Rationale

- The 2026-12-07 snapshot noted that a renamed or moved copy was outside the
  guard's boundary. A moved copy usually keeps its exported name, so a
  definition scan by name closes the most likely reintroduction route cheaply.
  This needs no algorithm detector.
- #780 asks for evidence rather than closure on merge, so the current family
  state is recorded with exact revisions instead of being asserted.

### Essential Design Decisions

- Only definitions match. Imports and calls must keep passing, because NEAT-AI's
  thin adapters and tests may still reference the names. Comments (line and block),
  longer names, Rust and Markdown are not matched either.
- The scan reads `HEAD` and the working tree, matching the path check's rule
  that a local deletion does not prove a release retired the file. Files ignored
  by `.gitignore` are not scanned, and the gate doc says so.
- The guard is still a local, hand-run acceptance command over a fourteen-repo
  workspace. No PR job clones the family: an unconditional core PR gate would go
  red on other repositories' state. CI runs the hermetic self-tests.
- Consumer pin moves happen in those repositories, by family sync. None of them
  is a dependency in core's manifest, so this run pushed nothing there.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4e152aa8352a — since
  2026-11-26T07:33:40Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. In its triage comment
  the owner noted that every dependency is closed, and that #893, #894 and #908
  shipped, so only parity, cutover and deletion verification remain.
- The owner closed NEAT-AI-Forests #153 on 2026-12-12, after Forests PRs #172
  and #173 merged. PR #173 itself says its ten shared-VM pairs are not
  no-regression or speedup acceptance.
- Positive control: the eight retired files were fetched from NEAT-AI `7c9b2bc`
  and placed untracked at `src/moved/` in one clone. They produced exactly 11
  blockers, one per `export function` line in them. The copies were removed
  afterwards.

## Evidence

```mermaid
flowchart LR
    W["family workspace<br/>14 checkouts"] --> P{"retired path<br/>on disk or in HEAD?"}
    W --> D{"retired name defined<br/>in HEAD or working tree?"}
    P -- yes --> B["BLOCKED, exit 1"]
    D -- yes --> B
    D -- "git grep error" --> B
    P -- no --> OK
    D -- no --> OK["PASS: bounded check,<br/>not family acceptance"]
```

- Real family run on 12 December:
  `scripts/check-compaction-ownership.sh
  --workspace /tmp/fam780` exited 0
  over all fourteen `Develop` heads, with the revisions listed in the snapshot.
  The definition scan produced 0 false positives.
- Positive corpus: 11 of 11 real legacy definitions were rejected at a new path,
  as described under Undiscoverable Facts.
- Backend/CLI-only change: no UI surface.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Verify every active family repository uses the latest compatible
  merged/released dependency versions through standard family sync — reviewer:
  missing — reason: the pin table shows v0.30.2 to v0.37.2 against core v0.37.4,
  and JSR pins behind NEAT-AI v7.1.73; pins move by family sync in each consumer
  repository.
- **partial** — enumerate any additional engine, FFI or packaging repos
  discovered in phase 1 and require their green verification before closing —
  evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Default-branch CI, Predict PR #71 identical tree with eleven green workflows)
  — reviewer: partial — reason: the other repositories' green runs are cited by
  example, with no per-repository run list.
- **partial** — Confirm one Rust compaction algorithm implementation, all
  existing tests still pass across native/WASM/TS/downstream, no duplicate
  TS/Ockham implementation or fallback, no unmerged refs, API/serialization
  compatibility — evidence:
  `docs/research/compaction-family-evidence-2026-12-12.md` (entry-point
  dispatch), `scripts/check-compaction-ownership.sh` — reviewer: partial —
  reason: no cross-repository test runs or API/serialisation checks are
  recorded, and two NEAT-AI TypeScript items await an owner ruling.
- **missing** — score non-regression and benchmark speedup on realistic large
  public/synthetic creatures — reviewer: missing — reason: needs an owner-run
  quiet-machine benchmark; Forests PR #173's shared-VM pairs are explicitly not
  acceptance.
- **partial** — Add enforceable ownership/architecture test to prevent
  reintroduction; preserve thin adapters and independent scoring strategy —
  evidence:
  `tests/scripts/compaction_ownership.bats::every live retired symbol is rejected when defined at a new path`,
  `::thin adapters, comments, longer names, Rust and Markdown are allowed` —
  reviewer: partial — reason: matches retired names only, the family scan runs
  by hand, and the independent scoring strategy is not addressed.
- **partial** — Check normal release/deployment paths and document per-stage
  rollback — evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Release paths and per-stage rollback) — reviewer: partial — reason: the
  reviewer found the stage 2/3 consumer assignment contradicted the
  Ockham/Forests tag pins. That is fixed after the review, but stage 3 still
  names only examples and the fix has not been re-reviewed.
- **partial** — Inventory all active family compaction entry points and
  demonstrate they dispatch to the same canonical Rust implementation in
  NEAT-AI-core; no TS, Ockham, Forests or other local implementation/fallback
  survives — evidence: `docs/research/compaction-family-evidence-2026-12-12.md`
  (Active compaction entry-point dispatch) — reviewer: partial — reason: only
  NEAT-AI, Ockham and Forests were surveyed, by reading not running, and two
  NEAT-AI TypeScript items remain unresolved.
- **partial** — Add enforceable architecture/CI guard against reintroducing
  duplicate graph rewrites; document ownership and the procedure for adding
  future rules in core — evidence: `docs/research/compaction-ownership-gate.md`
  — reviewer: partial — reason: CI runs only the self-tests, and the guard
  catches known retired paths and names rather than duplicate rewrites in
  general.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`, so the reviewer was given
`AGENTS.md` as the standards document.

- **clean** — Oracle rules 3 and 4 (review-enforced):
  - the tests run the live script and read the live list through
    `--list-retired-symbols`;
  - every rejection asserts exit 1 and the exact `repo/path:line`;
  - an independent `aggressivePrune` sentinel catches an emptied list.

  Also checked and clean:
  - fail-loud on a `git grep` error;
  - bash 3.2 portability, using POSIX `[[:space:]]`;
  - the docs match the regex and the PASS text;
  - Australian English;
  - the edited expectation (`compaction_ownership.bats:23`) fails against the
    old script.

  The reviewer's optional note that the docs omitted the `.gitignore` exclusion
  was fixed in this diff.

## Test Plan

- Added eight bats tests to `tests/scripts/compaction_ownership.bats`. Each runs
  the real guard on synthetic committed git checkouts:
  - each live symbol is rejected at a new path, with a sentinel;
  - a const arrow definition is rejected;
  - indented async and generator definitions are rejected;
  - a committed definition deleted from the working tree is rejected;
  - look-alikes are allowed;
  - a definition blocker does not hide a missing checkout elsewhere;
  - a retired declaration inside a block comment (committed and untracked) is
    allowed at a new path (review round: false rejection of multi-line
    comments);
  - a real definition after a closed block comment, after a `/* … */` on its
    own line, after a string containing `/*`, and in an untracked file is still
    rejected, while the commented copy in the same file is not reported.
    Replacing `strip_comments` with `cat` turns both new tests red.
- Edited test "complete committed family without retired paths passes only the
  bounded guard":
  - the PASS phrase changed to `retired-definition check passed`, because the
    script's wording now names the new check;
  - the `not family acceptance` assertion is kept;
  - the old script's output does not contain the new phrase, so the test still
    fails without the change.
- `./quality.sh < /dev/null` passed (exit 0) on head `6e8c443` plus the later
  gitignore wording change. That wording change is docs only, and markdownlint
  reports 0 issues for it. The run included all 18 ownership bats tests.
- Not run: `scripts/check-downstream-consumers.sh` (no Rust change), and no
  consumer test suites.
- The entry-point inventory was taken by reading shallow `Develop` clones of
  NEAT-AI `e6f571e`, Ockham `a337e2a` and Forests `1f542e5`; no code was run.
  Two claims were spot-checked by grep. Predict's CI was read through the GitHub
  API. markdownlint reports 0 issues on the edited evidence doc.
