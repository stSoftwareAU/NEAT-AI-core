# PR Summary — Issue #945

## Summary

This PR tidies the tests and doctests the HYPOT variant removal (#832) left
behind:

- In `neat-core/tests/prune_cleanup.rs`, the fold sweep's expected count is
  now derived instead of `(38 - 3) * 7`. It is the number of live squash codes
  times `BIASES.len()`, with the derivation written beside the assertion.
- In `neat-core/src/squash.rs`, each retired variant's `compile_fail` doctest
  has its own passing companion, naming a different surviving aggregate:
  `Minimum`/32 beside `Hypotenuse`, `Maximum`/33 beside `HypotenuseV2`, and
  `If`/34 beside `Mean`.
- Each `compile_fail` half now has the same lines as its companion, apart from
  the variant and the asserted code. The dead `#![allow(deprecated)]` lines are
  gone.

The stale "seventh aggregate" comment and the "Deprecated" `Mean` doc had
already been removed by #981 and #982. Closes #945.

## Spec

### Intent and Rationale

- AGENTS.md oracle rule 3 says to derive expected values rather than write bare
  literals. The count must also come from a different route than the sweep it
  checks (rule 1). `live_codes` counts the codes whose
  `SquashType::from(code) as u8 == code`, so it shares neither the sweep's
  `0u8..=37` range nor its `is_retired_squash_code` skip.

### Essential Design Decisions

- The sweep loop is unchanged. If it is narrowed, skips another live code or
  stops skipping a retired one, the count assertion fails. A new variant past
  code 37 that has a `From<u8>` arm also fails it until the sweep reaches that
  code.
- `Mean` is now retired (code 37, #982). Its gate therefore follows the same
  pattern as the two HYPOT gates and gets the `If` companion. The issue's
  suggestion of "`Mean` beside `Hypotenuse`" predates that retirement.
- I removed the `#![allow(deprecated)]` line from all three `compile_fail`
  halves, including `Mean`'s, not only the two the issue names. All three name a
  variant that no longer exists, so none of them can trigger the lint.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@42daedd7b19a — since
  2026-12-12T03:49:22Z (issue opened) — 6 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **partially
  superseded**. The record did not check the two bare file names, so I checked
  them at `neat-core/tests/prune_cleanup.rs` and `neat-core/src/squash.rs`. The
  commit patches I read show that:
  - #981 (`4dff574`) changed "A seventh aggregate" to "A new aggregate" in
    `neat-core/tests/compact_remove_neuron.rs`, and changed the sweep literal to
    `(38 - 3) * 7`;
  - #982 (`2a62273`) deleted the `Mean` variant, along with its "Deprecated:"
    doc.

  The other listed commits (#988, #979, #966, #954) do not touch these sites in
  a way that conflicts with the issue.
- The `spec-reviewer` and `standards-reviewer` agents both failed with
  `HTTP 429 … You've reached your Fable limit`. I gave the same briefs to
  general-purpose reviewers on another model, and the verdicts below are
  theirs.

## Evidence

This change touches tests and doctests only, with no change to production
behaviour.

- **Sweep mutation:** I added `|| code == 5` to the sweep's skip condition, and
  the test failed with `left: 238, right: 245`: 34 swept codes × 7 biases
  against 35 live codes × 7 biases. With the mutation reverted, the test passes.
- **Doctest mutation:** I changed one `compile_fail` half to `Minimum`/32, and
  it failed with "Test compiled successfully, but it's marked `compile_fail`".
  With the mutation reverted, all six doctests pass.
- `./quality.sh < /dev/null` exited 0 on head `2df2739`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — The `prune_cleanup.rs` sweep count is derived, not literal, and a
  mutation that drops a squash from the sweep turns it red. — evidence:
  `neat-core/tests/prune_cleanup.rs::a_fold_reproduces_the_forward_pass_for_every_squash`
  (`live_codes * BIASES.len()`); the `|| code == 5` mutation failed 238 vs 245 —
  reviewer: met
- **met** — No stale aggregate count, dead `allow` or "Deprecated" `Mean` doc
  remains at the sites above. — evidence: the `compile_fail` halves in
  `neat-core/src/squash.rs` no longer carry `#![allow(deprecated)]`;
  `neat-core/tests/compact_remove_neuron.rs` already says "A new aggregate"
  (#981, `4dff574`); the `Mean` variant and its doc are gone (#982, `2a62273`) —
  reviewer: met
- **met** — Both `compile_fail` doctests still fail to compile because the
  variant is missing, and their passing companions still pass. — evidence:
  `cargo test -p neat-core --doc squash::SquashType` (3 companions plus the
  `is_aggregate` doctest pass, and 3 `compile_fail` doctests pass); the
  `Minimum` mutation compiled and failed the gate — reviewer: met
- **met** — `./quality.sh` exits 0. — evidence: exit 0 on head `2df2739` —
  reviewer: missing — reason: the reviewer did not run the gate and gave no
  verdict ("cannot be fully judged (not run)"); I ran it on head and it passed

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — The repository has no `CODING-STANDARDS.md`, so the reviewer used
  `AGENTS.md` and found no violations. It checked:
  - "What" not "how" tests.
  - Oracle rule 1: the expected count is independent of the sweep.
  - Oracle rule 3: the value is derived, and the derivation sits beside it.
  - Oracle rule 5 and the doctest-pair gate pattern.
  - Australian English in the added comments.
  - The changed expectation still goes red: it fails on a narrowed sweep, an
    extra skip, a missed retired skip, or a dropped `From<u8>` arm.

  Its two wording notes are both fixed in this diff (`2df2739`):
  - The doc no longer calls each pair "otherwise identical". It now says the
    halves differ only in the variant named and the code asserted.
  - The sweep comment now says a new variant needs its `From<u8>` arm.

## Test Plan

- **Edited**
  `neat-core/tests/prune_cleanup.rs::a_fold_reproduces_the_forward_pass_for_every_squash`.
  - **Changed:** the count's expected value moves from the literal
    `(38 - 3) * 7` to `live_codes * BIASES.len()`. Both evaluate to 245 today.
  - **Unchanged:** the per-squash behaviour assertions, `assert_same_function`
    and the `"constant"` neuron-type check.
- **Edited** the `SquashType` doctests in `neat-core/src/squash.rs`.
  - **Changed:** the three byte-identical `If` companions are now `Minimum`,
    `Maximum` and `If`, and each `compile_fail` half gains the matching
    `assert_eq!` line.
  - **Still protected:** each removed variant is still refused at compile time.
- **Results on head:**
  - `cargo test -p neat-core --test prune_cleanup a_fold_reproduces`: 1 passed.
  - `cargo test -p neat-core --doc squash::SquashType`: 7 passed (4 passing
    doctests and 3 `compile_fail` doctests).
  - `./quality.sh`: exit 0.

## Not checked

- I did not build for WASM. The diff touches no wasm-gated code.
- The `compile_fail` fences are not pinned to an error code such as `E0599`. The
  passing companion is what shows the failure comes from the missing variant.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
