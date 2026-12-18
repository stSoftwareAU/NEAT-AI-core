# PR Summary — Issue #1011

## Summary

Tidies the propagate layout code that #995 moved into `neat-core`:

- `PropagateLayout::from_creature` now builds input UUIDs with
  `creature::input_wire_uuid`, which owns that spelling.
- The dead `let _ = i;` binding is gone.
- The `LearningSignal::merge` doc now says what the code does: a shape mismatch
  is refused with `Err` before anything merges.
- `neat-core/tests/creature_width_allocations.rs` now measures what
  `from_creature` allocates when it refuses an impossible width.

Closes #1011.

## Spec

### Intent and Rationale

- `from_creature` repeated the `input-{i}` UUID spelling that `input_wire_uuid`
  already owns. Calling the helper leaves one owner of that spelling; the keys
  are byte-identical.
- The `merge` doc said "merging stops at the shorter side", but the length check
  returns `Err` before either merge loop runs.
- `from_creature`'s doc says refusing an impossible width costs O(1), but no
  allocation oracle measured it. The new test uses the file's existing
  `assert_width_is_not_walked` comparison: the cost must stay within the budget
  and must not grow when the declared width is quadrupled.

### Essential Design Decisions

- The new refusal test matches the `TooManyNodes` wording "exceeding the
  maximum". Any other `Err`, or an `Ok`, panics with what came back, so the test
  cannot pass for the wrong reason.
- The control test `propagate_layout_builds_at_a_supported_width` shows that the
  same fixture at width 1 is accepted.

### Undiscoverable Facts

- Worker revalidation record:
  `Intent revalidation: review — reviewed Develop@d21304aadbc5 — since 2026-12-16T22:42:15Z (issue opened) — 1 overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE: …`.
  Classification: **actionable**. The one listed commit, df832d14 (#1018), only
  added the mean-ablation tests to
  `neat-core/tests/creature_width_allocations.rs`. The INCOMPLETE item was the
  bare file name, which resolves to that same file under `neat-core/tests/`.
- Red run, observed in this run: with `validate_creature_width` moved behind the
  input loops, the new test failed with
  `PropagateLayout::from_creature allocated 174412290 B against a declared input of 1000000 (budget 2097152 B, ceiling 65536); the declared width is being walked before it is bounded`.
  The check was then restored to the first line.

## Evidence

This is a backend change with no UI. The new tests and the red run above are the
evidence.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `from_creature` uses `input_wire_uuid`. — evidence:
  `neat-core/src/propagate_layout.rs`
  (`uuid_to_prop.insert(input_wire_uuid(i), i)`); existing `propagate_layout`
  unit tests pass — reviewer: met
- **met** — The `merge` doc matches its behaviour. — evidence:
  `neat-core/src/backprop_signal.rs` `LearningSignal::merge` doc;
  `merging_a_differently_shaped_signal_fails_loudly` — reviewer: met
- **met** — `creature_width_allocations.rs` fails if `from_creature`'s width
  check moves behind the input walk. — evidence:
  `neat-core/tests/creature_width_allocations.rs::propagate_layout_refuses_an_oversized_declared_input_without_paying_for_it`,
  observed red with the check moved and green with it restored — reviewer: met
- **met** — `for i in 0..input_count { let _ = i; … }` — drop the dead binding.
  — evidence: `neat-core/src/propagate_layout.rs` (`for _ in 0..input_count`) —
  reviewer: met

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — Checked by the Standards reviewer and found compliant:
  - "what not how" tests: the new tests assert the returned error, the allocated
    cost through the public entry point, and `input_count`;
  - oracle rules 1 and 3: an independent counting allocator and derived budgets,
    with no vacuous pass;
  - the one width check (Issues #550/#622): unchanged and still first in
    `from_creature`;
  - the public API is unchanged, and `input_wire_uuid` stays `pub(crate)`;
  - no unsafe or wasm code is touched;
  - the `merge` doc matches the code.
- **clean** — Notes:
  - This repository has no `CODING-STANDARDS.md`, so the review was against
    `AGENTS.md`. The fleet standard was not reachable from the reviewer's
    sandbox.
  - The reviewer's optional AGENTS.md note was acted on: the width section now
    names the new allocation oracle for the propagate layout.

## Test Plan

- Added
  `neat-core/tests/creature_width_allocations.rs::propagate_layout_refuses_an_oversized_declared_input_without_paying_for_it`.
  It was observed red with the width check moved behind the input walk, then
  passed once the check was back in first position.
- Added
  `neat-core/tests/creature_width_allocations.rs::propagate_layout_builds_at_a_supported_width`,
  a positive control.
- No existing test was edited.
- `cargo test -p neat-core --test creature_width_allocations`: 10 passed.
- `cargo test -p neat-core --lib propagate_layout`: 16 passed.
- `cargo test -p neat-core --lib backprop_signal`: passed.
- `cargo clippy -p neat-core --all-targets -- -D warnings`: clean.
- `./quality.sh < /dev/null` on bff6892: "All quality checks passed!". The
  follow-up commit changes only AGENTS.md and this summary, and markdownlint
  passed on AGENTS.md (0 issues).

Not done or checked: `neat-core/src/compact_zero_weight.rs` and
`neat-core/src/compact_observed_constants.rs` still spell `input-{…}` inline.
The issue names only `from_creature`, so they are left alone.
