# PR Summary — Issue #834

## Summary

PR #824 (`bc55410`) already delivered the fix this issue asks for. It renamed
`SquashType::is_threshold` to `SquashType::is_discontinuous`
(`neat-core/src/squash.rs`) and added `StdInverse`, `Exponential`, `LogSigmoid`
and `Tan` to it, alongside `Step` and `Bipolar`. Both `fold_constants`'s
decision guard (`reaches_discontinuous_squash`) and the `Safe` exactness probe
(`has_discontinuous_squash`) read that predicate. The README, module docs and
`squash.rs` doc already describe the widened set.

What #824 left out is the regression test the issue asks for. This PR adds it,
using the issue's own fixture, through both `fold_constants` and `Safe`
compaction. It also adds a refusal check for each of the other jump squashes.
There is no production change. Closes #834.

## Spec

### Intent and Rationale

- The issue asks for a `Safe` regression test on its `StdInverse` fixture that
  asserts the output at x = 0 stays `1e10`. #824 widened the predicate, but its
  only `StdInverse` test covers an IDENTITY relay fold
  (`safe_compaction_does_not_fold_a_relay_into_a_std_inverse_consumer`), not a
  constant folded into the jump neuron.

### Essential Design Decisions

- Tests only. The production predicate already lists every squash the issue
  names, and `Tan` too, so changing it again would duplicate #824.
- The output assertions are bit-exact (`1e10`). An f32 tolerance would not tell
  `+1e10` from a value that has drifted.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@721071563081 — since
  2026-11-30T06:51:50Z (issue opened) — 1 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **partially
  superseded**. `bc5541095177` (#824) delivered the predicate widening and the
  rename. This PR adds the remaining regression test. I checked the files the
  record could not check (`compact_constant_fold.rs`, `squash_profile.rs`) by
  reading the #824 commit through `gh api`. The commit changes
  `compact_constant_fold.rs` to use the widened predicate. `squash_profile.rs`
  needs no change, because the issue only says its ranges do not clamp the jump
  away.

## Evidence

Backend-only test change; no UI files.

```mermaid
flowchart LR
    C["c: constant -0.1"] -->|"3.0"| H["h: StdInverse, bias 0.3<br/>f32 pre-activation = 0 → +1e10"]
    H -->|"1.0"| O["output-0: IDENTITY"]
    I["input-0"] -->|"1.0"| O
    G{"is_discontinuous(StdInverse)?"} -->|"yes (since #824)"| R["fold of c into h refused<br/>output at x = 0 stays 1e10"]
```

## Test Plan

New tests (no existing test edited or removed):

- `neat-core/tests/compact_constant_fold.rs::a_constant_into_a_std_inverse_neuron_keeps_it_on_the_positive_side_of_zero`
  runs the issue fixture through `fold_constants`. The output at x = 0 is
  exactly `1e10` before and after the fold, and the output at x = 1 matches the
  original.
- `neat-core/tests/compact_constant_fold.rs::a_fold_into_every_discontinuous_squash_neuron_that_reads_an_input_is_refused`
  covers `StdInverse`, `Exponential`, `LogSigmoid` and `TAN`. In each case the
  `const-c -> s` edge into an input-reading jump neuron survives the fold. The
  IDENTITY control, where the same shape does fold, is the existing
  `a_fold_into_a_step_neuron_that_reads_an_input_is_refused`.
- `neat-core/tests/compact_creature.rs::safe_compaction_keeps_a_std_inverse_neuron_fed_by_a_constant_at_its_jump`
  runs the issue fixture through `Safe` compaction. The original and the
  compacted creature both give `[1e10]` at x = 0.

Red check: the fix is already on the base branch, so these tests pass there. To
show they can fail, I temporarily narrowed `is_discontinuous` back to its
pre-#824 membership (`Step | Bipolar`), then reverted it. Under that change:

- the `fold_constants` fixture test failed with
  `left: -10000000000.0, right: 10000000000.0`;
- the parametrised refusal test failed on its first case with
  `StdInverse: the const-c -> s edge must survive`;
- the `Safe` test failed with `left: [-10000000000.0], right: [10000000000.0]`.

The parametrised test stops at its first failing case, so only the `StdInverse`
case was observed red. The `Exponential`, `LogSigmoid` and `TAN` cases go
through the same predicate, but I did not observe them failing.

Results on the final head:

- `cargo test -p neat-core --test compact_constant_fold --test compact_creature`:
  passed (20 and 57 tests).
- `./quality.sh < /dev/null`: passed (`✅ All quality checks passed!`).

Not checked: no wasm build, since no production or wasm code changed. Remaining
risk: none beyond the unobserved red runs for the three non-`StdInverse` cases
above.
