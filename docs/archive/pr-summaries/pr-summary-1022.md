# PR Summary — Issue #1022

## Summary

Adds `scripts/check-incumbent-scorer-ownership.sh`, a read-only check that
fails while any NEAT-AI family checkout other than core still defines
`creatures_equivalent`, `load_incumbent` (now `neat_core::incumbent`) or
`parse_scorer_output` (now `neat_cli::scorer`). It prints one `path:line: name`
per definition and exits 1 on a hit or a missing checkout, 0 when clean, and 2
on a usage or dependency error.

It is a symbol list and one call into the matcher #1014 added in
`scripts/lib/rust-ownership.sh`. It does not copy the pattern and does not
change the helper.

Closes #1022. Part of #999.

## Spec

### Intent and Rationale

- #999's first acceptance criterion had no command behind it. This gives it
  one, in the same shape as `check-backprop-ownership.sh` for #995.
- The issue requires the definition pattern to stay defined once, so the new
  check is a third named symbol set for the shared helper.

### Essential Design Decisions

- **No retired paths.** The consumers' `incumbent.rs`, `scorer.rs` and
  `fixtures.rs` keep per-repository policy, so their existence is not a hit. A
  suite case pins that: those files holding only local policy pass.
- **No change to the helper.** Names alone need nothing the #1014 helper lacks.
  The branch starts from `Develop`, not from #1017's branch: #1017's
  retired-path support is not used here, so the two PRs merge in either order.
- `--list-owned-symbols` and `--list-checkouts` are the helper's own list
  commands, so this check's contract matches #1014 exactly.

### Undiscoverable Facts

- The issue's step 7 says Forests and Ockham define all three names on
  `Develop` and Rebase defines `parse_scorer_output`. The fresh clones match
  that, line for line, below.

## Evidence

Live run on 2026-12-19 against fresh `Develop` clones of the thirteen in-scope
repositories (Forests `457ffbc`, Ockham `77a035e`, Rebase `bc4b514`). Exit 1,
with these lines and no others:

```text
NEAT-AI-Forests/forests/src/incumbent.rs:135: creatures_equivalent
NEAT-AI-Forests/forests/src/incumbent.rs:168: load_incumbent
NEAT-AI-Forests/forests/src/scorer.rs:309: parse_scorer_output
NEAT-AI-Ockham/ockham/src/incumbent.rs:179: creatures_equivalent
NEAT-AI-Ockham/ockham/src/incumbent.rs:234: load_incumbent
NEAT-AI-Ockham/ockham/src/scorer.rs:272: parse_scorer_output
NEAT-AI-Rebase/rebase/src/scorer.rs:224: parse_scorer_output
FAIL: a family checkout still defines a name NEAT-AI-core owns, or a checkout is missing or unscannable.
```

A loose cross-check (`grep -w` for the names, then for an item keyword before
the name) over the same clones found exactly these seven lines. The other
twelve files that mention the names (Forests `baseline.rs`, `tools.rs`, `lib.rs`,
`run.rs` and `tests/real_scorer.rs`; Ockham `baseline.rs`, `lib.rs`,
`preservation.rs`, `run.rs`, `additivity/bench.rs` and `tests/real_scorer.rs`;
Rebase `examples/cohort_bench.rs`) have no definition-shaped line for the
names, and none was reported.

Mutation evidence, each reverted before commit:

| Mutation | Cases that went red |
|---|---|
| `parse_scorer_output` removed from `OWNED_SYMBOLS` | the `pub(crate) fn parse_scorer_output` case, the three-names case and `--list-owned-symbols` |
| `load_incumbent` removed | the `mod tests` case, the three-names case and `--list-owned-symbols` |
| `creatures_equivalent` removed | the `creatures_equivalent` case, the three-names case and `--list-owned-symbols` |
| `rust_definition_ere` gutted to `.*` | seven cases, including the "pass" cases and the literal pattern case |
| comment stripper replaced by `cat` | the imports, calls and comments case (its multi-line block comment) |

## Acceptance Criteria

- **met**: the check exits 1 and lists every definition of the three names in
  the family checkouts, and exits 0 when there are none. Evidence: the live
  run above, and the suite's pass and fail cases.
- **met**: every case in step 6 passes under `bats tests/scripts`.
- **met**: removing `parse_scorer_output` from the owned-name list makes its
  case fail. Evidence: the mutation table.
- **met**: the output against fresh `Develop` clones of Forests, Ockham and
  Rebase is recorded above, with no false positives.
- **met**: `shellcheck` is clean on the new script. `./quality.sh`: see the PR
  description.

## Test Plan

- Added `tests/scripts/incumbent_scorer_ownership.bats` (11 cases).
- `tests/scripts/backprop_ownership.bats` (18 cases) still passes.
- Not wired: the live `--workspace ..` run stays out of `quality.sh` and CI,
  as the issue requires.
