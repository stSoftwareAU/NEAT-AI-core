# Incumbent and scorer ownership check (Issue #1022)

[Issue #999](https://github.com/stSoftwareAU/NEAT-AI-core/issues/999) moved
incumbent loading into `neat_core::incumbent` and the external-scorer output
parsing into `neat_cli::scorer` (#1019, released in `v0.46.6`). Its first
acceptance criterion is that no other family repository still defines
`creatures_equivalent`, `load_incumbent` or `parse_scorer_output`.
`scripts/check-incumbent-scorer-ownership.sh` turns that criterion into a
command. It uses the same matcher, scope and command-line contract as the
[backprop ownership check](backprop-ownership-gate.md).

## Run against the family checkouts

```sh
scripts/check-incumbent-scorer-ownership.sh --workspace /path/to/family
```

The workspace must hold every checkout that `--list-checkouts` prints: the
compaction guard's inventory without `NEAT-AI-core`. `--list-owned-symbols`
prints the three names:

- `creatures_equivalent`, `load_incumbent` (`neat-core/src/incumbent.rs`);
- `parse_scorer_output` (`neat-cli/src/scorer.rs`).

A definition inside `#[cfg(test)] mod tests` counts like any other. Both list
commands print policy only, not verification results.

There are no retired paths. Forests' and Ockham's `incumbent.rs`, the
trainers' `scorer.rs` and the `fixtures.rs` files in Ockham and Rebase stay,
because they hold each repository's own policy: Ockham's forward-only check and
frozen guards, Forests' trailing-output rule, reserved scorer flags and cohort
handling, and Rebase's judge. A file at one of those paths is not a hit; only a
definition of a listed name in it is.

The check is local and read-only: no network, no writes. It prints one
`path:line: name` line per definition, `<repo>: missing checkout` for a missing
checkout and `<repo>: cannot scan` for a file it cannot read. Exit status is `0`
when no checkout defines a listed name, `1` when one does or when a checkout is
missing or cannot be scanned, and `2` for a usage or dependency error.

What counts as a definition, and what the check cannot prove, are the same as
for the backprop check: [what counts](backprop-ownership-gate.md#what-counts-as-a-definition)
and [what it does not prove](backprop-ownership-gate.md#what-this-does-not-prove).
Here too it does not prove that a consumer calls core's loader or `neat-cli`'s
parser, or that its policy on top still behaves the same.

## Not wired into `quality.sh` or CI

The live `--workspace` run is not part of `quality.sh` or CI. On `Develop`
Forests and Ockham still define all three names and Rebase still defines
`parse_scorer_output`, so it would fail until their cut-overs land in
NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase. Run it by hand when you
record #999 evidence.

On 2026-12-19, against fresh `Develop` clones of the thirteen in-scope
repositories, it exited 1. It printed these seven hit lines and no other hit or
missing checkout:

```text
NEAT-AI-Forests/forests/src/incumbent.rs:135: creatures_equivalent
NEAT-AI-Forests/forests/src/incumbent.rs:168: load_incumbent
NEAT-AI-Forests/forests/src/scorer.rs:309: parse_scorer_output
NEAT-AI-Ockham/ockham/src/incumbent.rs:179: creatures_equivalent
NEAT-AI-Ockham/ockham/src/incumbent.rs:234: load_incumbent
NEAT-AI-Ockham/ockham/src/scorer.rs:272: parse_scorer_output
NEAT-AI-Rebase/rebase/src/scorer.rs:224: parse_scorer_output
```

Forests was at `457ffbc`, Ockham at `77a035e` and Rebase at `bc4b514`. The other
ten checkouts defined none of the names.

## Tests

```sh
bats tests/scripts/incumbent_scorer_ownership.bats
```

The suite runs the real check over temporary workspaces. It covers:

- `pub fn creatures_equivalent(a: &CreatureExport`,
  `pub(crate) fn parse_scorer_output(stdout: &str)` and an indented
  `fn load_incumbent(path: &Path)` inside `mod tests` are reported with their
  lines;
- the three names across two checkouts are reported in path and line order;
- imports, calls (`load_incumbent(&p)`), a `// fn parse_scorer_output` comment,
  a definition inside a multi-line block comment and
  `fn load_incumbent_refuses_a_malformed_creature()` pass;
- `incumbent.rs`, `scorer.rs` and `fixtures.rs` holding only local policy pass;
- a missing checkout fails and is named;
- no arguments, or `--workspace` pointing at a non-directory, exit 2;
- `--list-owned-symbols` is the three names, and `--list-checkouts` is the
  compaction inventory minus core.

The cases compile the live pattern through `scripts/lib/rust-ownership.sh`
(AGENTS.md oracle rule 4). The `bats tests/scripts` step in `quality.sh` and in
the `Scripts & spelling` CI job runs the suite.
