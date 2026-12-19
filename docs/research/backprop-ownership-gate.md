# Backprop ownership check (Issue #1014)

[Issue #995](https://github.com/stSoftwareAU/NEAT-AI-core/issues/995) moved the
per-creature learning primitives into `neat-core`. Its first acceptance
criterion is that no other family repository still defines them.
`scripts/check-backprop-ownership.sh` turns that criterion into a command, in
the same way `scripts/check-compaction-ownership.sh` does for #780
([contract](compaction-ownership-gate.md)).

## Run against the family checkouts

```sh
scripts/check-backprop-ownership.sh --workspace /path/to/family
```

The workspace must hold every checkout that `--list-checkouts` prints. That list
is the compaction guard's inventory without `NEAT-AI-core`, read from
`scripts/check-compaction-ownership.sh --list-checkouts` at run time, so there is
one family inventory. `--list-owned-symbols` prints the names neat-core owns
since #1007:

- `PropagateLayout`, `select_sparse` (`neat-core/src/propagate_layout.rs`);
- `format_g`, `trim_trailing_zeros_and_dot` (`neat-core/src/float_format.rs`);
- `learn_one`, `split_numbers`: test helpers in the propagate layout tests. A
  definition inside `#[cfg(test)] mod tests` counts like any other.

Both list commands print policy only, not verification results.

The check is local and read-only: no network, no writes. It reads every `*.rs`
file in each checkout, skipping any `target/` or `.git/` directory, and prints
one `path:line: name` line per definition, for example
`NEAT-AI-Lamarck/lamarck/src/tags.rs:240: format_g`. A missing checkout prints
`<repo>: missing checkout`, and a file it cannot read prints
`<repo>: cannot scan`. It reports every problem rather than stopping at the
first.

Exit status is `0` when no checkout defines a listed name, `1` when one does or
when a checkout is missing or cannot be scanned, and `2` for a usage or
dependency error: no arguments, `--workspace` that is not a directory, an
unreadable family inventory, or an empty or malformed name list.

## What counts as a definition

A definition is a line that starts, after indentation and any `#[...]`
attributes on the same line, with an item keyword and the exact name:

- optional `pub`, `pub(crate)`, `pub(super)` or `pub(in path)`;
- any of `async`, `const`, `unsafe` and `extern "ABI"`;
- then `fn`, `struct`, `enum`, `type`, `const`, `static` (or `static mut`),
  `trait` or `mod`;
- then the name, followed by a character that cannot continue an identifier, or
  the end of the line.

Comments are removed before the match, with line numbers kept: `//`, `///` and
`//!` line comments, and `/* */` block comments, nested or spanning lines.
String, raw-string and char literals are left as they are, so a `/*` inside
`"src/*.rs"` does not start a comment. Imports (`use neat_core::format_g;`),
re-exports, calls, `impl` blocks and longer names
(`format_g_matches_awk_style_sigfigs`) are not definitions.

## What this does not prove

The check proves only that the listed names are not **defined** outside core. It
does not prove that a trainer calls core's implementation, that a switch-over
left training outputs unchanged, that a pin points at a released core, or that
behaviour, scores or performance are the same. Those need the trainer's own
tests and golden fixtures.

It is a name inventory, not a copy detector. It misses:

- a renamed copy, or a re-implementation under new names;
- a definition split across lines, such as `pub fn` on one line and the name on
  the next;
- a `macro_rules!` that expands to one of the names;
- a definition in a file that is not `*.rs`, or under a directory named
  `target`.

A definition-shaped line inside a multi-line string literal is reported. That
errs towards a false failure, never a false pass. Empty synthetic checkouts pass,
which is how the tests isolate the check's own contract.

## Not wired into `quality.sh` or CI

The live `--workspace` run is not part of `quality.sh` or CI. On `Develop` both
trainers still define all six names, so it would fail until their switch-overs
land in NEAT-AI-Backpropagation and NEAT-AI-Lamarck. Run it by hand when you
record #995 evidence.

On 2026-12-19, against fresh `Develop` clones of the thirteen in-scope
repositories, it exited 1. It printed these twelve hit lines and no other hit or
missing checkout:

```text
NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs:26: PropagateLayout
NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs:191: select_sparse
NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs:669: learn_one
NEAT-AI-Backpropagation/backpropagation/src/propagate_layout.rs:797: split_numbers
NEAT-AI-Backpropagation/backpropagation/src/tags.rs:131: format_g
NEAT-AI-Backpropagation/backpropagation/src/tags.rs:160: trim_trailing_zeros_and_dot
NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs:23: PropagateLayout
NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs:188: select_sparse
NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs:519: learn_one
NEAT-AI-Lamarck/lamarck/src/propagate_layout.rs:641: split_numbers
NEAT-AI-Lamarck/lamarck/src/tags.rs:240: format_g
NEAT-AI-Lamarck/lamarck/src/tags.rs:271: trim_trailing_zeros_and_dot
```

Backpropagation was at `39ff513` and Lamarck at `78dbc0c`. The other eleven
checkouts defined none of the names.

## One matcher for every ownership check

The definition pattern, the comment stripper, the scan and the command-line
driver live once, in `scripts/lib/rust-ownership.sh`:

- `rust_definition_ere NAME...` prints the one definition pattern;
- `strip_rust_comments` blanks comments from stdin;
- `scan_rust_definitions ROOT LABEL NAME...` scans one checkout;
- `scan_retired_paths WORKSPACE REPO PATH...` reports the retired paths one
  checkout still has;
- `rust_ownership_checkouts` prints the in-scope family checkouts;
- `rust_ownership_main NAME... [--retired PATH...] -- ARG...` is the whole CLI.

`check-backprop-ownership.sh` only names its policy, `OWNED_SYMBOLS`, and calls
`rust_ownership_main`. A check for another symbol set does the same with its
own list. A check that also retires whole files, such as the
[cancel and log check](cancel-log-ownership-gate.md) (#1017), passes them after
`--retired` as `<checkout>/<relative path>`. It then prints `path: retired` for
each one still present and offers `--list-retired`. A check without retired
paths, like this one, refuses `--list-retired` as a usage error.

## Tests

```sh
bats tests/scripts/backprop_ownership.bats
```

The suite runs the real check over temporary workspaces. It covers:

- `pub struct PropagateLayout {` and `fn learn_one` inside `mod tests` are
  reported with their lines;
- every listed name is reported in every definition form;
- imports, calls, comments and longer names pass;
- a definition after a comment, string, raw-string or char literal, or after a
  nested block comment closes, is still reported;
- `target/`, `.git/` and non-Rust files are skipped;
- a missing checkout fails and is named, and an unreadable file fails;
- no arguments, or `--workspace` pointing at a non-directory, exit 2;
- `--list-owned-symbols` is the six names, and `--list-checkouts` is the
  compaction inventory minus core.

Its literal pattern cases compile the live `rust_definition_ere`, never a
private copy (AGENTS.md oracle rule 4). An empty or non-identifier name list
exits 2, so an emptied policy cannot pass. The existing `bats tests/scripts` step
in `quality.sh` and in the `Scripts & spelling` CI job runs the suite.
