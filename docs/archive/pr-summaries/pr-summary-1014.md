# PR Summary — Issue #1014

## Summary

Adds `scripts/check-backprop-ownership.sh`, a read-only check that fails while
any NEAT-AI family checkout other than core still defines a name #995 moved into
`neat-core`: `PropagateLayout`, `select_sparse`, `learn_one`, `split_numbers`,
`format_g` and `trim_trailing_zeros_and_dot`. It prints one `path:line: name`
per definition and exits 1 on a hit or a missing checkout, 0 when clean, and 2
on a usage or dependency error.

The definition pattern, the comment stripper, the scan and the CLI live once in
`scripts/lib/rust-ownership.sh`. The check script only names its symbol list.
The follow-up checks #1017 and #1022 call the same helper with their own lists
instead of copying the regex.

Closes #1014. Part of #995.

## Spec

### Intent and Rationale

- #995's first acceptance criterion ("no other family repository defines
  these names") had no command behind it. This gives it one, shaped like
  `check-compaction-ownership.sh` for #780.
- #1017 and #1022 both say the matcher must be defined exactly once, so it is
  a sourced helper from the start rather than a pattern inside one script.

### Essential Design Decisions

- **Shared helper, not a generalised script.** `rust_ownership_main NAME... --
  ARG...` is the whole CLI, so a new check is a symbol list and one call.
  Retired-path support (#1017) is not added here; it belongs in the same helper
  when that issue lands.
- **One inventory.** The checkout list is read at run time from
  `check-compaction-ownership.sh --list-checkouts`, minus `NEAT-AI-core`, so the
  family list is not copied.
- **Comments are stripped, literals are kept.** A small awk lexer blanks `//`
  and nested `/* */` comments and keeps line numbers. It tracks string,
  raw-string and char literals only so that a `/*` inside one does not start a
  comment. Literal text is kept, so a definition-shaped line inside a multi-line
  string is reported. That can give a false failure, never a false pass.
- **A whole-word prefilter.** `grep -r -l -w` nominates files that mention a
  name at all. It does not prefilter with the definition pattern, so
  `/* note */ pub fn format_g(` is still found after stripping.
- **Fail loud.** An empty or non-identifier symbol list exits 2. An unreadable
  file makes the run fail (exit 1, `<repo>: cannot scan`).
- The pattern also accepts same-line `#[...]` attributes, `pub(in path)`,
  `extern "ABI"` and `static mut`, beyond the issue's list. None of these can
  match an import, call or comment.

### Undiscoverable Facts

- `bats` and `shellcheck` are not installed in the environment this was built
  in, and nothing was installed. CI's `Scripts & spelling` job runs both. The
  suite was run locally through a small bats-compatible runner (`@test` blocks
  as functions, `run`, `skip`, `set -eE`), not through bats itself.
- The stripper was run over all 1,696 `*.rs` files in the thirteen fresh
  clones. Every file kept its line count, and no line of the form
  `fn name` was hidden by it.

## Evidence

Live run on 2026-12-19 against fresh `Develop` clones of the thirteen in-scope
repositories (Backpropagation `39ff513`, Lamarck `78dbc0c`). Exit 1, with these
hits and no others:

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

A loose cross-check (`grep -w` for the names, then for an item keyword before
the name) over the same clones found exactly these twelve lines. The other
files that mention the names (Backpropagation `lib.rs`; Lamarck `lib.rs`,
`analysis.rs`, `memo.rs`) hold imports and calls only, and none was reported.

Mutation evidence, each reverted before commit:

| Mutation | Cases that went red |
|---|---|
| `learn_one` removed from `OWNED_SYMBOLS` | the `mod tests` case, the `--list-owned-symbols` case and two edge cases. By hand, the guard exits 0 on the `mod tests` workspace |
| `rust_definition_ere` gutted to `.*` | seven cases, including look-alikes and the literal "ignores" check |
| comment stripper replaced by `cat` | look-alikes, the comment/string/char case and the nested-comment case |
| nested-comment depth dropped | look-alikes, the comment/string/char case and the nested-comment case |
| string, raw-string or char literal handling dropped (each alone) | the comment/string/char edge case |
| `--exclude-dir=target` dropped | the `target`/`.git` case |
| a missing checkout not counted | the missing-checkout case |

## Acceptance Criteria

- **met**: `--workspace DIR` exits 1 and lists every definition of the six
  names, and exits 0 when there are none. Evidence: the live run above, and
  the suite's pass and fail cases.
- **met (CI to confirm)**: `tests/scripts/backprop_ownership.bats` covers every
  case in step 2. It passed locally through the bats-compatible runner. CI
  runs real bats.
- **met**: removing `learn_one` makes the `mod tests` case fail. Evidence: the
  mutation table.
- **met**: the output against fresh `Develop` clones of Backpropagation and
  Lamarck is recorded above, with no false positives.
- **CI to confirm**: `./quality.sh` and `shellcheck`. Neither could be run
  here. `bash -n` passes on both new scripts.

## Test Plan

- Added `tests/scripts/backprop_ownership.bats` (18 cases; the unreadable-file
  case skips as root). That case's path was checked by hand as `nobody`: exit
  1, `NEAT-AI-Ockham: cannot scan`.
- By hand: no arguments, `--workspace` on a file, on a missing path and with an
  extra argument all exit 2. `--help` exits 0. A workspace reached through a
  symlink, with spaces in its path and file names, reports the right
  `path:line: name`.
- Not wired: the live `--workspace ..` run stays out of `quality.sh` and CI,
  as the issue requires.
