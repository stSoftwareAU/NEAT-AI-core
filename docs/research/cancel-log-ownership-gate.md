# Cancel and log ownership check (Issue #1017)

[Issue #998](https://github.com/stSoftwareAU/NEAT-AI-core/issues/998) moved the
Ctrl-C/SIGTERM cancel handling and the stderr run logger into `neat-cli` (#1012,
released in `v0.46.3`). Its first acceptance criterion is that no other family
repository still defines the cancel names or keeps its own `cancel.rs` and
`log.rs`. `scripts/check-cancel-log-ownership.sh` turns that criterion into a
command. It uses the same matcher, scope and command-line contract as the
[backprop ownership check](backprop-ownership-gate.md), and adds retired paths.

## Run against the family checkouts

```sh
scripts/check-cancel-log-ownership.sh --workspace /path/to/family
```

The workspace must hold every checkout that `--list-checkouts` prints: the
compaction guard's inventory without `NEAT-AI-core`.

`--list-owned-symbols` prints the names `neat_cli::cancel` owns:
`install_cancel_signals`, `CancelToken` and `FORCE_QUIT_EXIT_CODE`. A definition
inside `#[cfg(test)] mod tests` counts like any other.

`--list-retired` prints the trainer files `neat-cli` replaced:

- `NEAT-AI-Forests/forests/src/cancel.rs`, `NEAT-AI-Forests/forests/src/log.rs`;
- `NEAT-AI-Ockham/ockham/src/cancel.rs`, `NEAT-AI-Ockham/ockham/src/log.rs`;
- `NEAT-AI-Lamarck/lamarck/src/cancel.rs`, `NEAT-AI-Lamarck/lamarck/src/log.rs`.

A retired path that still exists is a hit, whatever it holds: a file, a
directory or a symbolic link, even a dangling one. Only the listed path counts,
so a `cancel.rs` elsewhere (in NEAT-AI-Rebase, or under `tests/`) is not one.
The list commands print policy only, not verification results.

The check is local and read-only: no network, no writes. For each checkout it
prints one `path: retired` line per retired path present, then one
`path:line: name` line per definition. A retired `cancel.rs` that still defines
the names prints both. A missing checkout prints `<repo>: missing checkout`, and
a file it cannot read prints `<repo>: cannot scan`.

Exit status is `0` when no checkout defines a listed name or keeps a retired
path, `1` when one does or when a checkout is missing or cannot be scanned, and
`2` for a usage or dependency error. A malformed retired path is a dependency
error: one that does not start with an in-scope checkout, or has an empty, `.`
or `..` segment.

What counts as a definition, and what the check cannot prove, are the same as
for the backprop check: [what counts](backprop-ownership-gate.md#what-counts-as-a-definition)
and [what it does not prove](backprop-ownership-gate.md#what-this-does-not-prove).
Here too it does not prove that a trainer calls `neat-cli`, or that its
cancellation behaves the same.

## Not wired into `quality.sh` or CI

The live `--workspace` run is not part of `quality.sh` or CI. On `Develop` all
three trainers still carry both files and all three names, so it would fail
until their cut-overs land in NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Lamarck. Run it by hand when you record #998 evidence.

On 2026-12-19, against fresh `Develop` clones of the thirteen in-scope
repositories, it exited 1. It printed these fifteen lines and no other hit or
missing checkout:

```text
NEAT-AI-Forests/forests/src/cancel.rs: retired
NEAT-AI-Forests/forests/src/log.rs: retired
NEAT-AI-Forests/forests/src/cancel.rs:12: CancelToken
NEAT-AI-Forests/forests/src/cancel.rs:40: FORCE_QUIT_EXIT_CODE
NEAT-AI-Forests/forests/src/cancel.rs:45: install_cancel_signals
NEAT-AI-Lamarck/lamarck/src/cancel.rs: retired
NEAT-AI-Lamarck/lamarck/src/log.rs: retired
NEAT-AI-Lamarck/lamarck/src/cancel.rs:16: CancelToken
NEAT-AI-Lamarck/lamarck/src/cancel.rs:46: FORCE_QUIT_EXIT_CODE
NEAT-AI-Lamarck/lamarck/src/cancel.rs:60: install_cancel_signals
NEAT-AI-Ockham/ockham/src/cancel.rs: retired
NEAT-AI-Ockham/ockham/src/log.rs: retired
NEAT-AI-Ockham/ockham/src/cancel.rs:12: CancelToken
NEAT-AI-Ockham/ockham/src/cancel.rs:40: FORCE_QUIT_EXIT_CODE
NEAT-AI-Ockham/ockham/src/cancel.rs:45: install_cancel_signals
```

Forests was at `457ffbc`, Ockham at `77a035e` and Lamarck at `33205fb`. The other
ten checkouts defined none of the names and had none of the files.

## Tests

```sh
bats tests/scripts/cancel_log_ownership.bats
```

The suite runs the real check over temporary workspaces. It covers:

- `pub fn install_cancel_signals(t: &CancelToken) -> Result<(), String> {`,
  `pub struct CancelToken {` and a `FORCE_QUIT_EXIT_CODE` const inside
  `mod tests` are reported with their lines;
- `forests/src/log.rs`, each of the six retired paths on its own, and a
  dangling symbolic link at a retired path are reported;
- a retired `cancel.rs` reports the file and each definition, in that order;
- a `cancel.rs` or `log.rs` at an unlisted path passes;
- `pub use neat_cli::{cancel, log};`, the call
  `cancel::install_cancel_signals(&t)`, a `// fn install_cancel_signals` comment,
  a definition inside a multi-line block comment and longer names pass;
- a missing checkout fails and is named;
- no arguments, or `--workspace` pointing at a non-directory, exit 2;
- each `--list-*` output equals the policy;
- a malformed retired-path policy exits 2, and a check without retired paths
  refuses `--list-retired`.

The cases compile the live pattern through `scripts/lib/rust-ownership.sh`
(AGENTS.md oracle rule 4). The `bats tests/scripts` step in `quality.sh` and in
the `Scripts & spelling` CI job runs the suite.
