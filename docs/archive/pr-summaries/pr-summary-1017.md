# PR Summary — Issue #1017

## Summary

Adds `scripts/check-cancel-log-ownership.sh`, a read-only check that fails while
any NEAT-AI family checkout other than core still defines a name
`neat_cli::cancel` owns (`install_cancel_signals`, `CancelToken`,
`FORCE_QUIT_EXIT_CODE`) or still has one of the six trainer files `neat-cli`
replaced (`cancel.rs` and `log.rs` in Forests, Ockham and Lamarck). It prints
one `path:line: name` per definition and one `path: retired` per retired file,
and exits 1 on a hit or a missing checkout, 0 when clean, and 2 on a usage or
dependency error.

It reuses the one matcher #1014 added in `scripts/lib/rust-ownership.sh`. The
helper gains retired-path support, which the #1014 check and #1022 do not use.

Closes #1017. Part of #998.

## Spec

### Intent and Rationale

- #998's first acceptance criterion had no command behind it. This gives it
  one, in the same shape as `check-backprop-ownership.sh` for #995.
- The issue requires the definition pattern to stay defined once, so the new
  script is a policy list and one call, and the retired-path half lives in the
  shared helper.

### Essential Design Decisions

- **Retired paths are an optional second policy list.**
  `rust_ownership_main NAME... [--retired PATH...] -- ARG...`. `--retired`
  cannot be an owned name (names must be Rust identifiers), so the existing
  `NAME... -- ARG...` call in `check-backprop-ownership.sh` is unchanged.
- **A retired path is `<checkout>/<relative path>`.** That is the path the
  check prints, so the output reads like the definition lines. The helper
  refuses an entry that names a checkout outside the scope, or has an empty,
  `.` or `..` segment (exit 2), so a typo cannot pass by pointing at a file that
  never exists.
- **Existence is the hit.** A file, a directory or a symbolic link (dangling
  included) at a listed path fails the check, whatever it holds. A retired
  `cancel.rs` is reported as retired and for each definition it holds.
- **`--list-retired` only where there is a policy.** A check without retired
  paths refuses it as a usage error, and its usage line does not offer it.
- The `PASS` and `FAIL` lines name retired paths only when the check has
  them, so the #1014 check's output is unchanged.
- `--list-checkouts` is now printed from the list the helper reads once per
  run, with its trailing newline kept.

### Undiscoverable Facts

- The issue's step 3 lists the files by trainer-relative path
  (`forests/src/cancel.rs`). In the three fresh clones they sit at exactly those
  paths under each checkout, and no other `cancel.rs` or `log.rs` exists in any
  of the thirteen in-scope checkouts outside `target/`.

## Evidence

Live run on 2026-12-19 against fresh `Develop` clones of the thirteen in-scope
repositories (Forests `457ffbc`, Ockham `77a035e`, Lamarck `33205fb`). Exit 1,
with these lines and no others:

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
FAIL: a family checkout still defines a name NEAT-AI-core owns or keeps a retired path, or a checkout is missing or unscannable.
```

A loose cross-check (`grep -w` for the names, then for an item keyword before
the name) over the same clones found exactly these nine definition lines. The
other files that mention the names (each trainer's `lib.rs` and `run.rs`;
Forests' and Lamarck's `main.rs`; Lamarck `failed_cache/filter.rs`; Ockham `scan.rs` and
`examples/scan_cascade_bench.rs`; Forests `compare.rs`,
`examples/cohort_ranking_bench.rs` and `tests/real_scorer.rs`) hold imports and
calls only, and none was reported.

Mutation evidence, each reverted before commit:

| Mutation | Cases that went red |
|---|---|
| `install_cancel_signals` removed from `OWNED_SYMBOLS` | the `install_cancel_signals` definition case, the retired `cancel.rs` case and `--list-owned-symbols` |
| `NEAT-AI-Lamarck/lamarck/src/log.rs` removed from `RETIRED_PATHS` | every-retired-path, the missing-checkout case and `--list-retired` |
| the retired-path scan not called | `forests/src/log.rs`, every-retired-path, the retired `cancel.rs` case, the dangling link and the missing-checkout case |
| the `-L` test dropped | the dangling link |
| the `<checkout>/` prefix filter dropped (each path reported once per checkout) | `forests/src/log.rs`, every-retired-path, the retired `cancel.rs` case and the dangling link |
| the retired-path policy check dropped | the malformed-policy case |
| comment stripper replaced by `cat` | the imports, calls and comments case (its multi-line block comment) |

## Acceptance Criteria

- **met**: `--workspace DIR` exits 1 and lists every definition of the three
  names and every retired file present, and exits 0 when there are none.
  Evidence: the live run above, and the suite's pass and fail cases.
- **met**: every case in step 6 passes under `bats tests/scripts`.
- **met**: removing `install_cancel_signals` from the symbol list makes the
  definition case fail. Evidence: the mutation table.
- **met**: the output against fresh `Develop` clones of Forests, Ockham and
  Lamarck is recorded above, with no false positives.
- **met**: `shellcheck` is clean on the changed scripts. `./quality.sh`: see
  the PR description.

## Test Plan

- Added `tests/scripts/cancel_log_ownership.bats` (20 cases).
- `tests/scripts/backprop_ownership.bats` (18 cases) passes unchanged over the
  changed helper.
- By hand: `--help` lists `--list-retired` for this check and not for the
  backprop check.
- Not wired: the live `--workspace ..` run stays out of `quality.sh` and CI,
  as the issue requires.
