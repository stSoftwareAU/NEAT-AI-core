# PR Summary — Issue #998

## Summary

This PR adds the one shared copy of the Ctrl-C/SIGTERM cancel handling and the
coloured stderr run logger. NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck
each carry their own `cancel.rs` and `log.rs`. The shared copy is a new
native-only workspace crate, `neat-cli`, which holds a `cancel` module and a
`log` module. Its output, glyphs, colour codes, error strings and exit code are
byte-for-byte the same as those copies. This is step 1 of the issue. Steps 2 and
3 are outstanding: releasing the crate, and moving the three trainers onto it
and deleting their copies. Those trainer repositories are not dependencies this
repository declares, so this run cannot push to them. Part of #998.

## Spec

### Intent and Rationale

- The issue offered two places for the shared code: a separate crate or a
  non-wasm module in `neat-core`. I chose a separate crate, `neat-cli`, beside
  `neat-core` and `neat-compact-f32`. Every native consumer links `neat-core`,
  the scorer included, and so does the wasm bundle. A separate crate keeps
  `signal-hook` out of `neat-core`'s dependency graph and leaves the wasm bundle
  unchanged.
- The shared copy follows the existing `neat-compact-f32` pattern. It is a
  workspace member and is released under the same `v<version>` git tag.
  `scripts/check-downstream-consumers.sh` already patches every package a
  consumer takes from this repository's URL, so a consumer of `neat-cli` will be
  compiled against the candidate too.

### Essential Design Decisions

- The logger stays as free functions (`log::info(..)` and so on), so each
  consumer's call sites do not change. The app-specific opt-out becomes a
  parameter: `log::init("FORESTS_NO_COLOR")`. Colour is decided when `init`
  runs. If a consumer logs before calling `init`, the first line decides lazily
  and honours `NO_COLOR` only. That is a behaviour difference from the copies,
  which always read their own variable. Each migration must therefore call
  `init` at start-up. The README and the `init` doc both say so.
- The shared copy is the superset. It has Lamarck's `progress`, `progress_done`
  and `Spinner`, plus the `flush` that Forests and Ockham have. The issue allows
  this ("Lamarck's extra behaviour goes into the shared copy if the others also
  need it").
- `install_cancel_signals` keeps the copies' exact behaviour. It registers the
  conditional shutdown before the flag for both SIGINT and SIGTERM. Exit code
  130 and the `Err` strings are unchanged. Because the flag is shared, any
  second signal force-quits, not only a second signal of the same kind. The doc
  now says so; the Lamarck copy's wording was wrong.

### Undiscoverable Facts

- The worker's intent revalidation record said: "Intent revalidation: unverified
  — reviewed Develop@4ec9ab1f5dcb — since 2026-12-15T23:10:41Z (issue opened)".
  Classification: **actionable**. The paths the issue names live in the trainer
  repositories, not here. I read the copies from each trainer's `Develop` with
  `gh api repos/stSoftwareAU/NEAT-AI-<Repo>/contents/<repo>/src/{cancel,log}.rs`.
  This repository has no `INTENT.md`, and no commit since the issue opened
  touches cancel or log code here. The worker's own check was unverified.
- All three trainers declare
  `signal-hook = { version = "0.4", default-features = false }` under
  `cfg(unix)`. Lamarck's lock resolves it to 0.4.6. `neat-cli` takes the same
  declaration and is locked to 0.4.6 (released 2026-10-31) with
  `signal-hook-registry` 1.4.9 (released 2026-12-05). Both are outside the
  24-hour release-age window.

## Evidence

Backend/library change only; there is no UI.

```mermaid
flowchart LR
    subgraph core["NEAT-AI-core workspace (one release tag)"]
        NC["neat-core<br/>(wasm + native)"]
        F32["neat-compact-f32"]
        CLI["neat-cli (native-only)<br/>cancel + log<br/>signal-hook under cfg(unix)"]
    end
    FO["NEAT-AI-Forests"] -. "after its pin move" .-> CLI
    OC["NEAT-AI-Ockham"] -. "after its pin move" .-> CLI
    LA["NEAT-AI-Lamarck"] -. "after its pin move" .-> CLI
```

- `neat-cli/src/log.rs` tests pin the exact bytes, coloured and plain, of
  `info`, `ok`, `warn`, `detail`, `progress` and `progress_done`. They also
  cover the colour rule's truth table through an injected variable lookup and
  the spinner's frame order.
- `neat-cli/tests/cancel_signal.rs` and `neat-cli/tests/cancel_sigterm.rs` each
  send one real signal and assert it sets the token instead of killing the
  process.
- `neat-cli/tests/cancel_force_quit.rs` re-runs its own test binary as a child.
  The child sends SIGINT then SIGINT, or SIGINT then SIGTERM, and the parent
  asserts the child exits 130. With the `register_conditional_shutdown` call
  commented out, both tests failed: the child exited 101 with "second signal did
  not force-quit". With the call restored, both pass.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — No family repo outside NEAT-AI-core defines
  `install_cancel_signals`. — reviewer: missing — reason: external: the shared
  copy is in `neat-cli/src/cancel.rs`, but Forests, Ockham and Lamarck still
  define their own until each moves its pin to the first release containing
  `neat-cli`, adds
  `neat-cli = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "<that tag>" }`,
  deletes `src/cancel.rs` and `src/log.rs`, imports `neat_cli::{cancel, log}`,
  and calls `log::init("<APP>_NO_COLOR")` at start-up. Those are not
  dependencies this repository declares, so this run cannot push to them. An
  operator must route one issue to each trainer with `route-issue`, citing #998.
- **partial** — A cancelled run still stops cleanly and reports it the same way
  in each repo. — evidence: `neat-cli/tests/cancel_force_quit.rs`,
  `neat-cli/tests/cancel_signal.rs`, `neat-cli/tests/cancel_sigterm.rs`,
  `neat-cli/src/log.rs` tests — reviewer: partial — reason: external: the shared
  cancel and log behaviour matches the copies byte for byte and is pinned here,
  but no repository uses it until the three trainer cut-overs above land.
- **partial** — `./quality.sh` passes in all four repos. — evidence:
  `./quality.sh < /dev/null` on this branch, see Test Plan — reviewer: partial —
  reason: external: it passes in NEAT-AI-core; the three trainers' gates belong
  to their cut-over runs.
- **unrequested** — README section "Shared CLI cancellation and logging (Issue
  #998)" and the `neat-cli/` bullet in AGENTS.md "Repository layout" — reviewer:
  unrequested — reason: the repository documents each new shared component in
  both places, as with `corpus` (#996).
- **unrequested** — `colour_wanted` and the `render_*` helpers split out of the
  logger, and the signal tests kept in separate test binaries — reviewer:
  unrequested — reason: needed to test the exact output without touching the
  process environment, and because a second signal in one process force-quits
  it. Output is unchanged.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the documented second-signal force-quit (TDD, oracle rule 2)
  had no test, so deleting `register_conditional_shutdown` stayed green —
  evidence: `neat-cli/src/cancel.rs:67` — reason: fixed in this diff
  (`neat-cli/tests/cancel_force_quit.rs`, observed red with the call removed)
- **clean** — Ownership fence: `neat-core/src` is untouched and `signal-hook` is
  only in `neat-cli`. Fail-loud: an `Err` naming the signal when a handler
  cannot be installed. "What" tests with literal oracles, and an injected
  variable lookup instead of environment mutation. Australian English. The
  downstream-gate claim was checked against
  `scripts/check-downstream-consumers.sh`. Additive change, so a patch bump per
  RELEASING.md. Licences pass `cargo deny`. The only edited existing test,
  `tests/scripts/lockfile_freshness.bats:145`, gained a path and kept its
  assertions. Optional notes acted on: the "second signal of the same kind" doc
  was reworded in `neat-cli/src/cancel.rs`. Optional notes not acted on: `init`
  and the lazy colour decision are thin wrappers over the tested
  `colour_wanted`, and the wasm32 check, under Test Plan.

## Test Plan

- Added `neat-cli/src/log.rs` unit tests: exact rendered lines, the colour rule
  and the spinner. Added the `neat-cli/src/cancel.rs` unit tests, ported from
  Lamarck. Added three integration tests: `neat-cli/tests/cancel_signal.rs`,
  `neat-cli/tests/cancel_sigterm.rs` and `neat-cli/tests/cancel_force_quit.rs`.
- Edited `tests/scripts/lockfile_freshness.bats`. Its byte-identical `--update`
  test copies the workspace members into a scratch tree, and it now copies
  `neat-cli` too. Without that, cargo cannot load the new member and the test
  fails, as the first gate run showed. No assertion changed.
- `cargo test -p neat-cli`: 19 unit tests, 2 force-quit tests and 1 test in each
  signal file, all passing.
- `./quality.sh < /dev/null` on the final code exited 0 with "✅ All quality
  checks passed!". That includes `cargo deny check`, clippy `-D warnings`,
  `cargo test --workspace`, docs and the bats suites.
- Not checked: I could not run
  `cargo check -p neat-cli -p neat-core --target wasm32-unknown-unknown`. The
  target's `std` is not installed and there is no `rustup` in this container.
  `bump-deps.sh`'s scheduled wasm32 `--workspace` build will now include
  `neat-cli`. Reading the code, it should compile there, because the signal code
  is behind `cfg(unix)` and the rest is plain `std`, but that is unverified.
- Not done: the change to `scripts/check-downstream-consumers.sh`'s "[patch] not
  used" check. Its pattern (`neat-(core|compact-f32)`) does not name `neat-cli`,
  so an unused `neat-cli` patch in a migrated consumer would not be reported. No
  consumer depends on `neat-cli` yet.
