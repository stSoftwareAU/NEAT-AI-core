# PR Summary — Issue #998

## Summary

Steps 1 and 2 of the issue are done on `Develop`. #1012 added the shared
native-only `neat-cli` crate (`cancel` and `log`), and the release job published
it in `v0.46.3`. This PR changes one README paragraph: it names `v0.46.3` as the
first release containing `neat-cli` and drops the advice to take it from the same
tag as `neat-core`. `neat-cli` does not depend on `neat-core`, and the trial
cut-overs below show each trainer can take it without moving its `neat-core`
pin. Step 3, deleting the copies in NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Lamarck, has to happen in those repositories. This repository does not
declare them as dependencies, so this run pushed nothing there. The trial diffs
below are ready to apply. Part of #998.

## Spec

### Intent and Rationale

- The README told a consumer to depend on `neat-cli` "from the same released
  tag as `neat-core`". Read literally, Ockham (pinned at `neat-core` `v0.43.0`)
  would have to move its core pin by three minor releases before it could delete
  two small files. The trials show that is unnecessary, so the README now says
  so. `scripts/family-pins.sh` matches every dependency by this repository's
  URL, so the next pin bump moves both pins together.

### Essential Design Decisions

- Each trainer swaps its local modules for `pub use neat_cli::{cancel, log};`,
  so every existing `crate::cancel::…` / `crate::log::…` call site compiles
  unchanged. It also calls `log::init("<APP>_NO_COLOR")` first in `main`.
  Without that call the shared logger honours only `NO_COLOR`.
- Each trainer drops its direct `signal-hook` dependency, which only the
  deleted `cancel.rs` used. `neat-cli` now brings it in transitively.

### Undiscoverable Facts

- The worker's intent revalidation record: "Intent revalidation: unverified —
  reviewed Develop@992b2aa49984 — since 2026-12-15T23:10:41Z (issue opened)".
  Classification: **partially superseded**. #1012 (commit `992b2aa`) delivers
  step 1, and release `v0.46.3` delivers step 2. The paths the issue names are in
  the trainer repositories, not here. I read them on each trainer's `Develop`
  with `gh api repos/stSoftwareAU/NEAT-AI-<Repo>/contents/<repo>/src/{cancel,log}.rs`,
  and all six files still exist. This repository has no `INTENT.md`. The
  worker's own check was unverified.
- Tag `v0.46.3` (`992b2aa`) contains `neat-cli/Cargo.toml`, checked with
  `gh api repos/stSoftwareAU/NEAT-AI-core/contents/neat-cli/Cargo.toml?ref=v0.46.3`.
- None of the three trainers has an open issue or PR tracking this cut-over.
  This run's `gh` writes reach only NEAT-AI-core, so the three cut-overs must be
  routed to NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck with
  `route-issue`, citing this summary.

## Evidence

Docs-only change in this repository; there is no UI. The evidence is three
trial cut-overs run on shallow clones of each trainer's `Develop` under
`/tmp/trial998/`, which were not committed or pushed.

| Trainer | `neat-core` pin (kept) | Tests before → after | build / clippy `-D warnings` / `./quality.sh` | `fn install_cancel_signals` left |
|---|---|---|---|---|
| Forests | `v0.45.1` | 356 → 354 passed, 0 failed | pass / pass / pass | none |
| Ockham | `v0.43.0` | 1093 → 1091 passed, 0 failed | pass / pass / pass | none |
| Lamarck | `v0.46.0` | 1094 → 1088 passed, 0 failed | pass / pass / pass (after `cargo fmt` reordered the new `use` lines) | none |

Only the deleted modules' own unit tests went away. Forests and Ockham each lost
`clones_share_the_flag` and `paint_is_plain_when_colour_disabled`. Lamarck lost
five token tests and its real-signal `sigint_cancels_the_token_instead_of_terminating`.
The shared copies of those tests live here: `neat-cli/src/cancel.rs` and
`neat-cli/src/log.rs` unit tests, plus `neat-cli/tests/cancel_signal.rs`,
`neat-cli/tests/cancel_sigterm.rs` and `neat-cli/tests/cancel_force_quit.rs`.
The comparison found nothing in any trainer's copy that the shared copy lacks,
so no trainer needs a local wrapper. Ockham defines `install_cancel_signals` but
never calls it on `Develop`, which predates this change.

The cut-over each trainer needs (Lamarck shown; Forests and Ockham are the same
apart from the variable name, and Forests and Ockham need no extra
`CancelToken` re-export):

```diff
--- lamarck/Cargo.toml
-[target.'cfg(unix)'.dependencies]
-signal-hook = { version = "0.4", default-features = false }
+neat-cli = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.46.3" }
--- lamarck/src/lib.rs
-pub mod cancel;
-pub mod log;
-pub use cancel::CancelToken;
+pub use neat_cli::cancel::{self, CancelToken};
+pub use neat_cli::log;
--- lamarck/src/main.rs
     let cli = Cli::parse();
+    neat_ai_lamarck::log::init("LAMARCK_NO_COLOR");
```

Then delete `src/cancel.rs` and `src/log.rs` and run `cargo update -p neat-cli`.
The trial lockfile gained only `neat-cli 0.46.3` (source `…?tag=v0.46.3#992b2aa…`).

```mermaid
flowchart LR
    CLI["neat-cli v0.46.3<br/>cancel + log"]
    FR["Forests<br/>neat-core v0.45.1"] -->|"trial: pass"| CLI
    OC["Ockham<br/>neat-core v0.43.0"] -->|"trial: pass"| CLI
    LA["Lamarck<br/>neat-core v0.46.0"] -->|"trial: pass"| CLI
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — No family repo outside NEAT-AI-core defines `install_cancel_signals`. — reviewer: missing — reason: external: Forests, Ockham and Lamarck still define it on `Develop`. Each must apply the trial diff above in its own repository. Those repositories are not dependencies this repository declares, so an operator must route one issue to each with `route-issue`, citing #998.
- **missing** — A cancelled run still stops cleanly and reports it the same way in each repo. — reviewer: missing — reason: external: the shared behaviour is pinned here by `neat-cli/tests/cancel_force_quit.rs`, `neat-cli/tests/cancel_signal.rs` and `neat-cli/tests/cancel_sigterm.rs`, and each trainer's trial suite passed against it, but no trainer uses it until its cut-over lands.
- **partial** — `./quality.sh` passes in all four repos. — evidence: `./quality.sh < /dev/null` on this branch (see Test Plan) and the three trial runs in Evidence — reviewer: partial — reason: external: the trainers' gates passed only on uncommitted trial clones; each must pass again on its real cut-over PR.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — STANDARDS_REVIEW_FILL

## Test Plan

- No test changes: the diff is one README paragraph.
- `./quality.sh < /dev/null` on this branch: QUALITY_FILL
