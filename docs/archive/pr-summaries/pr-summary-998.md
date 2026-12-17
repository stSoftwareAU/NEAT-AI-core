# PR Summary — Issue #998

## Summary

Steps 1 and 2 of the issue are already on `Develop`. #1012 added the shared
native-only `neat-cli` crate (`cancel` and `log`), and the release job published
it in `v0.46.3`. This PR makes two changes that prepare for step 3:

- **Downstream gate fix.** `scripts/check-downstream-consumers.sh` now fails a
  consumer whose `[patch]` override cargo dropped for any `neat-*` package. It
  used to check only `neat-core` and `neat-compact-f32`, so a trainer pinning
  `neat-cli` whose override was ignored would have been reported as compiling
  against the candidate. A new bats case covers it.
- **Docs.** The README names `v0.46.3` as the first release containing
  `neat-cli`. It drops the advice to take `neat-cli` from the same tag as
  `neat-core`, because `neat-cli` does not depend on `neat-core`. The README and
  AGENTS.md now say a trainer adds a `neat-cli` pin, rather than moving its core
  pin.

Step 3, deleting the copies in NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Lamarck, has to happen in those repositories. This repository does not
declare them as dependencies, so this run pushed nothing there. The trial
cut-overs below passed in all three and are ready to apply. Part of #998.

## Spec

### Intent and Rationale

- Read literally, the old README told Ockham (pinned at `neat-core` `v0.43.0`)
  to move its core pin by three minor releases before it could delete two small
  files. The trial cut-overs show that is unnecessary. `scripts/family-pins.sh`
  matches every dependency by this repository's URL, so the next pin bump moves
  both pins together.
- All three trainers are in `scripts/downstream-consumers.txt`. Once they depend
  on `neat-cli`, the gate patches it to the candidate, so an ignored patch must
  fail as it already did for `neat-core`.

### Essential Design Decisions

- The gate matches cargo's warning shape for any `neat-*` package
  (``[Pp]atch `neat-[A-Za-z0-9_-]+ .*was not used in the crate graph``), not a
  list of names. The gate only patches packages that have a
  `$CORE/<package>/Cargo.toml`, and today those are `neat-core`,
  `neat-compact-f32` and `neat-cli`. A future member whose name does not start
  with `neat-` would need this pattern widened. Bash 3.2 has no associative
  arrays, so the gate does not keep a per-consumer list of patched names.
- Each trainer cut-over swaps its local modules for
  `pub use neat_cli::{cancel, log};`, so every existing call site compiles
  unchanged. It also calls `log::init("<APP>_NO_COLOR")` first in `main`, since
  without that the shared logger honours only `NO_COLOR`.

### Undiscoverable Facts

- The worker's intent revalidation record: "Intent revalidation: unverified —
  reviewed Develop@992b2aa49984 — since 2026-12-15T23:10:41Z (issue opened)".
  Classification: **partially superseded**. #1012 (commit `992b2aa`) delivers
  step 1, and release `v0.46.3` delivers step 2. The paths the issue names are
  in the trainer repositories. I read them on each trainer's `Develop` with
  `gh api repos/stSoftwareAU/NEAT-AI-<Repo>/contents/<repo>/src/{cancel,log}.rs`,
  and all six files still exist. This repository has no `INTENT.md`. The
  worker's own check was unverified.
- Cargo 1.99 writes the warning with a capital P:
  ``Patch `neat-cli v0.16.0 (…)` was not used in the crate graph``. The
  executor's run saw a lowercase `patch`, so the pattern accepts both.
- None of the three trainers has an open issue or PR tracking this cut-over.
  Re-checked on 2026-12-17 with `gh api` and `gh pr list`: all six
  `{forests,ockham,lamarck}/src/{cancel,log}.rs` files are still on each
  trainer's `Develop`, and none of the three has an open PR for it. The token
  can push to those repositories, but this run is assigned only NEAT-AI-core, so
  it pushed nothing there. The three cut-overs must be routed to
  NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Lamarck with `route-issue`, citing
  this summary.

## Evidence

The diff changes a script, a bats test and documentation; there is no UI.

The trial cut-overs ran on shallow clones of each trainer's `Develop` under
`/tmp/trial998/`. They were not committed or pushed.

| Trainer | `neat-core` pin (kept) | Tests before → after         | build / clippy `-D warnings` / `./quality.sh`                        | `fn install_cancel_signals` left |
| ------- | ---------------------- | ---------------------------- | -------------------------------------------------------------------- | -------------------------------- |
| Forests | `v0.45.1`              | 356 → 354 passed, 0 failed   | pass / pass / pass                                                   | none                             |
| Ockham  | `v0.43.0`              | 1093 → 1091 passed, 0 failed | pass / pass / pass                                                   | none                             |
| Lamarck | `v0.46.0`              | 1094 → 1088 passed, 0 failed | pass / pass / pass (after `cargo fmt` reordered the new `use` lines) | none                             |

Only the deleted modules' own unit tests went away. Forests and Ockham each lost
`clones_share_the_flag` and `paint_is_plain_when_colour_disabled`. Lamarck lost
five token tests and its real-signal
`sigint_cancels_the_token_instead_of_terminating`. The shared copies of those
tests are in `neat-cli/src/cancel.rs` and `neat-cli/src/log.rs`, plus
`neat-cli/tests/cancel_signal.rs`, `neat-cli/tests/cancel_sigterm.rs` and
`neat-cli/tests/cancel_force_quit.rs`. No trainer's copy has anything the shared
copy lacks, so no local wrapper is needed. Ockham defines
`install_cancel_signals` but never calls it on `Develop`; that predates this
change.

The cut-over each trainer needs is below, with Lamarck shown. Forests and Ockham
differ only in the variable name, and they have no `CancelToken` re-export to
keep.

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

Then delete `src/cancel.rs` and `src/log.rs`. The trial lockfile gained only
`neat-cli 0.46.3` (source `…?tag=v0.46.3#992b2aa…`).

```mermaid
flowchart LR
    CLI["neat-cli v0.46.3<br/>cancel + log"]
    FR["Forests<br/>neat-core v0.45.1"] -->|"trial: pass"| CLI
    OC["Ockham<br/>neat-core v0.43.0"] -->|"trial: pass"| CLI
    LA["Lamarck<br/>neat-core v0.46.0"] -->|"trial: pass"| CLI
    G["downstream-consumers gate"] -->|"[patch] neat-cli → candidate;<br/>ignored patch now fails"| CLI
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — No family repo outside NEAT-AI-core defines
  `install_cancel_signals`. — reviewer: missing — reason: external: Forests,
  Ockham and Lamarck still define it on `Develop`. Each must apply the trial
  diff above in its own repository. Those repositories are not dependencies this
  repository declares, so an operator must route one issue to each with
  `route-issue`, citing #998.
- **missing** — A cancelled run still stops cleanly and reports it the same way
  in each repo. — reviewer: missing — reason: external: the shared behaviour is
  pinned here by `neat-cli/tests/cancel_force_quit.rs`,
  `neat-cli/tests/cancel_signal.rs` and `neat-cli/tests/cancel_sigterm.rs`, and
  each trainer's trial suite passed against it. No trainer uses it until its
  cut-over lands.
- **partial** — `./quality.sh` passes in all four repos. — evidence:
  `./quality.sh < /dev/null` passed on this branch (see Test Plan), and the
  three trial runs are in Evidence — reviewer: partial — reason: external: the
  trainers' gates passed only on uncommitted trial clones, and each must pass
  again on its real cut-over PR.
- **unrequested** — `scripts/check-downstream-consumers.sh` unused-`[patch]`
  check widened to every `neat-*` package, with its bats case — reviewer:
  unrequested — reason: without it, step 3's `neat-cli` pins would pass the
  downstream gate while compiling the released crate instead of the candidate.
- **unrequested** — README/AGENTS wording: names `v0.46.3`, drops the same-tag
  rule and says "add a `neat-cli` pin" — reviewer: unrequested — reason: the old
  wording told trainers to move their `neat-core` pin first, which the trials
  show is unnecessary.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — PR summary described an earlier docs-only head ("This PR
  changes one README paragraph", "No test changes"), and recorded no red run for
  the new bats test — evidence: `docs/archive/pr-summaries/pr-summary-998.md:7`
  — reason: fixed in this diff; the summary was rewritten for the final head,
  and the red run is recorded in the Test Plan.
- **clean** — These all hold against the repo: README claims (`v0.46.3` is the
  first tag with `neat-cli/`, `neat-cli/Cargo.toml` has no `neat-core`
  dependency, and `family-pins.sh` moves every pin on one URL to the same tag);
  the AGENTS.md wording; and the script comment that every patched package is
  named `neat-*`, which is true today. Other checks: the new regex matches cargo
  1.99's real warning; the new test goes red with `origin/Develop`'s script and
  green at the head, and its assertions tell an ignored patch apart from both a
  pass and a compile failure; no existing test's expectation changed;
  `sed -i.bak` and bash 3.2 portability are fine; AGENTS oracle rule 4 holds,
  since the test runs the live script with no private copy of the pattern;
  spelling is Australian English. This repository has no `CODING-STANDARDS.md`,
  so the reviewer used `AGENTS.md`. Optional, not chased: the new test repeats
  about 20 lines of fixture setup from the `neat-compact-f32` case.

## Test Plan

- Added `tests/scripts/check_downstream_consumers.bats` case "a [patch] cargo
  ignored for a neat-cli consumer fails the gate rather than passing on its
  release". Against the unchanged script it failed at `[ "$status" -eq 1 ]`,
  because the gate printed `✅ stSoftwareAU/Pinned compiles against this core`.
  With the widened pattern it passes. The whole file passed 23 of 23, including
  the existing `neat-core` ignored-patch case, which still covers the new
  pattern. No existing test was edited.
- `shellcheck scripts/check-downstream-consumers.sh`: clean.
- `./quality.sh < /dev/null` on the final code commit (`2e03ed2`): passed ("All
  quality checks passed!"), with the new bats case reported as `ok 161`.
