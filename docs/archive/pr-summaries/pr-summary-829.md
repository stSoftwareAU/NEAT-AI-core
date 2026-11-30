## Summary

`SquashType::Hypotenuse` and `SquashType::HypotenuseV2` are now `#[deprecated]`,
and behaviour is unchanged. This is phase 1 of the HYPOT removal. The
deprecation note names the removal issue #832 and tells callers to classify
aggregates with `SquashType::is_aggregate()`. Every in-repo use site carries an
`#[allow(deprecated)]` whose comment names #832, set on the narrowest scope the
lint accepts. `lib.rs` has no crate-wide allow and no module has an inner
`#![allow]`. A doctest pair per variant pins each deprecation, and a README
section records the change. Closes #829.

## Spec

### Intent and Rationale

- `RELEASING.md` says the removal (#832) may ship only after the old surface
  carried `#[deprecated]` in a prior release. This PR is that additive,
  patch-bump phase.
- The in-repo `RUSTFLAGS="-D warnings"` build turns each unmarked use site into
  an error. The compiler therefore found every site, not a grep.

### Essential Design Decisions

- Each allow sits on the match arm, `let`, `const` or fn that names the variant.
  A test fn or `const` table that lists every squash gets one allow on that
  item. A crate-level or module-level allow would hide unrelated deprecations,
  and the issue forbids it.
- Each doctest pair is one snippet written twice: `#[allow(deprecated)]` in one
  copy, `#![deny(deprecated)]` plus `compile_fail` in the other. The passing
  copy proves that only the deprecation makes the failing copy fail. It is the
  same pattern as the `CompiledNetwork` pair (Issue #625).
- The migration advice is `is_aggregate()`, not a wildcard arm. Both consumer
  sites named in the issue are aggregate-classification arms
  (`Hypotenuse | HypotenuseV2 |
  Mean`). There, a bare wildcard would silently
  route HYPOT down the weighted-sum path.
- `SquashType::Mean`, its "Deprecated:" doc marker and the sum-of-squares
  helpers are untouched.

### Undiscoverable Facts

- This host is aarch64 with no rustup or wasm32 target. The wasm32 and x86_64
  checks ran against a scratch sysroot outside the repository. It was built from
  the official `rust-std-1.99.1` tarballs for those targets.
- The two consumers named in the issue (NEAT-AI-scorer
  `rust_scorer/src/cohort.rs`, NEAT-AI-Backpropagation
  `backpropagation/src/propagate_layout.rs`) export `-D warnings` in their own
  `quality.sh`. Their gates go red until they stop naming the variants. That
  migration is phase 2 and happens in those repositories.

## Evidence

Backend/library change only: no UI files.

- The doctest pair lives in `neat-core/src/squash.rs`, in the `SquashType` docs
  at lines 45, 51, 57 and 63. On the final head,
  `cargo test -p neat-core --doc squash::SquashType` passed all four (two plain,
  two `compile fail`).
- With `#[deprecated]` temporarily removed from `Hypotenuse`, its `compile_fail`
  half went red ("Test compiled successfully, but it's marked `compile_fail`").
  The attribute was then restored.
- `scripts/check-downstream-consumers.sh` (clone mode, all 6 registered
  consumers at `Develop`):
  `✅ all 6 registered consumers compile against this core`.
- `RUSTFLAGS="-D warnings" cargo check -p neat-core --target wasm32-unknown-unknown`
  passed on the final head, using the scratch sysroot.
- `RUSTFLAGS="-D warnings" cargo check -p neat-core --lib --all-features --target x86_64-unknown-linux-gnu`
  passed, using the scratch sysroot. `--all-targets` could not run for x86_64:
  the `alloca` dev-dependency needs an x86_64 C cross-compiler, which this host
  lacks.
- Code in the x86_64-only and wasm-only `cfg` blocks (`simd.rs`,
  `simd_native.rs`, `simd/scalar.rs`, `elastic_distribution.rs`) names the
  variants only in comments. `wasm-bench/` does not name them.
- Commit subjects carry no `!` and no `BREAKING CHANGE:` footer, so
  `scripts/detect-breaking.sh` sees no breaking signal and the bump is a patch.
- #832 is "HYPOT removal 4: remove the Hypotenuse and HypotenuseV2 variants and
  every rule that reads them". #817 is "Family-wide: remove the deprecated HYPOT
  and HYPOTv2 squashes".

```mermaid
flowchart LR
    P1["Phase 1 — this PR (#829)<br/>#[deprecated] + in-repo allows<br/>patch bump"] --> P2["Phase 2<br/>consumers stop naming the variants"]
    P2 --> P3["#832 — remove the variants<br/>breaking, minor bump"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — A doctest pair on `SquashType` pins each deprecation: the same
  snippet naming the variant compiles under `#[allow(deprecated)]` and is
  `compile_fail` under `#![deny(deprecated)]`. The passing half stops a mistyped
  path from satisfying the failing half. — evidence: `neat-core/src/squash.rs`
  doctests `squash::SquashType` (lines 45, 51, 57, 63) — reviewer: met
- **met** — No existing test is deleted and no expected value changes. —
  evidence: `git diff 1a1e28c..HEAD` is 111 insertions, 0 deletions — reviewer:
  met
- **met** — `scripts/check-downstream-consumers.sh` passes (the gate compiles
  consumers without `-D warnings`, so they warn rather than break). — evidence:
  clone-mode run, `✅ all 6 registered consumers compile against this core` —
  reviewer: missing — reason: the reviewer could not run commands (it said "not
  judgeable from the diff … likely met"); the gate was run here and passed
- **met** — `./quality.sh` exits 0 and
  `cargo check -p neat-core --target wasm32-unknown-unknown` passes. — evidence:
  `./quality.sh` exited 0 on head `4fdc22c`; the wasm32 check with `-D warnings`
  passed on the same head — reviewer: missing — reason: the reviewer could not
  run commands (it said "not judgeable … likely met"); both were run here and
  passed
- **met** — The PR carries no breaking signal (patch bump). — evidence: the
  commit subjects `feat(neat-core): …` and `docs(neat-core): …` carry no `!` and
  no `BREAKING CHANGE:` footer — reviewer: met
- **unrequested** — The README section and the deprecation note give migration
  guidance (`is_aggregate()`) and state that `Mean` is not deprecated. —
  reviewer: unrequested — reason: the issue's Context describes how consumers
  migrate; naming `is_aggregate()` stops a wildcard arm from misrouting
  aggregates
- **unrequested** — An explanatory paragraph above the doctest pair on
  `SquashType`. — reviewer: unrequested — reason: it documents the gate the
  first criterion asks for, as the Issue #625 pair does

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no `CODING-STANDARDS.md`. The reviewer was given `AGENTS.md`
and `RELEASING.md`.

- **clean** — Checked and compliant:
  - The `RELEASING.md` rule "`#[deprecated]` is a hard error in-repo": every
    non-comment use is under an allow that names #832, including both
    `aggregate_squash_patterns!` expansion sites.
  - Phase-1 semantics of the three-phase flow; no breaking signal.
  - The deprecation is recorded in `README.md` and in the module docs.
  - `AGENTS.md` oracle rules 1, 3 and 4: the oracle bodies are unchanged and the
    doctest compiles the live enum.
  - The single-home rules (#441, #443, #446, #673) are not restated.
  - What-not-how tests, and Australian English.
  - No existing test changes an expected value.
- **optional** (addressed in this diff) — the "wildcard arm" migration advice
  could misroute aggregates. The README and the deprecation note now point at
  `SquashType::is_aggregate()`.

## Test Plan

- New: four doctests on `SquashType` in `neat-core/src/squash.rs`, a passing and
  a `compile_fail` half for each variant. All passed on the final head.
- Edited tests only gain `#[allow(deprecated)] // #832: …`. No assertion,
  fixture or expected value changed, so each still guards what it guarded
  before. The files:
  - `neat-core/tests/aggregate_squash_set.rs`
  - `neat-core/tests/aggregate_squash_tail_parity.rs`
  - `neat-core/tests/creature/roundtrip.rs`
  - `neat-core/tests/creature_compile.rs`
  - `neat-core/tests/prune_synapse.rs`
  - `neat-core/tests/range.rs`
  - `neat-core/tests/squash_profile_parity.rs`
  - the in-crate test modules of `neat-core/src/loss.rs`,
    `neat-core/src/network.rs` and `neat-core/src/prune_rewrite.rs`
- `./quality.sh < /dev/null` exited 0 on head `4fdc22c`. It covers fmt, clippy
  with `-D warnings`, the build, lib and integration tests, doctests,
  `cargo doc` with `-D warnings`, and the release build.
- `scripts/check-downstream-consumers.sh < /dev/null` passed for all 6
  consumers.
- The wasm32 check with `-D warnings` passed. The x86_64 check covered the lib
  only, with `-D warnings`, and passed.
- Not run: the wasm64 build (Tier 3, nightly only). No wasm-only code names the
  variants.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
