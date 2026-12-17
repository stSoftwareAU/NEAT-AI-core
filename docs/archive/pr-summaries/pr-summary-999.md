# PR summary — Issue #999

## Summary

Adds the one shared copy of the code NEAT-AI-Forests, NEAT-AI-Ockham and
NEAT-AI-Rebase each carry for incumbent loading, creature equivalence and the
external `rust_scorer` runner:

- **`neat_core::incumbent`** (`neat-core/src/incumbent.rs`, native only, new
  native-only `sha2` 0.10 dependency): `sha256_hex`, `IncumbentError`,
  `Incumbent` (`from_creature`, `short_checksum`, `write_copy`),
  `validate_creature`, `creatures_equivalent`, `load_incumbent`, `now_unix`.
- **`neat_core::fixtures`** (`neat-core/src/fixtures.rs`) behind the new
  off-by-default `test-fixtures` feature: `neuron`, `synapse`, `typed_synapse`.
- **`neat_cli::scorer`** (`neat-cli/src/scorer.rs`): `ScoreResult`,
  `ScorerMode`, `ScorerError`, `parse_scorer_output`, `check_finite`,
  `BASELINE_STEM`, `ExternalScorer` (`run`, `score_directory` → `ScorerRun`).
  `neat-cli` gains `serde` / `serde_json` (with `float_roundtrip`) and still
  does not depend on `neat-core`.

This is phase 1 (add) of the RELEASING.md three-phase flow. The copies in
Forests, Ockham and Rebase can only be deleted in those repositories after this
merges and is released, so this PR does not close the issue. Part of #999.

## Spec

### Intent and Rationale

- Only the parts the three repositories genuinely share move: loading,
  round-trip validation, equivalence, checksum, scorer process handling and
  fail-closed parsing. Per-repo policy (Ockham's forward-only,
  `creature_validate` and frozen guards; Forests' trailing-output rule, reserved
  scorer flags, cohort probing and `validate_scores`) stays with each consumer,
  as the issue's step 4 asks.
- The scorer runner lives in `neat-cli`, the native-only crate from #998, so it
  never reaches the wasm bundle.

### Essential Design Decisions

- `creatures_equivalent` takes Ockham's stricter form (compares `frozen` marks
  exactly). Core round-trips `frozen` as `Option<bool>`, so a Forests creature
  still round-trips equivalent.
- `parse_scorer_output` takes Forests' stricter form: duplicate stems and
  trailing data are `Malformed`, not a silent overwrite. Ockham and Rebase
  accepted a duplicated stem (last one wins); after migration they refuse it.
- `IncumbentMeta` and `write_workspace` stay per repo, because their fields
  differ (`forests_version` vs `ockham_version`, `hidden_neurons`).
  `Incumbent::write_copy` is the shared half: the byte-for-byte copy and its
  checksum check.
- `neat-cli` does not depend on `neat-core`, so scorer identity (`sha256:`
  digest of the binary in Forests and Ockham, the path in Rebase) stays in each
  consumer's `DirectoryScorer` impl, which can call
  `neat_core::incumbent::sha256_hex`. A `neat-core` dependency would tie the
  `neat-cli` pin to the `neat-core` pin, and Forests' single-`neat-core` lock
  check would then refuse mismatched pins.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@3080aa7d1db9 — since
  2026-12-15T23:10:42Z (issue opened). Classification: **actionable**. Every
  file the issue names lives in another repository, so nothing on this
  repository's Develop branch could supersede it. The worker's check was
  unverified. The copies were read from Forests (sibling checkout, `7f800f7`)
  and from Ockham and Rebase `HEAD` through `gh api`.
- The `rust_scorer` contract the stub mirrors (the creatures directory and the
  training directory are the last two arguments, results are a JSON map keyed by
  stem with a reserved `baseline`, failure is a non-zero exit) comes from the
  consumers' own module docs: Forests' `forests/src/scorer.rs` and Rebase's
  `rebase/src/scorer.rs`.

## Evidence

Backend/library change only, so there is no UI surface. The tests listed under
Test Plan show the behaviour. `./quality.sh` passed on the final head (see Test
Plan).

```mermaid
flowchart LR
    subgraph core["NEAT-AI-core workspace"]
        I["neat_core::incumbent<br/>load / validate / equivalent / sha256"]
        F["neat_core::fixtures<br/>(test-fixtures feature)"]
        S["neat_cli::scorer<br/>ExternalScorer + parse_scorer_output"]
    end
    subgraph consumers["Consumers (phase 2, after release)"]
        FRS["Forests: trailing-output rule,<br/>reserved flags, cohort, validate_scores"]
        OCK["Ockham: forward-only, frozen guards,<br/>cohort note"]
        RBS["Rebase: Cohort mode, judge"]
    end
    I --> FRS
    I --> OCK
    S --> FRS
    S --> OCK
    S --> RBS
    F -. dev-dependency .-> OCK
    F -. dev-dependency .-> RBS
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Move incumbent loading and equivalence (`load_incumbent`,
  `validate_creature`, `creatures_equivalent`, `sha256_hex`) into neat-core. —
  evidence: `neat-core/src/incumbent.rs`,
  `neat-core/tests/incumbent.rs::load_leaves_the_source_untouched_and_copy_is_byte_identical`
  — reviewer: met
- **met** — Move the external-scorer runner and its output parsing
  (`ExternalScorer`, `parse_scorer_output`, `check_finite`, `ScoreResult`,
  `ScorerError`) into the native-only crate or module proposed for
  cancel/logging, so it stays out of WASM. — evidence: `neat-cli/src/scorer.rs`,
  `neat-cli/tests/scorer.rs::missing_baseline_and_malformed_fail_closed` —
  reviewer: met
- **met** — Offer the shared test builders behind a `test-fixtures` feature. —
  evidence: `neat-core/Cargo.toml` `test-fixtures`,
  `neat-core/src/fixtures.rs::tests::builders_make_a_creature_core_compiles_and_serialises`
  — reviewer: met
- **missing** — Release, then delete the copies in Forests, Ockham and Rebase.
  Each repo keeps only its own policy (Ockham's frozen guards, Forests' cohort
  handling). — reviewer: missing — reason: external: the release is cut by
  `release.yml` when this merges to `Develop`. Deleting the copies is a change
  in stSoftwareAU/NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase (phase 2 of
  RELEASING.md). Those repositories depend on this one, not the other way round,
  so this run cannot push there. Each consumer's pin-bump PR does it by
  importing `neat_core::incumbent`, `neat_cli::scorer` and
  `neat_core::fixtures`.
- **missing** — No repo outside NEAT-AI-core defines `creatures_equivalent`,
  `load_incumbent` or `parse_scorer_output`. — reviewer: missing — reason:
  external: needs the consumer-side deletions above, in the three consumer
  repositories, after release.
- **partial** — A missing or malformed scorer output still fails closed in every
  repo. — evidence:
  `neat-cli/tests/scorer.rs::missing_baseline_and_malformed_fail_closed`,
  `::trailing_data_is_malformed`,
  `::duplicate_stems_are_malformed_instead_of_overwriting_a_score`,
  `::stub::a_run_without_baseline_is_refused` — reviewer: partial — reason:
  external: the shared implementation fails closed. Each consumer shows it again
  once it migrates onto this code.
- **partial** — `./quality.sh` passes in all repos touched. — evidence:
  `./quality.sh < /dev/null` exited 0 on this repository's final head —
  reviewer: partial — reason: the reviewer could not see a gate run. It passed
  here. The consumer repositories are not touched by this PR, and their own
  gates run on their migration PRs.
- **unrequested** — `fixtures::synapse` (untyped builder) beside `neuron` /
  `typed_synapse` — reviewer: unrequested — reason: the same copy exists in both
  Ockham and Rebase `fixtures.rs`, next to the two named builders.
- **unrequested** — `ScorerRun`, `ExternalScorer::run` / `new`, `BASELINE_STEM`,
  `ScorerMode::args` — reviewer: unrequested — reason: these are the shared half
  of each consumer's `ExternalScorer`. `run` is the identical
  spawn/exit/stderr-tail code in all three. `ScorerRun` keeps stderr so Forests'
  and Ockham's different `[cohort]` parsers can stay per repo.
- **unrequested** — `ExternalScorer::run` flushes `neat_cli::log` before
  spawning — reviewer: unrequested — reason: Forests and Ockham both do this
  before spawning, so scorer stderr does not interleave with a half-written log
  line.
- **unrequested** — `Incumbent::from_creature` / `short_checksum` / `write_copy`
  and `IncumbentError::CopyDrift` — reviewer: unrequested — reason: moved from
  both incumbent copies (`write_copy` is the shared half of `write_workspace`).
- **unrequested** — `sha2` (neat-core, native only), `serde` / `serde_json`
  (neat-cli) and the two lockfile updates — reviewer: unrequested — reason:
  these follow from items 1 and 2. `wasm-bench/Cargo.lock` was re-locked by
  `scripts/lockfile-freshness.sh --update`.
- **unrequested** — README and AGENTS.md documentation of the new surfaces —
  reviewer: unrequested — reason: AGENTS.md's repository layout and the README
  record each shared module.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — stub for another repository's binary more permissive than the
  real scorer — evidence: `neat-cli/tests/scorer.rs:116` — reason: fixed in this
  diff. The stub now refuses unless its last two arguments are existing
  directories, and `a_missing_training_directory_is_refused_by_the_scorer`
  exercises that refusal.
- **violation** — vacuous oracle (`1e999` only asserted `is_err`, so
  `check_finite` was not shown) — evidence: `neat-cli/tests/scorer.rs:56` —
  reason: fixed in this diff. It now asserts `Malformed` with "out of range",
  and `check_finite` is pinned on a NaN `baseline` and an infinite
  `candidate-007`.
- **violation** — `stdin_is_null_rather_than_inherited` could not go red under
  `cargo test` — evidence: `neat-cli/tests/scorer.rs:202` — reason: fixed in
  this diff (test removed rather than kept as a vacuous guard).
- **violation** — `now_unix` had no test — evidence:
  `neat-core/src/incumbent.rs:227` — reason: fixed in this diff by
  `now_unix_is_after_2026_and_never_goes_backwards`.
- **clean** — "what" not "how" tests; oracle independence (SHA-256 pinned to
  published vectors and a `sha256sum` literal); Australian English; docs match
  code; native-only `cfg(target_family = "wasm")` gating; `serde_json` keeps
  `float_roundtrip`; ownership fence; additive phase-1 API change only. (This
  repository has no `CODING-STANDARDS.md`; the reviewer used `AGENTS.md`.)

## Test Plan

New tests only; no existing test is edited.

- `neat-core/tests/incumbent.rs` (12 tests): published SHA-256 vectors; source
  untouched and `write_copy` byte-identical; malformed JSON → `Creature`;
  missing file → `Io` naming the path; duplicate synapse refused with an
  accepted control; tolerance, frozen-mark, weight, header and count differences
  in `creatures_equivalent`; `from_creature` checksum; frozen marks survive
  loading; known checksum literal and `short_checksum`; `now_unix`.
- `neat-core/src/fixtures.rs` unit tests (4): the builders make a creature core
  compiles and serialises; untyped and typed synapse roles; `neuron` without a
  squash.
- `neat-cli/tests/scorer.rs` (12 tests): output parsing, missing baseline,
  malformed, duplicate stems, trailing data, non-finite, mode args, label and
  authority, spawn failure. On unix, stub runs cover argv order and captured
  stderr, a non-zero exit with its stderr, the 2000-character stderr tail, a run
  with no baseline, and a missing training directory.
- `cargo test -p neat-cli -p neat-core --test scorer --test incumbent`: passed
  (12 + 12) on the final head.
- `cargo test -p neat-core --lib fixtures`: passed (4).
- `cargo clippy -p neat-core -p neat-cli --all-targets --all-features -- -D warnings`:
  clean.
- `cargo deny check`: advisories, bans, licenses and sources ok.
- `./quality.sh < /dev/null`: exit 0 on the final head.

Not checked: `cargo check -p neat-core --target wasm32-unknown-unknown`. The
container has no `rustup` and no wasm32 target. The new `incumbent` module and
`sha2` are both behind `cfg(not(target_family = "wasm"))`, and `fixtures` is
behind a feature that is off by default, so the wasm build sees neither. That
remains unverified by a build here. The stub tests do not run on non-unix hosts.
