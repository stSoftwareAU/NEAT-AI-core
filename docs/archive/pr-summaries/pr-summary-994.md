# PR summary — Issue #994: one owner for the score formula

## Summary

neat-core now writes the weight/bias magnitude-penalty decade formula once, in
`score::value_penalty` (`neat-core/src/score.rs`).

- `neat-core/src/magnitude_penalty.rs` no longer restates the curve. Its public
  `magnitude_penalty` delegates to `score::magnitude_penalty` and maps the one
  refusal (NaN) to `MagnitudePenaltyError::NotANumber`. Any other refusal hits
  `unreachable!`, so it fails loud rather than being mislabelled.
- Its `MAGNITUDE_DECADE_CAP` and `MAX_SAFE_MAGNITUDE` are re-exports of
  `score`'s constants, so there is one definition of each. Existing paths
  (`neat_core::MAX_SAFE_MAGNITUDE`,
  `crate::magnitude_penalty::MAX_SAFE_MAGNITUDE`) still resolve.
- `score::squash_complexity_penalty` and `score::MAX_SAFE_MAGNITUDE` are now
  `pub`, so NEAT-AI-scorer can import all six functions the issue names from
  `neat_core::score`. This is additive.

The NEAT-AI-scorer half (steps 2 and 3) is not in this repository, so it is not
done here. Part of #994

## Spec

### Intent and Rationale

- Two copies of the formula inside neat-core had to be kept identical by hand.
  Delegating the crate-root entry point to `score` removes the copy without
  changing any number. The arithmetic is the same abs → clamp → `log10` →
  branch, so results are bit-identical.
- `score` was chosen as the owner because it already holds the whole score
  formula, and it is the module the scorer is asked to import from.

### Essential Design Decisions

- **Both public entry points and both error types stay.** The issue keeps both
  error types "only if a caller needs them". The shared corpus test, which the
  issue requires to "pass unchanged", calls `neat_core::magnitude_penalty` and
  asserts `Err(MagnitudePenaltyError::NotANumber)`. Removing a public item here
  also needs AGENTS.md's three-PR flow (add → migrate consumers → remove). So
  the crate-root function is now a thin adapter, not a second formula. `lib.rs`
  still re-exports exactly one `magnitude_penalty`.
- `mean_magnitude_penalty` stays in `magnitude_penalty.rs`. It skips non-finite
  values, whereas `compute_score_components` rejects them, so it is a different
  rule rather than a copy.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@335c26e97602 — since
  2026-12-15T23:10:37Z (issue opened). The worker's check was unverified, so I
  ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-15T23:10:37Z&path=<file>"`
  for `neat-core/src/score.rs`, `neat-core/src/magnitude_penalty.rs`,
  `neat-core/src/lib.rs` and `INTENT.md`. None returned a commit, and the
  repository has no `INTENT.md`. Classified **actionable**.
- NEAT-AI-scorer is a consumer of this crate. It is not a dependency that this
  repository's manifest declares, so this run cannot push a branch or declare a
  cross-repo PR there.
- `release.yml` cuts the `v<version>` tag on `Develop` when this merges. That
  tag is the release step 2 asks for.
- The defined `spec-reviewer` and `standards-reviewer` agents failed with HTTP
  429 ("You've reached your Fable limit"). Both reviews were run instead by
  general-purpose sub-agents given the same brief and inputs.

## Evidence

Library refactor with no UI files.
`cargo test -p neat-core --test compact_simplify_large_weights` passes 8/8,
including the unchanged corpus test, which now runs through the delegation.
`grep -n log10 neat-core/src/magnitude_penalty.rs` finds nothing, and in
`neat-core/src` the decade arithmetic now appears only in
`score::value_penalty`.

```mermaid
flowchart LR
    A["neat_core::magnitude_penalty<br/>(MagnitudePenaltyError)"] --> S["score::magnitude_penalty<br/>abs + clamp"]
    M["mean_magnitude_penalty"] --> A
    C["compute_score_components"] --> S
    S --> V["score::value_penalty<br/>the one decade formula"]
    X["NEAT-AI-scorer scoring.rs<br/>(still its own copy)"] -. "after release: import from neat_core::score" .-> V
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `neat-core/src` computes the decade formula in one place. —
  evidence: `neat-core/src/score.rs` (`value_penalty`),
  `neat-core/src/magnitude_penalty.rs` (delegates; no `log10`) — reviewer: met
- **missing** — `rust_scorer/src/scoring.rs` defines none of the six functions
  above. — reviewer: missing — reason: external: NEAT-AI-scorer is a repository
  this repo's manifests do not declare, so no agent run here can push to it.
  Once this PR merges and `release.yml` tags the release, the scorer run must
  move its pin with `scripts/family-pins.sh`. It then deletes `value_penalty`,
  `magnitude_penalty`, `squash_complexity_penalty`, `compute_score_components`,
  `complexity_penalty` and `calculate_score` from `rust_scorer/src/scoring.rs`
  and imports them from `neat_core::score`. All six are now `pub`.
- **partial** — The shared magnitude-penalty corpus tests pass unchanged in both
  repos, and scorer parity tests pass. — evidence:
  `neat-core/tests/compact_simplify_large_weights.rs::magnitude_penalty_matches_the_shared_corpus`
  (unchanged, passes) — reviewer: partial — reason: external: the NEAT-AI-scorer
  corpus and parity tests can only run after the scorer cut-over described
  above.
- **partial** — `./quality.sh` passes in both repos. — evidence:
  `./quality.sh < /dev/null` exited 0 in this repository on the final head —
  reviewer: partial — reason: external: the NEAT-AI-scorer gate runs in that
  repository with its cut-over. The reviewer did not see the local run; it was
  run here and passed.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the issue asks for one `magnitude_penalty` and keeps both
  error types only if a caller needs them; two public entry points remain
  (`neat_core::magnitude_penalty` and `neat_core::score::magnitude_penalty`) —
  evidence: `neat-core/src/magnitude_penalty.rs:54` — reason: required by #994.
  Criterion 3 keeps the shared corpus test unchanged, and that test calls the
  crate-root function and asserts `MagnitudePenaltyError::NotANumber`. Removal
  also needs AGENTS.md's three-PR flow. The crate-root function now holds no
  formula, only an adapter, and `lib.rs` re-exports one `magnitude_penalty`.
- **violation** — the new test repeats the corpus walk from the existing corpus
  test — evidence: `neat-core/tests/compact_simplify_large_weights.rs:219` —
  reason: required by #994. The criterion keeps
  `magnitude_penalty_matches_the_shared_corpus` unchanged, so the walk cannot be
  moved into a helper that test calls. The expected values come from the corpus,
  not from the code under test.
- **clean** — Checked and found compliant:
  - one owner per rule: the decade formula is only in `score::value_penalty`;
  - both doc copies of the twinned rule were updated;
  - the docs owed by the change are done (README, AGENTS.md, RELEASING.md,
    `docs/` and scripts grepped; `docs/research/compaction-simplify-baseline.md`
    corrected);
  - insertions are placed correctly next to doc comments;
  - Australian English;
  - fail loud: the adapter's blanket `map_err` became an explicit match with
    `unreachable!` in this diff;
  - no public API is removed or narrowed;
  - the oracle is independent: the corpus literals do not share the code path
    under test.

## Test Plan

- Added
  `neat-core/tests/compact_simplify_large_weights.rs::score_magnitude_penalty_matches_the_shared_corpus`.
  It checks `score::magnitude_penalty` for both signs of every case in the
  shared corpus. It also checks that `f64::INFINITY` through both entry points
  costs the same as the largest (clamped) corpus case. This is a
  characterisation test for a pure extraction (AGENTS.md exception), so it is
  green on base as well. The expected values are the corpus literals.
- No existing test was edited. `magnitude_penalty_matches_the_shared_corpus` and
  the `score.rs` unit tests stay green, and they now run through the single
  formula.
- `cargo test -p neat-core --lib score`: 9 passed.
  `cargo test -p neat-core --test compact_simplify_large_weights`: 8 passed.
  `cargo test -p neat-core --doc magnitude_penalty`: 2 passed.
- `./quality.sh < /dev/null` exited 0 on the final head. It ran fmt, clippy
  `-D warnings`, the full test suite, docs, markdownlint and the release build.

## Not checked

- The NEAT-AI-scorer cut-over and its tests (see the missing and partial
  criteria above).
- `cargo check --target wasm32-unknown-unknown` was not run. No wasm-only code
  changed.
- `NEAT-AI-Discovery` and the other consumers that are not checked out were not
  searched locally. A GitHub code search found no use of `MagnitudePenaltyError`
  outside this repository, and no public item was removed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
