# PR summary — Issue #994: core's score pass can stand in for the scorer's copy

## Summary

PR #1004 (`da75228`) already made `score::value_penalty` the one home of the
decade formula, and `release.yml` tagged it as `v0.44.13`. This PR closes the
gap that still stopped NEAT-AI-scorer from deleting its own
`compute_score_components` and importing core's.

- `score::compute_score_components` re-inlined the width check
  (`input == 0 || output == 0`), which AGENTS.md's "One width check" rule (Issue
  #550) forbids. It returned a `ScoreError::InvalidObservationWidth` that
  carried no detail. It now calls `validate_creature_width`, and the variant is
  `InvalidObservationWidth(CreatureError)`. `Display` gives that error's
  reference wording ("Must have at least one input neurons was: 0"), and
  `source()` returns it.
- The scorer's `tests/input_output_width_guard.rs` pins exactly that wording on
  `compute_score_components`. Without this change, a scorer that imported core's
  function would fail that test.
- This is a breaking change: the variant changes shape, and more than
  `MAX_NODE_COUNT` inputs is now refused with `TooManyNodes`. The commit carries
  the `!` marker, and `RELEASING.md` has a `0.45.0` breaking-change log entry.

The scorer cut-over itself (deleting the six functions in
`rust_scorer/src/scoring.rs`) belongs to NEAT-AI-scorer and is not in this
repository. Part of #994

## Spec

### Intent and Rationale

- I ran the scorer cut-over as a trial against the released core first. It
  showed that core could not replace the scorer's `compute_score_components`
  without dropping its typed width refusal and its reference wording. Fixing
  this in core, the owner, follows AGENTS.md principle 2: fix the canonical
  implementation, never patch around it in a consumer.
- The change reuses the crate's single width rule rather than adding a new error
  type, so the scorer's wording comes from `CreatureError`'s existing `Display`.

### Essential Design Decisions

- I went straight to the breaking change rather than the three-PR flow. No
  registered consumer names `ScoreError`: a GitHub code search found none
  outside this repository. A local `check-downstream-consumers.sh` run also
  compiled NEAT-AI-Ockham and NEAT-AI-scorer against this core. Precedent is
  `0.15.0` and `0.19.0`, both single-PR variant changes with a log entry.
- The `MAX_NODE_COUNT` ceiling comes with the shared rule. `compile_creature`
  already refuses a creature past it, so such a creature could never be scored
  against data. The data-free pass now agrees with that refusal.
- Other `ScoreError` `Display` texts are left as they are. The scorer's wording
  differs from them, and no scorer test pins it apart from one message-substring
  check per non-finite test, which the trial adjusted. Choosing that wording is
  the scorer cut-over's call.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@da75228bdc5c — since
  2026-12-15T23:10:37Z (issue opened). The worker's check was unverified, so I
  ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-15T23:10:37Z&path=<file>"`
  for `neat-core/src/score.rs`, `neat-core/src/magnitude_penalty.rs`,
  `neat-core/src/lib.rs` and `INTENT.md`. Only `da75228` came back, which is
  #1004, this issue's own earlier PR. There is no `INTENT.md`. I classified the
  issue **partially superseded**: #1004 delivered criterion 1 and the `v0.44.13`
  release. The remaining scorer work is actionable.
- NEAT-AI-scorer is not declared by this repository's manifests, so this run
  cannot push there or declare a cross-repo PR. It has no open issue for the
  cut-over. The operator step is to file one in `stSoftwareAU/NEAT-AI-scorer`
  with the worker's `route-issue` command, citing this issue and the runbook
  under Evidence.
- The defined `spec-reviewer` and `standards-reviewer` agents failed with HTTP
  429 ("You've reached your Fable limit"). Both reviews were run by read-only
  general-purpose agents with the same brief and inputs.

## Evidence

Library change with no UI files.

- **Red then green.** The replaced width tests did not compile against the old
  unit variant
  (`error[E0532]: expected tuple struct or tuple variant, found
  unit variant ScoreError::InvalidObservationWidth`
  at `score.rs:474`). After the change, `cargo test -p neat-core --lib score`
  passes 12 tests.
- **Downstream.**
  `scripts/check-downstream-consumers.sh --registry <Ockham,
  scorer>` reported
  that both NEAT-AI-Ockham and NEAT-AI-scorer compile against this core.
- **Scorer cut-over trial (runbook).** I ran this in a scratch clone of
  NEAT-AI-scorer `Develop`, with neat-core patched to this branch, and pushed
  nothing:
  1. In `rust_scorer/src/scoring.rs`, delete the six functions,
     `ScoreComponents` and the duplicated constants. Add
     `pub use neat_core::score::{…}` and `pub type ScoringError = ScoreError;`.
  2. `complexity_penalty` returns `f64` in core, so drop the `?` and `.unwrap()`
     after it in `cli.rs`, `multi_score.rs`, `compaction_parity.rs` and
     `tests/compaction_score_parity.rs`.
  3. In the tests, `assert_eq!` on the error becomes `matches!`, because
     `CreatureError` is not `PartialEq`. Three message substrings take core's
     wording.

  `cargo test --workspace` passed, with 381 lib tests and 30 doctests. The
  corpus test `rust_scorer/tests/magnitude_penalty_corpus.rs` ran unchanged and
  passed, and `input_output_width_guard.rs` still asserts the reference wording.
  On `v0.44.13` that wording assertion would fail.

```mermaid
flowchart LR
    W["creature::validate_creature_width<br/>(one width rule)"]
    S["score::compute_score_components"] -->|"InvalidObservationWidth(CreatureError)"| W
    J["parse / compile / to_json"] --> W
    X["NEAT-AI-scorer scoring.rs<br/>(still its own copy)"] -. "cut-over: pub use neat_core::score::…" .-> S
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `neat-core/src` computes the decade formula in one place. —
  evidence: `neat-core/src/score.rs` (`value_penalty`), delivered by #1004 at
  `da75228`, with `neat-core/src/magnitude_penalty.rs` delegating to it —
  reviewer: met
- **missing** — `rust_scorer/src/scoring.rs` defines none of the six functions
  above. — reviewer: missing — reason: external: NEAT-AI-scorer is not declared
  by this repository's manifests, so no run here can push to it. A scorer run
  must move the pin with `scripts/family-pins.sh` to the release this PR cuts,
  then apply the runbook under Evidence. An operator files that run's issue in
  `stSoftwareAU/NEAT-AI-scorer` with `route-issue`.
- **partial** — The shared magnitude-penalty corpus tests pass unchanged in both
  repos, and scorer parity tests pass. — evidence:
  `neat-core/tests/compact_simplify_large_weights.rs::magnitude_penalty_matches_the_shared_corpus`
  (unchanged, passes) — reviewer: partial — reason: external: the scorer's
  corpus and parity tests passed only in the scratch trial against this branch.
  They count once the scorer cut-over lands in that repository.
- **partial** — `./quality.sh` passes in both repos. — evidence:
  `./quality.sh < /dev/null` exited 0 in this repository — reviewer: missing —
  reason: external: the scorer's gate runs with its cut-over. The reviewer saw
  no run; the gate was run here after the code change and passed.
- **unrequested** — `ScoreError::InvalidObservationWidth` carries
  `CreatureError`, and `compute_score_components` uses `validate_creature_width`
  (with its `MAX_NODE_COUNT` ceiling) — reviewer: unrequested — reason: without
  it, the scorer cannot delete its `compute_score_components` and keep its width
  parity test (criteria 2 and 3).
- **unrequested** — the `0.45.0` breaking-change log entry in `RELEASING.md`,
  and the width-site lists in `AGENTS.md` and the `creature.rs` module doc —
  reviewer: unrequested — reason: the docs and release record owed by the change
  above.
- **unrequested** — `a_widthless_creature_is_rejected` replaced by four width
  tests in `neat-core/src/score.rs` — reviewer: unrequested — reason: these pin
  the change above.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — `AGENTS.md` listed five width sites but still said
  `creature_width_contract.rs` pins "all four sites" — evidence: `AGENTS.md:669`
  — reason: fixed in this diff. It now says "the four JSON sites", and names the
  `score.rs` width tests for the score pass.
- **clean** — Checked and found compliant (the repository has no
  `CODING-STANDARDS.md`, so the reviewer used `AGENTS.md` and `RELEASING.md`):
  - one width rule (Issue #550/#622): the inline comparison is gone;
  - the breaking signal and the `0.45.0` log entry;
  - the three-phase flow: no consumer names the variant, and Ockham only formats
    the error;
  - "what" tests with literal expected values (an independent oracle);
  - no vacuous oracle;
  - docs match the code.

## Test Plan

- `neat-core/src/score.rs`, tests module:
  - The existing test `a_widthless_creature_is_rejected` asserted
    `Err(ScoreError::InvalidObservationWidth)` for `input: 0`. The unit variant
    no longer exists. Its protection moves into
    `a_creature_with_no_inputs_is_refused_with_the_reference_wording`, which is
    stricter: it checks `InvalidInputCount { found: 0 }` and the literal
    message.
  - Added `a_creature_with_no_outputs_is_refused_with_the_reference_wording`,
    `the_input_refusal_wins_when_both_widths_are_zero` and
    `inputs_past_the_node_ceiling_are_refused_but_the_ceiling_itself_scores`.
    The last one covers `MAX_NODE_COUNT + 1` refused and `MAX_NODE_COUNT`
    accepted.
- `cargo test -p neat-core --lib score`: 12 passed.
- `cargo test -p neat-core --test compact_simplify_large_weights`: 8 passed,
  with the corpus test unchanged.
- `cargo test -p neat-core --doc score`: 3 passed.
- `RUSTDOCFLAGS="-D warnings" cargo doc -p neat-core --no-deps`: clean.
- `./quality.sh < /dev/null` exited 0 after the code change. The commit after it
  touched only `AGENTS.md` and `RELEASING.md`, and `markdownlint-cli2` reported
  0 issues on that commit.

## Not checked

- The scorer cut-over is not landed. It was trialled only in a scratch clone
  (see the missing and partial criteria).
- `cargo check --target wasm32-unknown-unknown` was not run. No wasm-only code
  changed.
- The downstream run covered NEAT-AI-Ockham and NEAT-AI-scorer only. The other
  five registered consumers will be compiled by the `downstream-consumers` CI
  job.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
