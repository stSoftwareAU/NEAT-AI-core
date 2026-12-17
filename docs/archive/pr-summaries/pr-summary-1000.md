## Summary

PR #1018 added `neat_core::target_removal` (`remove_by_mean_ablation`,
`remove_by_identity_collapse`), and it shipped in `v0.46.5`. This PR delivers
the rest of step 1, "with the tests from both repos". It adds
`neat-core/tests/target_removal_replay.rs`: 15 tests ported from NEAT-AI-Rebase
and NEAT-AI-Ockham. Each runs through the core functions and keeps the
consumer's hand-derived expected values. All 15 pass against core unchanged.

Ockham and Rebase still define their own copies (re-checked on 2026-12-17:
Rebase `Develop` 112469e1, Ockham `Develop` cecf0807, both unchanged). This run
is scoped to NEAT-AI-core, so the consumer cut-over is still outstanding. Part
of #1000.

## Spec

### Intent and Rationale

- The consumers pinned the exact creatures their removals produce. Until those
  expectations run against core, nothing in core shows that its finish
  reproduces them. Porting them gives the cut-over evidence from core's side.
- Assertions are on values: biases, weights looked up by endpoint,
  `removed_neurons`, `cleaned`, error variants and forward outputs. They never
  check synapse order or Rebase's renaming, because those are adapter steps
  outside core's finish.

### Essential Design Decisions

- Only tests of the edit and its finish are ported. Rebase's refusals,
  idempotence by UUID, `retire_folded_hidden_ids`, canonical sort and its
  test-only prune counter stay in Rebase. Ockham's `core_cleanup_*` tests pin a
  finish the cut-over replaces, so they stay in Ockham. The file's module doc
  names every test left out and why.
- One difference from Rebase is written into the test rather than hidden. Core
  keeps a folded orphan's UUID on its constant (`removed_neurons == ["h_a"]`).
  Rebase's adapter renames that constant to `rebase-support-…` and lists the old
  UUID as removed.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@df832d14fb86 — since
  2026-12-15T23:10:42Z (issue opened). Classification: **partially superseded**.
  PR #1018 (df832d1, merged 2026-12-17) delivered the core functions, and
  release `v0.46.5` contains them. The worker's check was unverified, so I
  checked the named files myself with `gh api`:
  - Rebase `rebase/src/ockham.rs` and Ockham `ockham/src/collapse.rs` still
    define `collapse_identity` on `Develop` (112469e1, cecf0807).
  - Neither repository has an issue or PR tracking the cut-over.
- Ockham pins neat-core `v0.43.0`. There, `collapse_identity_target` has no
  exact-zero refusal; on this head it has one. So Ockham's
  `zero_bypass_products_are_pruned_not_emitted` and
  `an_outputs_structural_inbound_zero_is_kept` will see a refusal once Ockham
  moves to `remove_by_identity_collapse`. That moves the producer to the
  replayer's behaviour, which is the point of the issue.

## Evidence

Backend test-only change, so there is no UI evidence.

```mermaid
flowchart LR
    R["Rebase tests<br/>rebase/src/ockham.rs @112469e"] -->|"14 ported"| T["target_removal_replay.rs"]
    O["Ockham tests<br/>ockham/src/collapse.rs @cecf080"] -->|"1 ported"| T
    T --> F["remove_by_mean_ablation /<br/>remove_by_identity_collapse"]
```

Remaining cut-over: no issue exists for it in either repository, and this run
is scoped to NEAT-AI-core. The token can push to both repositories, but a
cut-over there is a pin move, a code change and a quality gate in each
consumer, so it is that repository's own change, not a push from this one. An
operator can file it with `route-issue`:

- **NEAT-AI-Rebase** (first, because Forests' pin must agree with it):
  - Move the neat-core pin to `v0.46.5` or later.
  - In `rebase/src/ockham.rs`, replace `ablate_mean`, `collapse_identity` and
    `cleanup_cascade` with `remove_by_mean_ablation` and
    `remove_by_identity_collapse`.
  - Run `require_cleanup_replayable` on `removal.edited`.
  - Keep `retire_folded_hidden_ids` and the sort.
  - Check that the Ockham enhancement fixtures replay to the same creatures.
- **NEAT-AI-Ockham**:
  - Move the pin.
  - Call `remove_by_identity_collapse` in `collapse.rs`.
  - Move mean ablation off `core_cleanup`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Neither Ockham nor Rebase defines `collapse_identity` or a
  mean-ablation edit. — reviewer: missing — reason: external: the definitions
  are in stSoftwareAU/NEAT-AI-Ockham and stSoftwareAU/NEAT-AI-Rebase. This
  repository's manifests declare neither, and this run is scoped to
  NEAT-AI-core. Re-checked on 2026-12-17: Rebase `rebase/src/ockham.rs` still
  defines `ablate_mean` and `collapse_identity` (Develop 112469e1), and Ockham
  `ockham/src/collapse.rs` still defines `collapse_identity` (Develop
  cecf0807). Each repository's own run makes the cut-over listed under
  Evidence.
- **missing** — Rebase replays existing Ockham enhancement fixtures to the same
  creatures as before. — reviewer: missing — reason: external: the fixtures and
  the replay run are in stSoftwareAU/NEAT-AI-Rebase. The reviewer read the
  ported comment "the old Rebase cascade wrote `bias(h_z) += tanh(0.7)`" as
  Rebase's current output. That comment describes the cascade Rebase had before
  it moved to core compaction. Rebase's own tests at 112469e assert the values
  ported here, and core passes them. The only difference left is Rebase's
  renaming of folded constants, which stays in the adapter.
- **partial** — `./quality.sh` passes in all three repos. — evidence:
  `./quality.sh < /dev/null` in NEAT-AI-core, exit 0 on head ccc3e39 — reviewer:
  partial — reason: external: Ockham and Rebase run their own gate when their
  cut-over PRs land.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no CODING-STANDARDS.md, so the reviewer used AGENTS.md as
the standards document.

- **violation** — bare magic length `assert_eq!(out.synapses.len(), 3)`, which
  breaks oracle rule 3 — evidence: `neat-core/tests/target_removal_replay.rs` —
  reason: fixed in this diff. The derivation is now written beside it, and the
  two `h_keep` weights are asserted by endpoint.
- **clean** — areas checked and found compliant:
  - "what" tests, with no private fields and no synapse order;
  - an independent closed-form forward oracle (rule 1);
  - every expected value derived by hand, with the arithmetic re-checked;
  - refusal tests assert the specific variant and message, show the input is
    unchanged, and have a control that changes only the probed weight;
  - every test the file names exists;
  - no `src/` change, so the ownership fence and the frozen rule are untouched;
  - Australian English.
- **optional items taken** — the header now names the core tests that pin the
  three skipped refusals, `NonFiniteWeight(1)` and `2 * 2` carry their
  derivations, and the "nothing is computed by calling core" sentence is
  narrowed. I also added `removed_zero_synapses == 0` to the required-zero test.

## Test Plan

- Added `neat-core/tests/target_removal_replay.rs`, with 15 tests:
  - **From Rebase** (`rebase/src/ockham.rs` @112469e):
    - parallel cross products and both biases;
    - the sequential-rounding mean characterisation;
    - exact identity bypass;
    - a TANH orphan folded by core cleanup;
    - an orphan beside a constant folding into the constant's weight;
    - an unrelated constant rescaled to bias 1;
    - constants beyond the cap merged and reported;
    - nothing to clean, under both strategies (`cleaned == false`);
    - a non-cancelling bypass;
    - a small non-zero residue kept;
    - an overflowing product, refused as `NonFiniteWeight(1)`, with a control;
    - repeated application byte-identical, with `removed_zero_synapses == 1`;
    - a cancelled feeder bypass, refused, with a control;
    - a cancelling bypass into a required zero, refused, with a control.
  - **From Ockham** (`ockham/src/collapse.rs` @cecf080): required-zero MINIMUM
    terms survive, and the prune is idempotent.
- No existing test was edited. These are characterisation tests of code already
  on `Develop`, so they are expected to pass on the base branch.
- `cargo test -p neat-core --test target_removal_replay` passed 15 of 15, and
  `cargo clippy -p neat-core --tests -- -D warnings` was clean.
- `./quality.sh < /dev/null` passed (exit 0) on head ccc3e39, with the new test
  in the run.
- Not done:
  - The consumer cut-over (see Acceptance Criteria).
  - Rebase's test-only prune-count tests are not ported. Core's finish runs the
    prune once per call by construction, and there is no core counter to
    observe.
