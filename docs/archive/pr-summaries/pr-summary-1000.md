## Summary

Adds `neat_core::target_removal`, so Ockham (the producer) and Rebase (the
replayer) can make Ockham's two removals through one function each.

- `remove_by_mean_ablation` runs `ablate_mean_target` (`bias_j += mean · w_ij`).
- `remove_by_identity_collapse` runs `collapse_identity_target` (`x → y → z`
  becomes `x → z`).
- `remove_by_mean_ablation` first refuses an invalid declared width
  (`TargetRemovalError::InvalidWidth`), as the repository's width contract
  requires ahead of any walk of the declared input count; the identity collapse
  already does this itself.
- Both then run the same finish: core's exact zero-weight prune, then
  `CompactMode::PostPrune` cleanup when the edited creature has any dead or
  orphaned structure. They return the removed neurons in order.

The raw edits were already in core (#921, #923). What each consumer still copies
is this finish: Rebase's `cleanup_cascade`, and Ockham's `core_cleanup` and
zero-prune sequence in `collapse_identity`. Deleting those copies happens in
NEAT-AI-Ockham and NEAT-AI-Rebase, which this repository cannot push to, so
those criteria stay open. Part of #1000.

## Spec

### Intent and Rationale

- A producer and a replayer that each finish the edit their own way can reach
  different creatures. That is the gap the issue exists to close, and one
  finishing function in core closes it.
- The finish follows the issue's wording, "then core post-prune cleanup", and
  Rebase's `cleanup_cascade` step for step:
  - a non-finite weight is refused, never dropped (counted on the edited
    creature itself, not inferred from the pruner's repair counter, which a
    frozen exact-zero edge resets);
  - the zero-weight prune is kept only when it removed something;
  - `compact_creature(PostPrune)` runs only when the creature has dead or
    orphaned structure;
  - removed UUIDs are listed in order, without duplicates.

### Essential Design Decisions

- **Ockham's output will change.** Ockham's producer currently finishes
  differently, with
  `cleanup_creature_with(IfRepair::Rewrite, splice_identity: false)` before and
  after the zero prune. Its mean ablation goes through `prune_neuron`, not
  `ablate_mean_target`. Once Ockham calls these functions, its candidates will
  match the replayer. Nothing in this PR shows the two old paths agree.
- **The whole creature is checked.** The dead-or-orphan check covers the whole
  edited creature, as Rebase's replay did, so dead structure that was already
  there is cleaned up and reported too. The docs say so.
- **`edited` is exposed.** `TargetRemoval.edited` is the creature after the edit
  and the zero prune, before cleanup. Rebase can run its replay refusals
  (aggregate or typed orphan, orphan feeding an aggregate) on it, while those
  refusals stay replay policy in Rebase.
- **What stays with the callers.** Candidate selection, replay refusals,
  idempotence by UUID, support-UUID renaming, synapse sorting and validation all
  stay with the caller. The public API only gains items, so this is not a
  breaking change.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@3080aa7d1db9 — since
  2026-12-15T23:10:42Z (issue opened). Classification: **partially superseded**.
  - The raw edits were already in core before the issue was opened, from
    650ce86159 (#923) and 655e7e7ad2 (#921).
  - On their `Develop` branches, Ockham's `collapse.rs` and Rebase's `ockham.rs`
    already call those edits. I read both with `gh api`.
  - What remains is the finish step and the consumer cut-over.
  - No commit has touched INTENT.md since the issue was opened (checked with
    `gh api`).
- Current consumer pins: Rebase pins neat-core `v0.45.1` and Ockham pins
  `v0.43.0`. Each needs a pin at or above the release containing this PR.

## Evidence

Backend library change, so there is no UI evidence.

```mermaid
flowchart LR
    O["Ockham producer"] --> F
    R["Rebase replayer"] --> F
    F["remove_by_mean_ablation /<br/>remove_by_identity_collapse"] --> E["ablate_mean_target /<br/>collapse_identity_target"]
    E --> N{"non-finite weight<br/>on the edited creature?"}
    N -- yes --> X["NonFiniteWeight, no creature"]
    N -- no --> Z["prune_zero_weight_synapses"]
    Z --> W{"dead or orphaned<br/>structure?"}
    W -- no --> D["TargetRemoval, cleaned=false"]
    W -- yes --> P["compact_creature(PostPrune)"] --> D2["TargetRemoval, cleaned=true"]
```

Routing for the remaining work (an operator can file these with `route-issue`):

- **NEAT-AI-Rebase**:
  - move the neat-core pin to the release containing this PR;
  - in `rebase/src/ockham.rs`, replace the bodies of `ablate_mean` and
    `collapse_identity` and the whole of `cleanup_cascade` with calls to
    `remove_by_mean_ablation` and `remove_by_identity_collapse`;
  - run `require_cleanup_replayable` on `removal.edited`;
  - delete the local graph helpers that are left unused;
  - check that the existing Ockham enhancement fixtures replay to the same
    creatures.
- **NEAT-AI-Ockham**:
  - move the neat-core pin;
  - in `collapse_identity`, call `remove_by_identity_collapse` and map
    `IdentityRemoval.collapse` to its records;
  - move mean ablation onto `remove_by_mean_ablation`.

Move Rebase before Forests, because their neat-core pins must agree.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **missing** — Neither Ockham nor Rebase defines `collapse_identity` or a
  mean-ablation edit. — reviewer: missing — reason: external: the definitions
  live in stSoftwareAU/NEAT-AI-Ockham and stSoftwareAU/NEAT-AI-Rebase.
  NEAT-AI-core's manifests do not declare either repository, so this run cannot
  push to them. An operator routes the cut-over described under Evidence to each
  repository; the core functions they will call ship in this diff.
- **missing** — Rebase replays existing Ockham enhancement fixtures to the same
  creatures as before. — reviewer: missing — reason: external: the fixtures and
  the replay test are in stSoftwareAU/NEAT-AI-Rebase. The core finish copies
  Rebase's `cleanup_cascade` (the reviewer confirmed it matches step for step),
  but the replay check has to run in Rebase after its pin moves.
- **partial** — `./quality.sh` passes in all three repos. — evidence:
  `./quality.sh < /dev/null` in NEAT-AI-core, exit 0 on the earlier code head
  (6ada477), not re-run on the final head (see the Test Plan) — reviewer:
  partial — reason: external: Ockham and Rebase run their own gate when their
  cut-over PRs land.
- **unrequested** — AGENTS.md "Repository layout" entry for `target_removal` —
  reviewer: unrequested — reason: this repository documents every
  shared-ownership module there (see the `corpus` and `neat-cli` entries), and
  it records which consumer copies are still left.
- **unrequested** — the `edited`, `cleaned` and `removed_zero_synapses` fields,
  and `IdentityRemoval.collapse` — reviewer: unrequested — reason: they carry
  what the callers need to keep their own policy: Rebase's refusals run on
  `edited`, and Ockham reports the collapse records and zero-edge count.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

This repository has no CODING-STANDARDS.md, so the reviewer used AGENTS.md (TDD,
"what" tests, the oracle rules, docs) as the standards document.

- **violation** — the docs said cleanup runs "only when the edit left dead or
  orphaned structure", but the check covers the whole edited creature —
  evidence: `neat-core/src/target_removal.rs` — reason: fixed in this diff. The
  module doc, the field docs and the AGENTS.md entry now describe the
  whole-creature check, and
  `pre_existing_dead_structure_is_cleaned_and_reported_with_the_removal` tests
  it.
- **violation** — the `NonFiniteWeight` refusal had no test — evidence:
  `neat-core/src/target_removal.rs` — reason: fixed in this diff, by
  `a_non_finite_bypass_weight_is_refused_not_dropped` with a finite control.
- **clean** — areas checked and found compliant:
  - tests are "what" tests whose expected values are derived by hand;
  - the forward-pass oracle does not share the code under test;
  - the existing core edits, zero prune and compaction are reused rather than
    copied;
  - the API change only adds items;
  - the input creature is left unchanged;
  - the ownership fence holds;
  - no unsafe, SIMD or wasm cfg is touched;
  - errors are typed and implement `source`.

## Test Plan

- Added `neat-core/tests/target_removal.rs`, 10 tests:
  - mean ablation folds the mean onto the downstream bias, and leaves clean
    structure alone (`cleaned == false`, `creature == edited`);
  - the cascade through an upstream chain left without an outlet, checking the
    order of `removed_neurons`;
  - an existing exact-zero parallel synapse is pruned;
  - identity collapse produces the bypass weight and bias fold, with forward
    outputs equal before and after;
  - an orphan left by the ablation is folded, with a constant output of 25.75;
  - dead structure already in the creature is cleaned and reported;
  - a non-finite bypass weight is refused, with a finite control;
  - the same refusal when an unrelated frozen exact-zero edge makes the zero
    prune decline its whole result (`NonFiniteWeight(1)`), with a finite control
    where the removal succeeds and the frozen edge survives; the refusal counts
    non-finite weights on the edited creature itself, not the pruner's repair
    counter;
  - a non-finite mean is refused, with a finite control;
  - collapsing a non-hidden target is refused, with a hidden control.
- Added two tests to `neat-core/tests/creature_width_allocations.rs`: an
  oversized declared input (1,000,000 and 4,000,000) is refused by
  `remove_by_mean_ablation` as `InvalidWidth(TooManyNodes)` with a cost that does
  not follow the declared width, and a supported-width control completes the
  removal. Deleting the `validate_creature_width` call turns the first red.
- No existing test was edited.
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean, and
  `cargo test -p neat-core --test target_removal` passed 10 of 10.
- `./quality.sh < /dev/null` passed (exit 0) on the first commit and again on
  the earlier code head (6ada477), before the frozen-edge fix; it was not re-run
  on the final head (targeted checks only: rustfmt, clippy, the test file).
- Not done:
  - I did not port the rest of the consumer test suites (Rebase's
    constant-support and idempotence tests, Ockham's `core_cleanup` and frozen
    cases). They test caller policy or core rules that already have their own
    tests.
  - No test covers the `TargetRemovalError::Cleanup` path, because I found no
    input that passes both edits and then fails PostPrune.
