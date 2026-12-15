# PR summary — Issue #964: frozen topology in the host-driven rewrites

## Summary

#966 and #970 persisted `frozen` and made compaction, the prune paths, cleanup,
grafts, the narrow operations and the JSON narrow modes keep a frozen neuron or
synapse topology-fixed. Six public host-driven rewrites that compaction never
calls still rewrote frozen structure when called directly. This PR closes that
gap:

- `collapse_identity_target`, `merge_shared_signature_neurons`,
  `fold_observed_constants`, `drop_dominated_aggregate_inputs` (and
  `score_dominated_aggregate_inputs`) and `flatten_corpus_decided_ifs` check
  their result with `check_frozen_topology` and refuse with a new
  `FrozenTopology` variant of their own error type.
- `flatten_corpus_decided_ifs` checks the flatten before its cleanup and maps
  the cleanup's `CleanupError::FrozenTopology` to
  `CorpusIfError::FrozenTopology`, so the caller gets one answer.
- `propose_smooth_synapse_deletions` / `delete_smooth_synapse` use the shared
  `pinned_by_frozen` + `frozen_neuron_set` predicate, so a synapse's own
  `frozen` mark and a frozen source neuron are honoured as well as the tags.

- The single-rule compaction primitives called directly — `bypass_complement*`,
  `fold_identity_chain*`, `collapse_constant_if*`, `fold_constants*`,
  `merge_redundant_constants*`, `merge_parallel_bridges*`,
  `remove_backward_synapses`, `simplify_large_weights`,
  `prune_zero_weight_synapses*` — run through one new gate, `frozen_direct`
  (`compact_creature.rs`), with no signature change: the creature's struct marks
  are absorbed into the tags the rule sees, so the rule skips frozen candidates
  and still rewrites unrelated structure, and a result that would still break
  `check_frozen_topology` is declined whole (the rule's "changed nothing"
  result, caller tags restored). Compaction, `simplify_creature` and the
  `exactZero` mode call `pub(crate)` `*_unchecked` twins, so their narrowing
  under `frozen_gated` is unchanged.
- `aggressive_prune` pins every synapse `pinned_by_frozen` pins, beside the
  caller's indices.
- `fold_recorded_constant_f32` / `collapse_recorded_branches_f32` (which answer
  `()`) leave the creature as it was when the replay would break the rule.

`fold_traced_constants_indexed` works on index buffers with no creature or marks
(the host applies its packet), and the `discovery_compensation` row operations
return bias and weight writes only; neither rewrites a creature.

## Spec

### Intent and Rationale

- The issue says a frozen neuron is not removed, retyped or re-squashed and no
  synapse touching it is added or removed; a host calling these rewrites
  directly could still break that.
- Each rewrite asks the one owner, `check_frozen_topology`, on its result rather
  than restating the rule, matching how #970 gated the other entry points.

### Essential Design Decisions

- Refuse rather than narrow: these are single-target or whole-pass host calls,
  and a partial rewrite would hand back a candidate the host did not ask for.
- Smooth deletion keeps its `Option` signature: a frozen synapse is simply not
  eligible, through the predicate compaction's aggressive pass and
  `score_verified_prune` already share.
- The single-rule primitives return plain structs or `()`, so a refusal there is
  the unchanged result rather than an error: a new error would be a three-phase
  signature change across the registered consumers. Compaction keeps the raw
  result through `pub(crate)` `*_unchecked` twins, because it narrows a rewrite
  under `frozen_gated` instead of declining it whole.
- `frozen_direct` seeds the rule's tags from the struct marks first, so a rule
  that already skips a frozen candidate (`neighbourhood_frozen`) keeps rewriting
  the rest; declining whole is only the backstop.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f3eb61967930 — since
  2026-12-12T23:22:22Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **partially superseded**: #966 and #970
  (both merged) delivered the round trip and every entry point except those
  listed in their `missing`/`partial` entries; this PR implements that
  remainder.
- Downstream: NEAT-AI-Rebase `rebase/src/ockham.rs` and NEAT-AI-Ockham
  `ockham/src/collapse.rs` match `IdentityTargetError` with a wildcard arm, and
  NEAT-AI-Forests `forests/src/readout/dead.rs` handles
  `flatten_corpus_decided_ifs` errors through `to_string()`. A GitHub code
  search found no downstream use of the other changed error types.

## Evidence

Backend/library change; no UI files. Breaking change signalled with a
`BREAKING CHANGE:` footer and a `0.41.0` entry in `RELEASING.md`; `AGENTS.md`
"One frozen-topology rule" moves the six rewrites from "Not covered" to a
"Host-driven rewrites" bullet, and the single-rule primitives and recorded
replays to a "called directly" bullet; the `0.41.0` entry lists their behaviour
change (no signature change).

```mermaid
flowchart LR
    H["host call"] --> R["rewrite builds candidate"]
    R --> C{"check_frozen_topology(input, candidate)"}
    C -- ok --> OK["Ok(candidate)"]
    C -- break --> E["Err(XError::FrozenTopology)"]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — "do not remove it" — evidence:
  `neat-core/tests/frozen_direct_primitives.rs::complement_bypass_keeps_a_frozen_complement`,
  `::identity_chain_fold_keeps_a_frozen_relay`,
  `::constant_fold_keeps_a_frozen_constant_and_its_edge`,
  `::parallel_bridge_merge_keeps_a_frozen_bridge`,
  `::recorded_constant_replay_keeps_a_frozen_source`,
  `::recorded_branch_collapse_keeps_a_frozen_branch` — reviewer: met
- **met** — "do not change its squash or its type" — evidence:
  `neat-core/tests/frozen_direct_primitives.rs::constant_if_collapse_keeps_a_frozen_if_squash`,
  `::constant_if_collapse_with_tags_honours_a_struct_mark` — reviewer: met
- **met** — "do not add or remove a synapse that touches it" — evidence:
  `neat-core/tests/frozen_direct_primitives.rs::zero_weight_prune_keeps_a_synapse_into_a_frozen_neuron`,
  `::aggressive_prune_keeps_a_synapse_touching_a_frozen_neuron`,
  `::constant_merge_keeps_the_synapses_of_a_frozen_consumer` — reviewer: met
- **met** — "A frozen synapse keeps its endpoints and its role" — evidence:
  `neat-core/tests/frozen_direct_primitives.rs::backward_synapse_removal_keeps_a_frozen_backward_synapse`,
  `::constant_if_collapse_keeps_a_frozen_role_synapse`,
  `::zero_weight_prune_keeps_a_frozen_zero_synapse`,
  `::aggressive_prune_keeps_a_frozen_small_synapse` — reviewer: met

## Test Plan

- Added `neat-core/tests/frozen_host_rewrites.rs` (10 tests): for
  `collapse_identity_target`, `merge_shared_signature_neurons` and
  `fold_observed_constants`, a frozen-neuron refusal and a frozen-synapse
  refusal asserting the specific `FrozenTopology` variant, plus a positive
  control on the same fixture without the mark that rewrites; and
  `the_frozen_refusal_surfaces_through_score_observed_constants`.
- Added `neat-core/tests/frozen_host_scored_rewrites.rs` (9 tests): a frozen
  synapse and a frozen aggregate refused by `drop_dominated_aggregate_inputs`; a
  frozen `IF` refused by `flatten_corpus_decided_ifs`, and
  `a_frozen_dead_branch_feeder_is_refused_not_wrapped_as_cleanup` (only the
  cleanup cascade would remove it); smooth deletion skips a struct-marked
  synapse and a frozen source neuron; each with an unfrozen control.
- Red runs before implementation: both files failed to compile on the missing
  variants (`E0599`). Observed behavioural reds against old code:
  `a_struct_marked_synapse_is_neither_proposed_nor_deleted`,
  `a_frozen_source_neuron_keeps_its_outgoing_synapse`, and the two
  `fold_refuses_*` tests plus the `score_observed_constants` test (the old fold
  returned `Ok` with edge `input-0 -> h` dropped). The identity-collapse and
  signature-merge refusal tests were only observed red as compile errors.
- Added `neat-core/tests/frozen_direct_primitives.rs` (18 tests), grouped by the
  four criteria: for every single-rule primitive and both recorded replays, a
  positive control on the unfrozen fixture that rewrites, then the frozen
  fixture asserted kept by an oracle that reads the creature directly (neuron
  row, type, squash, mark, sorted `(from, to, role)` of touching synapses;
  frozen synapse endpoints, role, weight bits, mark) rather than calling
  `check_frozen_topology`. Includes the `_with_tags` variants with a struct mark
  and `constant_fold_still_folds_an_unrelated_constant_beside_a_frozen_one`.
- Red run: with `neat-core/src` reverted to the branch head, all 18 fail; with
  the change, all 18 pass. Mutation: disabling the decline branch in
  `frozen_direct` (`if false && breaks_frozen(…)`) turns 5 red (backward
  removal, large-weight simplification, parallel bridge, both zero-weight
  tests); the other 13 are held by the seeded tags. Mutation reverted.
- No existing test was edited; `cargo test --workspace` stayed green with the
  gate in place.
- `./quality.sh < /dev/null` passed (exit 0) on `99f2dc7`, including the full
  test suite, clippy, docs and release build. For the follow-up commit,
  `cargo fmt`, `cargo clippy --workspace --all-targets -D warnings` and
  `cargo test --workspace` were run; the worker re-runs `quality.sh`.

## Not checked

- The `downstream-consumers` gate was not run locally (the sibling checkouts are
  not present); the downstream assessment above comes from reading the
  consumers' `Develop` sources.
- `cargo check --target wasm32-unknown-unknown` was not run; no wasm-only code
  changed.
