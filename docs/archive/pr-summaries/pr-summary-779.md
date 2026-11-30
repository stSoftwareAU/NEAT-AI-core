## Summary

Ports the last two TypeScript `buildSafeCompact` steps that `compact_creature`
did not compose, so `CompactMode::Safe` now runs every step of the frozen
pipeline (revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`):

- step 2, the IDENTITY chain fold, as `fold_identity_chain`
  (`neat-core/src/compact_identity_chain.rs`);
- step 7, `removeBackwardSynapses`, as `remove_backward_synapses`
  (`neat-core/src/compact_backward_synapse.rs`), run only when
  `feedback_loop` is `false`.

`CompactRule` gains `IdentityChainFold` and `BackwardSynapseRemoval`. This builds
on #812, #813 and #816. Several parts of the issue still remain (see Acceptance
Criteria). Part of #779.

## Spec

### Intent and Rationale

- The previous summary listed both steps as the reason the safe mode was not
  yet TypeScript-equivalent. Each is a separate primitive, and
  `compact_creature` only calls it, so the entry point still adds no rewrite of
  its own.
- Each port is proved against its own frozen captures: the `identity_chain`
  behaviour capture (`compact_legacy_behaviour.json`), and the `backward_repair`
  and `forward_noop` helper captures (`compact_legacy_helpers.json`).

### Essential Design Decisions

- **One fold per call.** The chain fold folds at most one relay per call. The
  TypeScript loop `break`s after the first fold (its comment says "restart",
  but it does not restart), and the `identity_chain` capture shows exactly one
  relay removed. Its guards are the TypeScript ones: a hidden neuron with one
  inbound and one outbound synapse, both untyped; a listed IDENTITY source (an
  observation input is not listed, so a relay fed straight by an input is not
  folded); a non-aggregate consumer; no self loop; no untyped source-to-consumer
  edge already present. A non-finite merged weight or consumer bias is skipped
  and leaves the creature unchanged, where TypeScript asserts and throws.
- **Chain fold departures.** The chain fold has two guards stricter than
  TypeScript:
  - Source, relay and consumer must be listed in that order. This is the #815
    back-edge boundary.
  - A relay or consumer that reaches an `IF` condition is not folded.
    `reaches_if_condition` from `fold_constants` is reused (#814), because
    `w_out·(b + w_in·x)` and `(w_in·w_out)·x + w_out·b` can differ by an `f32`
    ulp at a selector's zero.
- **Backward removal.** The rule is TypeScript's: strict `from > to` by listing
  position, so a self loop is kept and an input is never backward. It is exact
  only under stateless activation, which `feedback_loop: false` declares: a
  backward edge reads 0 on a reset network, and a `w·0` term changes no sum. It
  has three guards stricter than TypeScript. It keeps a backward edge into an
  aggregate target, or into a missing or unparsable squash, because an
  aggregate reads that 0 on its own (`MAXIMUM(-1, 0)` is 0, `MAXIMUM(-1)` is
  -1). It keeps a non-finite weight, because `inf·0` is NaN. And it keeps the
  first inbound of an output that would otherwise lose them all.
- **Breaking signal.** The change is signalled as breaking (`feat(compact)!`
  plus a `BREAKING CHANGE:` footer, and a `0.26.0` entry in `RELEASING.md`).
  `CompactRule` is not `#[non_exhaustive]`, and `Safe` now rewrites these
  creatures differently.

### Undiscoverable Facts

- The frozen source was read from the NEAT-AI checkout at
  `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`: the chain loop in
  `src/compact/CompactCreature.ts` and `src/compact/RemoveBackwardSynapses.ts`.
  Every later `buildSafeCompact` step (simplify, zero-weight prune, orphan and
  dead-subgraph cleanup, the probe) was already composed.
- The worker's periodic snapshot (`ce50558`) committed the code. The summary
  commit carries the breaking-change subject and footer, because
  `scripts/detect-breaking.sh` reads commit messages.

## Evidence

Backend library change only, with no UI.

```mermaid
flowchart LR
    B["bypass_complement"] --> H["fold_identity_chain (new)"] --> I["collapse_constant_if"] --> F["fold_constants"] --> K["merge_redundant_constants"] --> M["merge_parallel_bridges"] --> R{"feedback_loop?"}
    R -- "false" --> W["remove_backward_synapses (new)"] --> S["simplify_large_weights"]
    R -- "true" --> S
    S --> Z["prune_zero_weight_synapses"] --> C["cleanup_creature"]
```

- `structure_matches_typescript_except_for_the_known_divergences` and
  `every_capture_answers_the_probes_the_typescript_recorded` in
  `neat-core/tests/compact_creature.rs` are unchanged and still pass for all 25
  captures. The `KNOWN_DIVERGENCES` table is unchanged.

## Acceptance Criteria

- **missing** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — reason: there is still no
  trace-dependent (`compactUnused`) mode. Safe, aggressive and post-prune exist,
  and Safe now composes every `buildSafeCompact` step.
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reason: the adapters belong in NEAT-AI and NEAT-AI-Ockham. This
  repository's manifests do not declare those repositories, and this run cannot
  write to them.
- **missing** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — reason: the captures run natively only. This host has
  no `wasm32-unknown-unknown` target (only `aarch64-unknown-linux-gnu` is
  installed), and no Ockham fixtures were run.
- **missing** — scorer original-vs-candidate non-regression — reason: no scorer
  comparison was run. It needs the frozen scorer checkout that
  `scripts/benchmark_compaction_scorer.py` drives.
- **missing** — deadlines and large-creature performance — reason: there is no
  deadline option yet. `compact_creature_large` passes, but the bench timings in
  `docs/research/compaction-native-api.md` were not re-measured with the two
  new steps.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reason: `release.yml` cuts the release on merge. The
  published bundle has not been checked, and no family CI was run.

## Test Plan

- Added `neat-core/tests/compact_identity_chain.rs` (12 tests):
  - `the_frozen_identity_chain_capture_folds_to_the_typescript_candidate`
    replays the capture. `id-b` is removed, the synapses are exactly
    `input-0→id-a 1.5` and `id-a→output-0 1.0` (`2 · 0.5`), the output bias
    stays 0.25, and the output at x = 0.5 is 1.0 before and after.
  - `a_relay_bias_lands_on_the_consumer` is the TypeScript #3840 case: relay
    bias -0.1 at `w_out` 1.1 adds -0.11 to the consumer.
  - `only_one_relay_folds_per_call` and `a_no_op_returns_the_input_unchanged`.
  - Refusals:
    - `a_logistic_relay_is_not_folded`
    - `a_typed_outbound_edge_is_not_folded`
    - `an_aggregate_consumer_is_not_folded`
    - `a_relay_fed_directly_by_an_input_is_not_folded`
    - `an_existing_untyped_edge_from_source_to_consumer_blocks_the_fold`
    - `a_relay_listed_after_its_consumer_is_not_folded`
    - `a_consumer_that_feeds_an_if_condition_is_not_folded`
    - `a_non_finite_merged_weight_leaves_the_creature_unchanged`
  - Each refusal is paired with an allowed case that folds. The non-finite case
    pairs `1e200·1e200` with a finite `1e200·0.5`.
- Added `neat-core/tests/compact_backward_synapse.rs` (10 tests):
  - `the_frozen_backward_repair_capture_loses_exactly_its_back_edge` and
    `the_frozen_forward_noop_capture_is_unchanged` match the captured
    `removedSynapses` (1 and 0) and the `after` synapse lists.
  - `stateless_outputs_are_unchanged_for_a_summing_target` and
    `survivors_keep_their_order`.
  - Refusals:
    - `a_back_edge_into_an_aggregate_target_is_kept`: the stateless MAXIMUM
      output is 0 and would become -1 if the edge were removed.
    - `a_back_edge_into_an_unparsable_squash_is_kept`
    - `a_back_edge_with_a_non_finite_weight_is_kept`
    - `the_last_inbound_of_an_output_is_kept`
    - `of_several_backward_inbounds_only_the_first_is_kept_for_an_output`
    - `a_self_loop_and_an_input_source_are_never_backward`
- Edited `neat-core/tests/compact_creature.rs`. No existing assertion was
  removed or changed. The new tests are:
  - `the_identity_chain_capture_folds_through_safe_compaction`: `Changed`,
    steps exactly `["identityChainFold"]`, and the TypeScript candidate
    structure.
  - `the_backward_repair_capture_loses_its_back_edge_when_not_in_a_feedback_loop`:
    steps exactly `["backwardSynapseRemoval"]`, and the back edge is gone.
  - `the_backward_repair_capture_keeps_its_back_edge_in_a_feedback_loop`, the
    allowed control with `feedback_loop: true`.
  - Wire-name assertions for both new variants in
    `each_rule_has_its_camel_case_wire_name`.
  - `parse_creature_json` was merged into the existing `use neat_core::{…}`
    list.
- TDD: the two pipeline tests above were written first and failed against the
  unported pipeline (`NoOp` where `Changed` was expected). They pass now. The
  feedback-loop control passed both before and after, as expected. The two new
  primitive suites could not compile before their modules existed, so they have
  no behavioural red run, and no per-guard mutation check was run.
- The first implementation of `fold_identity_chain` scanned every synapse for
  each hidden neuron, O(neurons × synapses). It now builds the inbound and
  outbound counts in one pass. Behaviour is unchanged, and the same tests pass.
- Targeted runs on the final code passed: `compact_identity_chain` (12),
  `compact_backward_synapse` (10), `compact_creature` (41),
  `compact_creature_json` (22), `compact_creature_large` (5),
  `compact_constant_fold` (14), `compact_zero_weight` (10), `prune_cleanup`
  (52), `compact_legacy_behaviour` (2), `compact_legacy_helpers` (1), and the
  `compact` doctests (12). `cargo clippy -p neat-core --all-targets -- -D warnings`
  was clean.
- `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!") on
  the final code tree.
- Docs updated: the `compact_creature.rs` module doc and `feedback_loop` doc,
  the README #779 section, `docs/research/compaction-native-api.md` (rule table,
  departures, a note that the large-creature timings were not re-measured, and
  the mermaid), and the `RELEASING.md` `0.26.0` entry.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the target is not installed; the change has no wasm-specific code. Also not
  run: `scripts/check-downstream-consumers.sh`, because the consumers are not
  checked out here; the `downstream-consumers` CI job runs it. No spec or
  standards reviewer ran, because the issue has no acceptance-criteria heading.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
