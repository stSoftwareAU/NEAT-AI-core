## Summary

Ports the last two TypeScript `buildSafeCompact` steps that `compact_creature`
did not compose, so `CompactMode::Safe` now runs every step of the frozen
pipeline (revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`):

- step 2, the IDENTITY chain fold, as `fold_identity_chain`
  (`neat-core/src/compact_identity_chain.rs`);
- step 7, `removeBackwardSynapses`, as `remove_backward_synapses`
  (`neat-core/src/compact_backward_synapse.rs`), run only when `feedback_loop`
  is `false`.

`CompactRule` gains `IdentityChainFold` and `BackwardSynapseRemoval`.

The same branch adds the two missing contracts to the entry point:

- `CompactMode::TraceDependent(TraceDependentPass)` is `compactUnused`. It runs
  `choose_unused_neuron` over the caller's traces, visit order and plank
  constant, then `remove_neuron` with the caller's unity slots, the UUID for a
  new unity constant, and the reconnect draws. It records one
  `unusedNeuronRemoval` step, and `CompactReport::unity_constant` names any
  unity constant the removal added. The JSON ABI (`compact_creature_json`, the
  WASM export) accepts `"mode": "traceDependent"` with a `traceDependent` block.
- `compact_creature_until(creature, &options, expired)` adds a deadline.
  `expired` is consulted before every rule. Once it answers `true`, the pass
  returns `CompactError::DeadlineExceeded { steps_completed }` and no creature.

This builds on #812, #813 and #816. Several parts of the issue still remain (see
Acceptance Criteria). Part of #779.

## Spec

### Intent and Rationale

- The previous summary listed both steps as the reason the safe mode was not yet
  TypeScript-equivalent. Each is a separate primitive, and `compact_creature`
  only calls it, so the entry point still adds no rewrite of its own.
- Each port is proved against its own frozen captures: the `identity_chain`
  behaviour capture (`compact_legacy_behaviour.json`), and the `backward_repair`
  and `forward_noop` helper captures (`compact_legacy_helpers.json`).

### Essential Design Decisions

- **One fold per call.** The chain fold folds at most one relay per call. The
  TypeScript loop `break`s after the first fold (its comment says "restart", but
  it does not restart), and the `identity_chain` capture shows exactly one relay
  removed. Its guards are the TypeScript ones: a hidden neuron with one inbound
  and one outbound synapse, both untyped; a listed IDENTITY source (an
  observation input is not listed, so a relay fed straight by an input is not
  folded); a non-aggregate consumer; no self loop; no untyped source-to-consumer
  edge already present. A non-finite merged weight or consumer bias is skipped
  and leaves the creature unchanged, where TypeScript asserts and throws.
- **Chain fold departures.** The chain fold has three guards stricter than
  TypeScript:
  - Source, relay and consumer must be listed in that order. This is the #815
    back-edge boundary.
  - A relay or consumer that reaches an `IF` condition is not folded.
    `reaches_if_condition` from `fold_constants` is reused (#814), because
    `w_out·(b + w_in·x)` and `(w_in·w_out)·x + w_out·b` can differ by an `f32`
    ulp at a selector's zero.
  - A relay or consumer that is, or reaches, a neuron with a discontinuous
    squash is not folded. The set is `SquashType::is_discontinuous`, the one home
    of the list: `STEP` and `BIPOLAR` (jump at `x > 0`), `StdInverse` (+1e10 /
    -1e10 at zero), `Exponential` (capped from 36), `LogSigmoid` (capped from
    -709) and `TAN` (clamp swing across its asymptote). The same ulp can move the
    output across the jump, and the exactness probe does not run for them in
    TypeScript. `reaches_discontinuous_squash` (in `compact_constant_fold.rs`)
    seeds the same backward walk as `reaches_if_condition` with those neurons.
    Widening the predicate also widens the `fold_constants` guard and the
    exactness-probe trigger, which read it too (Issue #820). `Softplus` is left
    out: its output range clamps both sides of its jump to 100.
- **Backward removal.** The rule is TypeScript's: strict `from > to` by listing
  position, so a self loop is kept and an input is never backward. It is exact
  only under stateless activation, which `feedback_loop: false` declares: a
  backward edge reads 0 on a reset network, and a `w·0` term changes no sum. It
  has three guards stricter than TypeScript. It keeps a backward edge into an
  aggregate target, or into a missing or unparsable squash, because an aggregate
  reads that 0 on its own (`MAXIMUM(-1, 0)` is 0, `MAXIMUM(-1)` is -1). It keeps
  a non-finite weight, because `inf·0` is NaN. And it keeps the first inbound of
  an output that would otherwise lose them all.
- **Trace-dependent mode runs no safe rule.** TypeScript's `compactUnused` is a
  separate pass from `buildSafeCompact`, so the mode composes only the choice
  and the removal. Every value TypeScript drew from the run (the traces, the
  shuffle, `Math.random` reconnect draws, the minted UUID) is a field of
  `TraceDependentPass`, so the pass is deterministic. Too few draws is the typed
  `ReconnectDrawsExhausted` error, not a reconnect from an invented input.
- **The deadline is a closure.** `Instant::now` panics on
  `wasm32-unknown-unknown`, so the host supplies the clock. A deadline that
  expires returns no creature, so the caller keeps its original. The JSON ABI
  carries no deadline, because a synchronous WASM call cannot be interrupted.
  `DEADLINE_EXCEEDED` is mapped, but it cannot be reached over the wire.
- **Breaking signal.** The change is signalled as breaking (`feat(compact)!`
  plus a `BREAKING CHANGE:` footer, and a `0.26.0` entry in `RELEASING.md`).
  `CompactRule` is not `#[non_exhaustive]`, and `Safe` now rewrites these
  creatures differently. The trace-dependent mode and the deadline add enum
  variants and the `CompactReport::unity_constant` field, which are breaking in
  the same release. A GitHub code search for `CompactOptions` in `stSoftwareAU`
  found it only in this repository, so no registered consumer constructs these
  types yet.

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

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — evidence:
  `CompactMode::{Safe, Aggressive, PostPrune, TraceDependent(TraceDependentPass)}`
  in `neat-core/src/compact_creature.rs`;
  `neat-core/tests/compact_legacy_unused.rs::frozen_compact_unused_captures_replay_through_the_trace_dependent_mode`
  — reviewer: met
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reviewer: missing — reason: the adapters belong in NEAT-AI and
  NEAT-AI-Ockham, neither is checked out here, and this run cannot write to
  them.
- **partial** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — evidence:
  `neat-core/tests/compact_legacy_unused.rs::frozen_compact_unused_captures_replay_through_the_trace_dependent_mode`
  and the existing `compact_creature.rs` capture sweeps — reviewer: partial —
  reason: the frozen TS captures run natively and through
  `compact_creature_json`, but the built WASM export is never executed (no
  wasm32 target on this host), and no Ockham fixture goes through
  `compact_creature`.
- **missing** — scorer original-vs-candidate non-regression — reviewer: missing
  — reason: no scorer comparison was run. It needs the frozen scorer checkout
  that `scripts/benchmark_compaction_scorer.py` drives, and none is available
  here.
- **partial** — deadlines and large-creature performance — evidence:
  `neat-core/tests/compact_creature.rs::a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it`,
  `docs/research/compaction-native-api.md` (re-measured timings) — reviewer:
  partial — reason: the deadline is native only and is checked only between
  rules, and the JSON/WASM ABI has none. The re-measured bench is 2.5–5.5×
  slower than the recorded baseline, and that regression is not yet explained.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reviewer: missing — reason: this release is breaking
  (`0.26.0`), not additive. `release.yml` cuts it on merge, and no published
  artifact or family CI has been checked.

## Test Plan

- Added `neat-core/tests/compact_identity_chain.rs` (19 tests):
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
    - `a_threshold_consumer_is_not_folded_so_its_output_at_zero_is_kept`: the
      reviewer's fixture (relay bias 0.1, output bias -0.3, weights 1, 2, 3)
      with a STEP and a BIPOLAR output, refused; IDENTITY and TANH consumers
      are the controls that fold.
    - `a_consumer_that_feeds_a_threshold_neuron_is_not_folded`: STEP and BIPOLAR
      one edge past the consumer, with an IDENTITY control.
    - `a_std_inverse_consumer_is_not_folded_so_its_output_at_zero_is_kept`: the
      reviewer's fixture (relay bias -0.1, output bias 0.3, weights 1, 2, 3),
      refused, output at x = 0 stays 1e10 (the f32 sum is exactly 0; the folded
      f64 bias is -5.55e-17 and would give -1e10). IDENTITY control folds.
    - `an_exponential_consumer_is_not_folded_so_its_cap_is_not_crossed` (relay
      and output bias 3.6, `w_out` 9) and
      `a_log_sigmoid_consumer_is_not_folded_so_its_cap_is_not_crossed` (relay
      bias -64.6, output bias -127.6, `w_out` 9), each with an IDENTITY control.
    - `a_tan_consumer_is_not_folded_so_it_stays_on_its_side_of_the_asymptote`:
      refused, IDENTITY control folds. No f32 trigger was built for `TAN`; the
      guard follows the reviewer's reading of the clamp swing.
    - `a_consumer_that_feeds_a_std_inverse_neuron_is_not_folded`: StdInverse,
      Exponential, LogSigmoid and TAN one edge past the consumer, with an
      IDENTITY control.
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
  - `the_identity_chain_capture_folds_through_safe_compaction`: `Changed`, steps
    exactly `["identityChainFold"]`, and the TypeScript candidate structure.
  - `safe_compaction_does_not_fold_a_relay_into_a_step_consumer`: Safe mode
    leaves the reviewer's STEP fixture alone and its output at x = 0 stays 0,
    paired with an IDENTITY consumer that still folds. Mutation: disabling the
    threshold guard turned it red, and the mutation was reverted.
  - `safe_compaction_does_not_fold_a_relay_into_a_std_inverse_consumer`: Safe
    mode leaves the StdInverse fixture alone, the output at x = 0 stays 1e10
    before and after, with an IDENTITY control that still folds. Mutation:
    narrowing `is_discontinuous` back to STEP and BIPOLAR turned it red, and the
    five new `compact_identity_chain` tests red as well; the mutation was
    reverted.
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
- Targeted runs on the final code passed: `compact_identity_chain` (19),
  `compact_backward_synapse` (10), `compact_creature` (49),
  `compact_creature_json` (22), `compact_creature_large` (5),
  `compact_constant_fold` (18), `compact_zero_weight` (10), `prune_cleanup`
  (52), `compact_legacy_behaviour` (2), `compact_legacy_helpers` (1), and the
  `compact` doctests (12).
  `cargo clippy -p neat-core --all-targets -- -D warnings` was clean.
- `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!") on
  the final code tree.
- Trace-dependent mode and deadline (this pass):
  - `frozen_compact_unused_captures_replay_through_the_trace_dependent_mode`
    replays all fourteen frozen TypeScript `compactUnused` captures through
    `CompactMode::TraceDependent`, natively and through `compact_creature_json`.
    For each capture it checks the captured creature bit for bit, the single
    `unusedNeuronRemoval` step, the unity constant, and `NoOp` where the capture
    chose nothing. The oracle is the TypeScript capture, not the primitives.
    Mutation: folding `choice.activation * 0.5` turned the test red, and the
    mutation was reverted.
  - `a_trace_dependent_removal_with_too_few_draws_is_refused` (native
    `ReconnectDrawsExhausted` and JSON `RECONNECT_DRAWS_EXHAUSTED`), paired with
    the full-draws control.
  - `the_trace_dependent_block_and_its_mode_need_each_other` (malformed both
    ways, with an allowed control, plus `UNUSED_CHOICE_REFUSED`).
  - `a_deadline_that_never_expires_matches_the_typescript_captures` runs
    `compact_creature_until(.., || false)` over all 25 safe captures and checks
    each result against the frozen TypeScript `after` structure and recorded
    probe outputs; only the `KNOWN_DIVERGENCES` entry may differ. The oracle is
    the capture, not `compact_creature`, which is a wrapper over the function
    under test.
  - `an_expired_deadline_returns_no_creature_in_any_mode` covers all four modes.
  - `a_deadline_expiring_mid_pass_counts_the_steps_completed_before_it` checks,
    for every stop point k, that expiring before rule k reports the number of
    full-report steps whose rule comes before k in the documented order. It
    asserts no count of clock reads. The boundary k = 10 (expiring only after the
    last rule) returns `Ok` with a report equal to the full one.
    Mutation: dropping the check before `fold_constants` turned the test red,
    and the mutation was reverted.
  - `a_refused_neuron_removal_is_reported_not_swallowed` in
    `compact_legacy_unused.rs` drives `CompactError::NeuronRemoval` with a unity
    slot that names no neuron and with a `unityUuid` that names a listed neuron.
    Each asserts the native error naming the UUID and the JSON reason
    `NEURON_REMOVAL_REFUSED`, paired with a valid control that removes.
    Mutation: swallowing the error (`removal.ok().flatten()`) turned the test
    red, and the mutation was reverted.
  - The tests were written alongside the code, not ahead of it, so there is no
    red run before implementation. The mutations above are the evidence that
    the tests can fail.
  - Re-run on the final tree: `compact_legacy_unused` (7), `compact_creature`
    (49), `compact_identity_chain` (19), `compact_creature_json` (22), `compact_creature_large` (5), the
    `compact` doctests (13), and `./quality.sh < /dev/null` (exit 0, "All
    quality checks passed!").
  - `cargo bench -p neat-core --bench compact_creature` was re-measured twice.
    The numbers and the unexplained regression are in
    `docs/research/compaction-native-api.md`.
- Merge with `Develop` (Issue #820, threshold squashes): `fold_constants` now
  guards every neuron that reaches an `IF` condition or a threshold squash. The
  identity-chain fold keeps its own two reachability sets, so
  `reaches_if_condition` and `reaches_discontinuous_squash` stay `pub(crate)` in
  `compact_constant_fold.rs`, and `fold_constants` takes their union (seeds from
  `is_discontinuous_neuron`). `compact_creature` runs the exactness probe for a
  role-typed `IF` or a discontinuous squash (`has_discontinuous_squash`). After the
  merge, `compact_creature` (49), `compact_constant_fold` (18),
  `compact_identity_chain` (19), `compact_backward_synapse` (10),
  `compact_if_collapse` (14) and the `compact` library tests (11) pass, and
  `cargo clippy --workspace --all-targets -- -D warnings` is clean. The full
  `./quality.sh` was not re-run after the merge.
- Review round (discontinuous squashes): `is_threshold` became
  `SquashType::is_discontinuous` and the chain fold, `fold_constants` and the
  exactness probe read it. `./quality.sh < /dev/null` passed (exit 0) on the
  final tree.
- Docs updated: the `compact_creature.rs` module doc and `feedback_loop` doc,
  the README #779 section, `docs/research/compaction-native-api.md` (rule table,
  departures, the traceDependent mode, request, response and reason list, a note that the large-creature timings were not re-measured, and
  the mermaid), and the `RELEASING.md` `0.26.0` entry.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the target is not installed; the change has no wasm-specific code. Also not
  run: `scripts/check-downstream-consumers.sh`, because the consumers are not
  checked out here; the `downstream-consumers` CI job runs it. In this pass an
  independent spec reviewer read the diff and the issue, and its verdicts are
  the `reviewer:` entries above. No standards reviewer ran.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
