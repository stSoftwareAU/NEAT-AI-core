## Summary

Ports TypeScript `mergeRedundantConstants` to `neat-core` as
`merge_redundant_constants` (`neat-core/src/compact_constant_merge.rs`) and runs
it as step 5 of `compact_creature`'s safe pass, after `fold_constants` and
before `merge_parallel_bridges`, the order the frozen `buildSafeCompact` uses.
Constants the fold cannot absorb, which are those feeding aggregate consumers,
are re-pointed at up to three canonical bias-1 constants (`constant-0`,
`constant-1` and `constant-2`). Each bias moves onto the weight, so `b · w`
becomes `1 · (w · b)`. Of the 25 frozen TypeScript captures, 24 now match
TypeScript structurally, up from 20. The remaining one,
`constant_merge_surplus`, differs for a stated exact reason and is pinned in a
test. This builds on #812 and #813. Several parts of the issue remain (see
Acceptance Criteria). Part of #779.

## Spec

### Intent and Rationale

- After #813, all five captures that still differed from TypeScript traced to
  the unported constant merge, so it is ported next. Each port is proved against
  its own frozen captures: `compact_legacy_constants.json` for the primitive on
  its own, and `compact_legacy.json` for the safe pass.
- The rule is a separate primitive, and `compact_creature` only calls it, so the
  entry point still adds no rewrite of its own.

### Essential Design Decisions

- Grouping follows `ConstantMerge.ts`. An `IF` consumer sums per role, with an
  untyped edge read as positive. An additive consumer sums the edges that share
  a role. Other aggregates take one edge per synapse. Each consumer has at most
  three slots and keeps its surplus constants. A non-finite product is left
  alone and uses no slot.
- There are three deliberate departures, all stricter than TypeScript and
  recorded in the module doc and in the `RELEASING.md` `0.25.0` entry. First, a
  `MEAN` consumer, or one whose squash core cannot parse, takes one edge per
  synapse: TypeScript's aggregate list lacks `MEAN`, and summing two of its
  edges would change the average. Second, a contribution guard judges the `f32`
  value the forward pass forms at the consumer (`ConsumerView`), not the merged
  group alone. For an `IF` that is the condition and each arm plus the `IF`'s
  bias, each summed from `0`. For any other non-aggregate consumer it is one
  sum that starts at its bias and adds every role group's terms in compiled
  order, as the forward pass does, because `(bias + a) + b` is not
  `(a + b) + bias` in `f32`. A consumer with four or more inbound synapses
  (before or after the merge) is summed by a vector kernel whose order differs by
  target, so a merge there is accepted only when the sign is the same under every
  `f32` summation order: the exact sum must lie outside the error bound of the
  terms, which refuses an exact cancellation. Terms from existing canonical
  constants count. A group merges only
  when every value is finite before and after, the condition selects the same
  branch, and each arm or additive sum keeps its zero-ness and sign, because it
  may feed an `IF` condition one hop downstream. An aggregate consumer reads each
  edge on its own, so the group's own term is judged the same way. Without the
  guard, two terms that sum to exactly `0` in `f32` but to `5.55e-17` in `f64`
  flipped the output from 1.1 to 0.6, in a condition or in an arm feeding a
  condition; a group whose sum cancels the consumer's bias exactly, but is one
  ulp off after the merge, flipped it the same way; and a group that overflows
  `f32` while its `f64` sum stays finite moved the output off the forward pass's
  clamp. TypeScript instead discards such a result through
  `verifyExactBehaviour`, which `compact_creature` ports as the Issue #814
  probe and runs after the safe pass. The guard reads only constant-sourced
  terms, so it cannot see an `f32` reordering against a record-dependent term:
  that residual is the sign boundary the forward pass itself has. The guard
  also judges one consumer. A value that stays equal in zero-ness and sign there
  can still move an `IF` condition two or more hops downstream, so
  `merge_redundant_constants` called on its own is exact to that one hop only,
  and `Safe` relies on the #814 probe, which discards such a result, for the
  rest. Third, an existing canonical constant is reused only when it is a
  `constant` with bias exactly `1`. The rewrite moves the bias onto the weight,
  so it assumes the target emits 1; TypeScript assumes that without checking.
  A canonical slot held by any other neuron (another bias, a non-finite bias,
  or a non-constant) counts as taken, so the group uses the next free slot or
  keeps its constants. Without that, `constant-0` at bias `2.0` beside a
  `MAXIMUM` moved the output from 2.5 to 3.0 at x = 0.
- `constant_merge_surplus` is recorded in `KNOWN_DIVERGENCES`, not as an
  unported rule. The merge alone gives the TypeScript `after`. The existing Rust
  `cleanup_creature` (step 10) then also removes `const-d`. That removal is
  exact, because its term (0.225) into the `MAXIMUM` is always below
  `constant-2`'s 2.4.
- The change is signalled as breaking (`feat(compact)!`, plus a
  `BREAKING CHANGE:` footer). `CompactRule` gains `ConstantMerge`, with the wire
  name `constantMerge`, and is not `#[non_exhaustive]`. Separately, `Safe`
  rewrites these creatures differently, although their outputs do not change.

### Undiscoverable Facts

- The frozen source was read from the NEAT-AI checkout at
  `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`: `src/compact/ConstantMerge.ts` and
  the step order in `src/compact/CompactCreature.ts`.
- `CreatureExport` has no `frozen` or tag fields, so the frozen capture
  (`frozen` in `compact_legacy_constants.json`) cannot be expressed natively and
  is skipped, with that reason in the test.
- The worker's periodic snapshots (`9d4c294`, `4a8418b`) committed the code. The
  empty commit after them carries the breaking-change subject and footer,
  because `scripts/detect-breaking.sh` reads commit messages. It returns `true`
  for `e16c55f..HEAD`.

## Evidence

Backend library change only, with no UI.

```mermaid
flowchart LR
    B["bypass_complement"] --> I["collapse_constant_if"] --> F["fold_constants"] --> K["merge_redundant_constants (new)"] --> M["merge_parallel_bridges"] --> S["simplify_large_weights"] --> Z["prune_zero_weight_synapses"] --> C["cleanup_creature"]
```

- The golden replay is now
  `neat-core/tests/compact_creature.rs::structure_matches_typescript_except_for_the_known_divergences`.
  It requires every capture to match except the single `KNOWN_DIVERGENCES`
  entry. The test
  `constant_merge_surplus_diverges_only_through_the_cleanup_removal` pins that
  entry's reason: the merge pass alone matches, and Cleanup removes exactly
  `["const-d"]`.
- `every_capture_answers_the_probes_the_typescript_recorded` is unchanged, and
  it still passes for all 25 captures.

## Acceptance Criteria

- **missing** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — reason: there is still no
  trace-dependent (`compactUnused`) mode. The safe mode also still lacks the
  IDENTITY chain fold and the backward-synapse removal. The role-typed `IF`
  exactness probe is already ported (Issue #814) and is not part of this gap.
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reason: the adapters belong in NEAT-AI and NEAT-AI-Ockham. This
  repository's manifests do not declare those repositories, and this run cannot
  write to them.
- **missing** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — reason: the captures run natively only. This host has
  no `wasm32-unknown-unknown` target, and no Ockham fixtures were run.
- **missing** — scorer original-vs-candidate non-regression — reason: no scorer
  comparison was run. It needs the frozen scorer checkout that
  `scripts/benchmark_compaction_scorer.py` drives.
- **missing** — deadlines and large-creature performance — reason: there is no
  deadline option yet. `compact_creature_large` passes, but the bench timings in
  `docs/research/compaction-native-api.md` were not re-measured for this step.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reason: `release.yml` cuts the release on merge. The
  published bundle has not been checked, and no family CI was run.

## Test Plan

- Added `neat-core/tests/compact_constant_merge.rs` (26 tests).
  - Five tests replay frozen captures against the TypeScript `after` and its
    reported counts:
    `if_roles_gives_each_role_one_canonical_constant_matching_typescript`,
    `same_role_sums_one_role_into_one_edge_matching_typescript`,
    `maximum_slots_retains_the_surplus_constant_matching_typescript`,
    `reuse_slot_keeps_the_existing_canonical_constant_matching_typescript`, and
    `fixpoint_reaches_the_typescript_result_and_a_second_run_is_identical`. Each
    also compares `compile_creature` + `activate` outputs before and after the
    merge.
  - Twenty-one focused tests use literal expected values:
    - `a_mean_consumer_keeps_one_canonical_edge_per_constant_and_its_output`;
    - `a_non_finite_combined_weight_leaves_the_creature_unchanged`, with its
      allowed control `a_finite_combined_weight_on_the_same_shape_merges`. The
      control's constant moved from bias `1e300` to `1e30`, because `1e300` is
      not finite in `f32` and the guard now refuses it; `1e30 * 0.5` is finite
      in both;
    - `a_creature_without_candidate_constants_comes_back_equal_with_its_memetic_record`;
    - `a_rewrite_drops_the_memetic_record`;
    - `a_fourth_constant_into_a_maximum_consumer_is_retained_with_its_bias`;
    - `a_condition_sum_that_rounds_to_zero_in_f32_is_left_unmerged`, with its
      allowed control
      `a_condition_sum_that_is_clearly_non_zero_merges_into_one_condition_edge`;
    - `an_if_arm_that_sums_to_zero_in_f32_is_left_unmerged`, with its allowed
      control `an_if_arm_with_a_clearly_non_zero_sum_still_merges`: an `IF`
      arm feeding another `IF`'s condition, output 1.1 at x = 0.5;
    - `an_additive_group_that_sums_to_zero_in_f32_is_left_unmerged`: the same
      split through typed same-role edges into an IDENTITY hidden;
    - `an_if_arm_that_cancels_against_the_if_bias_in_f32_is_left_unmerged`, with
      its allowed control
      `an_if_arm_whose_bias_leaves_a_clearly_non_zero_value_still_merges`: the
      arm is `0.1f32 + f32(0.1 * 1.3)` and the `IF`'s bias negates it, so the
      value is exactly 0 (output 1.1 at x = 0.5, 4.1 at x = 2.0) and the merged
      term would leave `1.49e-8` (0.6 and 2.1);
    - `an_additive_group_that_cancels_against_the_consumer_bias_in_f32_is_left_unmerged`:
      the same cancellation through an IDENTITY hidden;
    - `an_if_arm_that_overflows_f32_but_not_f64_is_left_unmerged`: biases `2e19`
      and `-1e19` at weight `2e19`, `+inf` in `f32` and `2e38` in `f64`;
    - `an_additive_sum_is_judged_with_the_bias_first_as_the_forward_pass_forms_it`:
      `h` (bias -0.5) fed by constants `0.1 * 2.3` and `0.3 * 0.9` reads
      `+2.98e-8` bias-first, so `if-0` takes its positive arm (0.6 at x = 0.5,
      2.1 at x = 2.0); summed bias-last it is exactly 0 and the merge would give
      1.1 and 4.1;
    - `an_additive_sum_that_a_vector_kernel_could_order_either_way_is_left_unmerged`,
      with its allowed control
      `an_additive_sum_a_vector_kernel_cannot_flip_still_merges`: four inbound
      synapses and a sum of about `+1.9e-7`, inside the error bound of the
      terms, so no summation order is proved to agree;
    - `an_additive_sum_that_overflows_f32_in_the_forward_pass_order_is_left_unmerged`:
      bias `1e38` plus two `1.7e19 * 1.7e19` terms of opposite sign. The forward
      pass reaches `+inf` and clamps it; the bias-last guard saw `1e38` before and
      after and accepted;
    - `an_existing_canonical_constant_that_does_not_emit_one_is_not_reused`, with
      its allowed control
      `an_existing_canonical_constant_that_emits_one_is_still_reused`:
      `constant-0` at bias `2.0` feeds the output, `c1` (bias `0.5`) feeds a
      `MAXIMUM` beside the input. The outputs are 2.5 at x = 0 and 2.75 at
      x = 0.75, and reusing `constant-0` at weight `0.5` would make the `MAXIMUM`
      read `1.0` and move both to 3.0. The refusal test keeps the
      outputs and leaves `constant-0` at bias `2.0` with no edge into the
      `MAXIMUM`. The control, at bias `1.0`, reuses `constant-0` at weight `0.5`
      and holds its outputs (1.5 and 1.75).
- TDD: the new suites first failed to compile, because nothing they import
  existed yet. `a_condition_sum_that_rounds_to_zero_in_f32_is_left_unmerged`
  failed (`!merged.changed()`) before the guard existed. Review of the first
  head found the guard covered `condition` groups only; the arm and additive
  tests above, and
  `compact_creature.rs::an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
  (output 1.1 at x = 0.5, 4.1 at x = 2.0 through `compact_creature` Safe), were
  written against that head and went red (0.6 and 2.1) before the guard was
  widened to every group. Review of the second head found the guard still judged
  the group alone and accepted an infinite term. The three tests for the bias
  cancellation, the additive cancellation and the `f32` overflow, and
  `compact_creature.rs::an_if_arm_that_cancels_against_the_if_bias_in_f32_keeps_the_original_output_in_safe_mode`,
  were written against that head. The three `merge_redundant_constants` tests
  failed on `!merged.changed()` before the guard judged the consumer's value.
  A first guard that required strict `f32` equality also refused the allowed
  control, so the guard compares the branch or the sign instead. Review of the
  third head found the additive value was summed bias-last and ignored the
  vector kernel. The three tests above were written against that head and the
  first and third failed on `!merged.changed()`; the kernel test failed with the
  vector-kernel path disabled (see the mutation checks). Review of the fourth
  head found an existing canonical constant was reused whatever its bias. The
  refusal test `an_existing_canonical_constant_that_does_not_emit_one_is_not_reused`
  and
  `compact_creature.rs::an_existing_canonical_constant_that_does_not_emit_one_keeps_the_output_in_safe_mode`
  were written against that head and went red (the second at its output assertion
  after the merge) with the slot check disabled. In the Safe test
  `constant-0` also feeds a second `MAXIMUM` `m2`, because otherwise
  `fold_constants` absorbs it into the output bias first and the merge never
  reaches the slot.
- Edited `neat-core/tests/compact_creature.rs`:
  - The `NOT_PORTED` table, whose five entries were all constant merge, was
    replaced by `KNOWN_DIVERGENCES` with one entry, and the golden test was
    renamed to match. Its assertion is unchanged: the mismatch list must equal
    the table. The four captures that left the table must now match TypeScript
    exactly.
  - Added `an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`,
    `an_if_arm_that_cancels_against_the_if_bias_in_f32_keeps_the_original_output_in_safe_mode`,
    `constant_merge_surplus_diverges_only_through_the_cleanup_removal`, a
    `ConstantMerge` wire-name assertion, and
    `two_constants_feeding_an_if_roles_merge_into_canonical_slots_in_safe_mode`,
    and `an_additive_sum_formed_bias_first_keeps_the_original_output_in_safe_mode`
    (output 0.6 at x = 0.5, 2.1 at x = 2.0 through `compact_creature` Safe), and
    `an_existing_canonical_constant_that_does_not_emit_one_keeps_the_output_in_safe_mode`
    (outputs 2.5 at x = 0 and 2.75 at x = 0.75 through `compact_creature` Safe).
  - No behaviour assertion was removed. The existing
    `a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
    is unedited: it went red on the first port and green once the condition
    guard was added.
- On the final head,
  `cargo test -p neat-core --test compact_constant_merge --test compact_creature --test compact_creature_json --test compact_creature_large --test compact_if_collapse --test compact_legacy_constants`
  passed, with 26, 33, 22, 5, 14 and 1 tests.
- Mutation check for the guard, re-run on the head: making
  `ConsumerView::preserved` return `true` turns nine tests in
  `compact_constant_merge.rs` red:
  `a_condition_sum_that_rounds_to_zero_in_f32_is_left_unmerged`,
  `an_if_arm_that_sums_to_zero_in_f32_is_left_unmerged`,
  `an_additive_group_that_sums_to_zero_in_f32_is_left_unmerged`,
  `an_if_arm_that_cancels_against_the_if_bias_in_f32_is_left_unmerged`,
  `an_additive_group_that_cancels_against_the_consumer_bias_in_f32_is_left_unmerged`,
  `an_if_arm_that_overflows_f32_but_not_f64_is_left_unmerged`,
  `an_additive_sum_is_judged_with_the_bias_first_as_the_forward_pass_forms_it`,
  `an_additive_sum_that_overflows_f32_in_the_forward_pass_order_is_left_unmerged`
  and
  `an_additive_sum_that_a_vector_kernel_could_order_either_way_is_left_unmerged`.
  It turns **no** test in `compact_creature.rs` red. Since the Develop merge
  brought in the #814 probe, the probe discards a `Safe` result whose outputs
  move and returns the input as a no-op, so the Safe tests for the guard
  (`a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`,
  `an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`,
  `an_if_arm_that_cancels_against_the_if_bias_in_f32_keeps_the_original_output_in_safe_mode`
  and
  `an_additive_sum_formed_bias_first_keeps_the_original_output_in_safe_mode`)
  now pin the combined result of the guard and the probe, not the guard. Only
  `compact_constant_merge.rs` pins the guard. The mutation was reverted. The
  earlier bias-last and four-synapse mutations were not re-run on the head: the
  `preserved` mutation above covers the three tests they named in
  `compact_constant_merge.rs`.
- Mutation check for the canonical-slot rule: with the unusable-slot filter
  disabled, `an_existing_canonical_constant_that_does_not_emit_one_is_not_reused`
  and
  `compact_creature.rs::an_existing_canonical_constant_that_does_not_emit_one_keeps_the_output_in_safe_mode`
  both go red. It was reverted.
- `./quality.sh < /dev/null` passed (exit 0) on the final tree. Earlier runs
  failed and were fixed: codespell flagged a misspelling of "unparsable", and
  rustdoc rejected a link to a private item.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the target is not installed. Also not run:
  `scripts/check-downstream-consumers.sh`, because the consumers are not checked
  out here; the `downstream-consumers` CI job runs it.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
