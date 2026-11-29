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
- There are two deliberate departures, both stricter than TypeScript and
  recorded in the module doc and in the `RELEASING.md` `0.25.0` entry. First, a
  `MEAN` consumer, or one whose squash core cannot parse, takes one edge per
  synapse: TypeScript's aggregate list lacks `MEAN`, and summing two of its
  edges would change the average. Second, every group is checked against its
  `f32` forward-pass contribution (`contribution_preserved`). An `IF`
  `condition` group merges only when its contribution and the merged edge's
  select the same branch and both are finite. Any other group, such as an `IF`
  arm or an additive consumer's same-role edges, merges only when the two
  agree in zero-ness and sign and neither is `NaN`, because that group may feed
  an `IF` condition one hop downstream. Without that check, two terms that sum
  to exactly `0` in `f32` but to `5.55e-17` in `f64` flipped the output from
  1.1 to 0.6, whether the terms sat in a condition or in an arm feeding a
  condition. The existing test
  `a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
  went red until the condition check was added, and review found the arm case
  (below). TypeScript instead discards such a result through
  `verifyExactBehaviour`, which is not ported.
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
  IDENTITY chain fold, the backward-synapse removal and the role-typed `IF`
  exactness probe.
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

- Added `neat-core/tests/compact_constant_merge.rs` (16 tests).
  - Five tests replay frozen captures against the TypeScript `after` and its
    reported counts:
    `if_roles_gives_each_role_one_canonical_constant_matching_typescript`,
    `same_role_sums_one_role_into_one_edge_matching_typescript`,
    `maximum_slots_retains_the_surplus_constant_matching_typescript`,
    `reuse_slot_keeps_the_existing_canonical_constant_matching_typescript`, and
    `fixpoint_reaches_the_typescript_result_and_a_second_run_is_identical`. Each
    also compares `compile_creature` + `activate` outputs before and after the
    merge.
  - Eight focused tests use literal expected values:
    - `a_mean_consumer_keeps_one_canonical_edge_per_constant_and_its_output`;
    - `a_non_finite_combined_weight_leaves_the_creature_unchanged`, with its
      allowed control `a_finite_combined_weight_on_the_same_shape_merges`;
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
      split through typed same-role edges into an IDENTITY hidden.
- TDD: the new suites first failed to compile, because nothing they import
  existed yet. `a_condition_sum_that_rounds_to_zero_in_f32_is_left_unmerged`
  failed (`!merged.changed()`) before the guard existed. The review of the
  first head found the guard covered `condition` groups only; the three arm and
  additive tests above, and
  `compact_creature.rs::an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
  (output 1.1 at x = 0.5, 4.1 at x = 2.0 through `compact_creature` Safe), were
  written against that head and went red (0.6 and 2.1) before the guard was
  widened to every group. A first guard that
  required strict `f32` equality also refused the allowed control, so the guard
  compares the branch instead.
- Edited `neat-core/tests/compact_creature.rs`:
  - The `NOT_PORTED` table, whose five entries were all constant merge, was
    replaced by `KNOWN_DIVERGENCES` with one entry, and the golden test was
    renamed to match. Its assertion is unchanged: the mismatch list must equal
    the table. The four captures that left the table must now match TypeScript
    exactly.
  - Added `an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`,
    `constant_merge_surplus_diverges_only_through_the_cleanup_removal`, a
    `ConstantMerge` wire-name assertion, and
    `two_constants_feeding_an_if_roles_merge_into_canonical_slots_in_safe_mode`.
  - No behaviour assertion was removed. The existing
    `a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
    is unedited: it went red on the first port and green once the condition
    guard was added.
- On the final head,
  `cargo test -p neat-core --test compact_constant_merge --test compact_creature --test compact_creature_json --test compact_creature_large --test compact_if_collapse --test compact_legacy_constants`
  passed, with 16, 26, 22, 5, 14 and 1 tests.
- Mutation check for the widened guard: replacing the zero-ness and sign test
  for non-condition groups with `true` turns
  `an_if_arm_that_sums_to_zero_in_f32_is_left_unmerged`,
  `an_additive_group_that_sums_to_zero_in_f32_is_left_unmerged` and
  `an_if_arm_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`
  red. The mutation was reverted.
- `./quality.sh < /dev/null` passed (exit 0) on the final tree. Two earlier runs
  failed and were fixed: codespell flagged a misspelling of "unparsable", and
  rustdoc rejected a link to a private item.
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the target is not installed. Also not run:
  `scripts/check-downstream-consumers.sh`, because the consumers are not checked
  out here; the `downstream-consumers` CI job runs it.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
