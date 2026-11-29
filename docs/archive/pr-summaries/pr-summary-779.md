## Summary

Ports TypeScript `collapseConstantIf` to `neat-core` as `collapse_constant_if`
(`neat-core/src/compact_if_collapse.rs`) and runs it as step 3 of
`compact_creature`'s safe pass: after the COMPLEMENT bypass and before the
constant fold, which is where the frozen `buildSafeCompact` runs it. An `IF`
whose condition inputs are all constant now becomes an `IDENTITY` neuron fed
only by its taken branch. On 20 of the 25 frozen TypeScript captures, the
structure now matches TypeScript; before this change it matched on 17. This
builds on #812, which added the entry point. Several parts of the issue remain
(see Acceptance Criteria). Part of #779.

## Spec

### Intent and Rationale

- #812 left four TypeScript safe steps unported. Constant `IF` collapse is the
  smallest of them and accounted for three of the eight structural mismatches,
  so it is ported first. Each port is proved against its own captures.
- Constants are detected by the constant fold's `constant_values`, now
  `pub(crate)`. This mirrors how TS `collapseConstantIf` calls the fold's
  `computeConstantValues`, and it means the two passes cannot disagree about
  what counts as constant.

### Essential Design Decisions

- The rule follows `IfCollapse.ts` exactly. A condition sum `> 0` takes the
  positive branch, and `<= 0` takes the negative branch, so exactly `0` goes
  negative. An untyped edge counts as positive. An `IF` with no condition edge,
  with any non-constant condition source, or with a condition reached through a
  back edge, is left untouched.
- The selector is worked out in `f64` (as TypeScript does) and again in `f32`
  the way the forward pass does: each source's compiled `f32` activation (read
  from `compile_creature` plus `activate`, so a hidden source is the value the
  forward pass computes, not `value as f32`) times `weight as f32`, summed in
  declaration order, branching on `> 0.0`. A creature that does not compile is
  left unchanged. The `IF` collapses only when both
  sums are finite and pick the same branch. Otherwise it is left in place,
  because a rounding-level difference would flip the branch and change the
  output. Without this, the collapse could change outputs where the frozen
  TypeScript is protected by its `verifyExactBehaviour` probe, which is not
  ported. Exact-zero selectors (the `if_zero` capture) still collapse.
- The rewrite and the selector are not restated here. The flatten (`IDENTITY`
  squash, taken branch's edges lose their role, condition edges and the untaken
  branch dropped) is `prune_cleanup::flatten_static_if`, and the `f32` selector
  sum is `prune_cleanup::condition_selector`, both `pub(crate)` and extracted
  from the cleanup's own `IF` pass (`rewrite_if_neurons` and
  `static_condition_branch`), which now call them too. The cleanup supplies
  `fixed_activation` as the source lookup, the collapse supplies the compiled
  forward activations, and the role reading, the `f32` accumulation order and
  the `> 0` rule exist once. The collapse adds only what a compaction needs on
  top: which sources are constant, the `f64` agreement guard and the back-edge
  refusal below.
- An `IF` is left in place when its condition is reached through a back edge: a
  condition source listed at or after the `IF` in `neurons`, or any back edge
  upstream of a condition source (walked transitively). The forward pass reads a
  slot in listing order, so such a source is still `0` on a fresh network
  (or last record's value on a reused one), while `constant_values` and the
  settled activations give the value it reaches afterwards. The frozen
  TypeScript makes the same rewrite and relies on `verifyExactBehaviour` to
  discard it; that probe is not ported, so the refusal is the guard here.
- Constants the collapse strands are left for `fold_constants` and
  `cleanup_creature` to remove, as in TypeScript. The pass drops the memetic
  record only when something collapsed.
- The change is signalled as breaking (`feat(compact)!`, with an entry in
  `RELEASING.md` `0.24.0`). `CompactRule` gains `ConstantIfCollapse`
  (`constantIfCollapse` on the wire) and is not `#[non_exhaustive]`. Separately,
  `Safe` now gives a different structure for these creatures, although the
  outputs do not change.

### Undiscoverable Facts

- The frozen source was read from the sibling NEAT-AI checkout:
  `src/compact/IfCollapse.ts` and the step order in
  `src/compact/CompactCreature.ts`, both at
  `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`.
- `gh search code` over `stSoftwareAU` finds `CompactRule` and
  `compact_creature` only in NEAT-AI-core, so no registered consumer has a match
  to update.

## Evidence

Backend library change only, with no UI.

```mermaid
flowchart LR
    B["bypass_complement"] --> I["collapse_constant_if (new)"] --> F["fold_constants"] --> M["merge_parallel_bridges"] --> S["simplify_large_weights"] --> Z["prune_zero_weight_synapses"] --> C["cleanup_creature"]
```

The golden replay
(`neat-core/tests/compact_creature.rs::structure_matches_typescript_except_for_the_unported_rules`)
now requires `if_positive`, `if_negative` and `if_zero` to match the TypeScript
`after` exactly. The `NOT_PORTED` table shrinks to the five constant-merge
captures.

## Acceptance Criteria

- **missing** — explicit modes/options for existing safe, aggressive,
  trace-dependent and post-prune contracts — reason: there is no trace-dependent
  (`compactUnused`) mode yet. The safe mode still lacks the IDENTITY chain fold,
  the constant merge, the backward-synapse removal and the role-typed `IF`
  exactness probe, so 5 of the 25 captures still differ from TypeScript.
- **missing** — preserve all existing TS and Ockham public contracts via thin
  adapters — reason: the adapters belong in NEAT-AI and NEAT-AI-Ockham, which
  this repo's manifests do not declare and this run cannot write to.
- **missing** — Run original TS fixtures and Rust/Ockham fixtures against new
  native and WASM paths — reason: the captures run natively only. This host has
  no `wasm32-unknown-unknown` target, and no Ockham fixtures were run.
- **missing** — scorer original-vs-candidate non-regression — reason: no scorer
  MSE or score comparison was run. That needs the frozen scorer checkout that
  `scripts/benchmark_compaction_scorer.py` drives.
- **missing** — deadlines and large-creature performance — reason: there is
  still no deadline option. The large-creature tests and the bench from #812 are
  unchanged, and were not re-timed for this step.
- **missing** — Publish additive core release using standard version/pin
  mechanism; verify package artifacts and latest-compatible family CI before
  consumers switch — reason: the release comes from `release.yml` on merge. The
  published bundle has not been checked, and no family CI was run.

## Test Plan

- Added `neat-core/tests/compact_if_collapse.rs`, with 14 tests that drive
  `collapse_constant_if`. The oracle is `compile_creature` plus `activate` on
  the original creature, and the expected values are literals:
  `a_positive_condition_keeps_the_positive_branch_and_drops_the_rest`,
  `a_negative_condition_keeps_the_negative_branch_and_drops_the_rest`,
  `a_condition_of_exactly_zero_takes_the_negative_branch` (boundary),
  `an_untyped_inbound_edge_counts_as_the_positive_branch`,
  `a_condition_fed_by_an_effectively_constant_hidden_neuron_still_collapses`,
  `a_condition_fed_by_a_varying_input_leaves_the_creature_unchanged`, which is
  paired with the allowed control
  `the_same_creature_with_a_constant_condition_source_collapses`, and
  `an_if_without_a_condition_edge_is_left_unchanged`,
  `a_selector_that_rounds_to_zero_in_f32_leaves_the_if_in_place` (condition
  edges `0.1 x 3.0` and `0.3 x -1.0`: the `f64` selector is `5.55e-17 > 0`, the
  `f32` forward pass sees exactly `0` and takes the negative branch) and
  `a_hidden_source_whose_f32_activation_rounds_the_selector_to_zero_leaves_the_if_in_place`
  (an effectively constant hidden source: `constant_values` rounds `0.36000001430511475`
  but the forward pass computes `0.35999998450279236`, so the forward selector
  against `0.35999999 x -1.0` is exactly `0` while the `f64`-derived value is
  positive) and
  `a_nan_selector_leaves_the_if_in_place`. The back-edge refusal has three more,
  each running every probe on a freshly compiled network (a back edge reads the
  previous record's value on a reused one):
  `a_condition_source_listed_after_the_if_leaves_the_if_in_place` (`hidden-h`
  listed after `if-0`: the first record reads `0` and takes the negative branch,
  output `1.1` at `x = 0.5`, although the settled `0.5` would take the positive
  one, `0.6`),
  `a_condition_source_fed_through_a_staggered_back_edge_leaves_the_if_in_place`
  (an ordered source `hidden-g` fed by two back-edge feeds that settle one tick
  apart, so one network gives `1.1, 0.6, 1.1` over three records at `x = 0.5`
  while the first-record and settled selectors both pick the negative branch)
  and its control
  `the_same_creature_with_the_source_listed_before_the_if_collapses`. Neutering
  the back-edge predicate turns the first two red, and cutting its upstream walk
  turns the staggered one red. The memetic record's drop on a change, and its
  retention on a no-op, are asserted within these tests.
- Edited `neat-core/tests/compact_creature.rs`:
  - The three `if_*` entries were removed from `NOT_PORTED`. They are obsolete
    because the rule is now ported, and the golden test requires those captures
    to match.
  - A `ConstantIfCollapse` wire-name assertion was added.
  - Added
    `a_constant_condition_if_collapses_in_safe_mode_and_cleanup_drops_its_constant`,
    which checks the recorded step and the cleanup of the stranded constant.
  - Added
    `a_selector_that_rounds_to_zero_in_f32_keeps_the_original_output_in_safe_mode`,
    which runs the same rounding fixture through `compact_creature` Safe and
    requires the original's output (`1.1` at `x = 0.5`). Replacing the final
    agreement check with the `f64` selector alone turns it red.
  - Added
    `a_hidden_source_that_rounds_the_selector_to_zero_keeps_the_original_output_in_safe_mode`,
    the hidden-source fixture through Safe mode (typed edges, so the later
    constant fold leaves it alone). Reading `value as f32` instead of the
    compiled activation turns it, and its twin in `compact_if_collapse.rs`, red.
  - Added
    `a_condition_source_listed_after_the_if_keeps_the_original_output_in_safe_mode`,
    the back-edge fixture through Safe mode (typed edges, so the later constant
    fold leaves it alone), requiring the original's `1.1` at `x = 0.5` and no
    `ConstantIfCollapse` step. Neutering the back-edge predicate turns it red.
  - No other assertion was removed.
- `cargo test -p neat-core --test compact_if_collapse --test compact_creature --test compact_creature_json --test compact_constant_fold`
  passed: 14, 23, 22 and 6 tests, and `cargo test -p neat-core` has no failure,
  so the cleanup and prune suites stay green through the extraction of
  `flatten_static_if` and `condition_selector`.
  `cargo clippy -p neat-core --all-targets -- -D warnings` is clean.
- `./quality.sh < /dev/null` passed (exit 0).
- Not run: `cargo check -p neat-core --target wasm32-unknown-unknown`, because
  the target is not installed, and `scripts/check-downstream-consumers.sh`,
  because the consumers are not checked out here (the `downstream-consumers` CI
  job runs it).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
