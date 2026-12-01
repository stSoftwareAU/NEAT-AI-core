# PR summary — Issue #826

## Summary

`cleanup_creature` had two rewrites that round a term once in `f32` without the
Issue #819/#820 guard. Either could flip an `IF` branch or a `STEP` threshold
for a direct cleanup call, a prune operation's cleanup, or
`CompactMode::PostPrune`. Both are now guarded in
`neat-core/src/prune_cleanup.rs`:

- **Zero-inward fold** (`Engine::fold_zero_inward_hidden`). A hidden neuron with
  no inward edge can reach a decision (`reaches_decision`: an `IF` condition or
  a discontinuous squash). If any outward term would not be bit-identical
  (`rescale_term_is_exact(value, w)`), the neuron becomes a constant at its own
  `f32` value with its edges untouched. `normalise_constants` then keeps it, as
  it keeps any decision-reaching constant. The neuron is still listed on
  `folded_neurons`.
- **Sum merge** (the second instance, from the reviewer's comment on the issue).
  `Engine::can_repoint_onto` now takes the moved weight's `scale` and refuses a
  `Sum` collision at a target whose value reaches a decision, or at an `IF`
  condition, unless `Engine::decision_sum_merge_is_exact` proves the merged sum
  bit-identical. The forward pass seeds a target's sum with its `f32` bias
  (`simd/scalar.rs` `weighted_sum`; `0` for an `IF` role sum) and adds every
  inward term, so the check only allows the case it can decide without inputs:
  1. the two edges are the only terms of that sum;
  2. the moved term reaches the target bit-identically
     (`rescale_term_is_exact(scale, w)`);
  3. `sum_merge_is_exact(seed, w1, w2)` holds: `(seed + f32(w1)) + f32(w2)` and
     `(seed + f32(w2)) + f32(w1)` both equal `seed + f32(w1 + w2)` bit for bit.

  Otherwise the constant cap tries the next host or leaves the surplus on
  `surplus_constants`. The fold's reuse of a support constant gets the same
  check.

Closes #826.

## Spec

### Intent and Rationale

- Each fix follows the issue's suggested approach, which is the #819 approach:
  keep the value exact rather than round it into a weight.
- The folded neuron becomes a constant at its own bias. The cap and
  `normalise_constants` already handle such a constant, so no new representation
  was needed.
- The sum-merge guard sits in `can_repoint_onto`, the one predicate both callers
  ask (the cap and the fold-reuse). `merge_weights` stays a pure combiner.

### Essential Design Decisions

- A merge counts as decision-relevant when the target is in `reaches_decision`
  or the edge's canonical role is `Condition`. This is narrower than "the source
  reaches a decision", so merges that cannot affect a decision still happen.
- The sum-merge guard is seeded the way the forward pass seeds the sum, and it
  refuses any target that sums other terms as well. An input-dependent term
  cannot be checked without inputs, so refusing it is the only sound answer. A
  two-term check alone was not enough: with `h.bias = 1`, the weights `0.17` and
  `0.27` sum exactly on their own, but `(1 + f32(0.17)) + f32(0.27)` is
  `1.4399999` and `1 + f32(0.44)` is `1.4400001`.
- `coalesce_synapses` (duplicate rows already in the input) is deliberately left
  unguarded. Those rows must merge to pass final validation, and its doc comment
  says why.
- The IDENTITY splice and `prune_neuron`'s own constant fold are outside this
  issue. Neither path is changed.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@1b74e7d8a0ae — since
  2026-11-30T04:38:06Z (issue opened) — 3 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. Commit b957a34 (#810
  cap), 6b8c474 (#819 rescale guard) and fff5f0f (#822 back-edge `IF` rewrite)
  each add guards beside this one. None of them covers the fold or the sum
  merge.
- The sum-merge scenario came from a reviewer comment on this issue, not the
  issue body. It is fixed here because it is the same defect class on the same
  code path (the fold's reuse merge goes through it).

## Evidence

Backend-only change; no UI files are touched.

```mermaid
flowchart TD
    F["zero-inward hidden neuron, value v"] --> R{"reaches a decision and<br/>some f32(v)·f32(w) ≠ 1·f32(w·v)?"}
    R -- yes --> K["becomes a constant with bias v,<br/>edges unchanged (kept by normalise_constants)"]
    R -- no --> U{"reusable support constant?<br/>can_repoint_onto(.., scale = v)"}
    U -- yes --> M["repoint onto it"]
    U -- no --> S["scale weights, become a bias-1 constant"]
    C["constant cap: surplus → host<br/>can_repoint_onto(.., scale = 1)"] --> G
    U --> G{"Sum collision at a decision-reaching<br/>target or IF condition, unless<br/>the two edges are its only terms and<br/>seed + f32(w1) + f32(w2) = seed + f32(w1+w2)?"}
    G -- yes --> X["refused: next host, else surplus stays"]
```

## Test Plan

Red-then-green. The tests below were run against the unfixed
`src/prune_cleanup.rs` and failed, then passed after the fix:

- `neat-core/tests/prune_cleanup.rs::a_zero_inward_neuron_whose_fold_would_flip_an_if_arm_keeps_its_value`
  — the issue's fixture. Red:
  `cleaned: x = 0.5 gave 0.6000000238418579, want 1.1`.
- `neat-core/tests/prune_cleanup.rs::a_zero_inward_neuron_whose_fold_would_close_a_step_keeps_its_value`
  — red: `const-a` became a bias-1 constant
  (`left: 1.0, right: 0.699999988079071`).
- `neat-core/tests/prune_cleanup.rs::a_sum_merge_whose_f32_sum_would_close_a_step_is_not_made`
  — the comment's fixture. Red: `cleaned: x = -1 gave 1.75, want 0.75`.
- `neat-core/tests/compact_creature.rs::a_zero_inward_fold_that_would_flip_an_if_arm_is_not_made`
  — cleanup, `Safe`, `Aggressive` and `PostPrune`. Red at
  `cleanup alone keeps the x = 0.5 output at 1.1`.
- `neat-core/tests/compact_creature.rs::a_zero_inward_fold_that_would_close_a_step_is_not_made`
  — the same four routes. Red at `cleanup alone: x = -1`.
- `neat-core/tests/compact_creature.rs::a_sum_merge_that_would_open_a_step_is_not_made_by_any_compaction_mode`
  — `PostPrune`, `Safe` and cleanup. Red at `post-prune compaction: x = -1`.

Added after the pre-PR verifier showed the first sum-merge guard ignored the
target's bias. Each was red against the previous head's `prune_cleanup.rs` (the
two-term check) and green after the fix:

- `neat-core/tests/prune_cleanup.rs::a_sum_merge_into_a_biased_target_that_would_open_a_step_is_not_made`
  — `h.bias = 1`, weights `0.17` and `0.27`. Red:
  `cleaned: x = -1 gave 1.75, want 0.75`.
- `neat-core/tests/prune_cleanup.rs::a_sum_merge_into_a_target_with_another_inward_term_is_not_made`
  — `h.bias = 0` plus an `input-0 → h` edge of weight 1. Red:
  `cleaned with an extra inward term: x = 1 gave 1.75, want 0.75`.
- `neat-core/tests/prune_cleanup.rs::the_two_merged_weights_alone_sum_exactly_but_not_once_seeded_by_one`
  checks the fixture's premise in plain `f32` arithmetic. It does not call
  cleanup.

Mutation check on the new guard. Each mutation was reverted:

- Seed forced to `0.0` instead of the target's bias: the biased-target test
  failed.
- The `terms != 2` refusal dropped: the extra-inward-term test failed.

Controls showing exact rewrites still happen (green before and after):

- `neat-core/tests/prune_cleanup.rs::a_zero_inward_neuron_whose_fold_is_exact_still_folds_to_a_support_constant`
- `neat-core/tests/prune_cleanup.rs::a_sum_merge_whose_f32_sum_is_exact_still_merges_onto_the_host`

Existing tests edited in `neat-core/tests/compact_creature.rs`:

- `the_exactness_probe_discards_a_safe_result_whose_outputs_moved` and
  `a_discarded_safe_result_leaves_the_aggressive_mode_unchanged_too` now live in
  `a_zero_inward_fold_that_would_flip_an_if_arm_is_not_made`.
  `the_threshold_probe_discards_a_safe_result_whose_step_output_moved` became
  `a_zero_inward_fold_that_would_close_a_step_is_not_made`.
  - **Obsolete:** each "Control" assertion that cleanup alone flips the output.
    This issue requires the opposite.
  - **Obsolete:** the `NoOp` / `creature == input` assertions. Cleanup now
    legitimately changes the neuron into a constant.
  - **Still asserted:** the outputs are preserved, through cleanup, `Safe`,
    `Aggressive` and `PostPrune`.
- Lost probe coverage is restored by the new
  `neat-core/tests/compact_creature.rs::safe_compaction_discards_a_result_that_moves_a_role_typed_if_condition`
  and
  `neat-core/tests/compact_creature.rs::aggressive_compaction_discards_a_result_that_moves_a_role_typed_if_condition`.
  The second replaces the deleted
  `a_discarded_safe_result_leaves_the_aggressive_mode_unchanged_too`, whose
  `Aggressive` route to `exactness_probe` (`compact_creature.rs`) the zero-inward
  fix made unreachable.
  - **Fixture:** compaction's `ConstantMerge` rewrite moves an `IF` condition by
    one ulp.
  - **Control:** the rewrite applied by hand moves the output from 1.0 to 2.0.
  - **Asserted:** `Safe` and `Aggressive` each return `NoOp`, empty steps, the
    input unchanged and the original output of 1.0.
  - **Probe check:** with the role-typed `IF` trigger of `exactness_probe`
    disabled temporarily, the `Safe` test failed (`left: Changed, right: NoOp`).
    With the `Aggressive` arm's own `exactness_probe` call removed, the
    `Aggressive` test failed with the same message. Both edits were reverted.
- The threshold probe keeps its existing coverage in
  `safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`.

Runs on the final head:

- `cargo test -p neat-core --test prune_cleanup --test compact_creature`: 72 and
  56 passed, 0 failed.
- `cargo test --workspace`: 0 failed.
- `cargo clippy --workspace --all-targets -- -D warnings`: clean.
- `./quality.sh < /dev/null` exited 0 (`✅ All quality checks passed!`).

Not done or not checked: the IDENTITY splice and `prune_neuron`'s constant fold
round in the same way and are not guarded here, because they are outside this
issue. The sum-merge guard refuses every decision-relevant merge into a sum with
other terms, so some merges that would have been exact are not made. No wasm
build was run; this change touches no wasm-only code.
