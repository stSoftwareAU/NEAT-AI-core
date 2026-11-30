## Summary

`cleanup_creature`'s constant rescale no longer flips an `IF` branch.
`Engine::normalise_constants` (`neat-core/src/prune_cleanup.rs`) now leaves a
constant at its own bias when two things hold: its value reaches an `IF`
condition or a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`,
`Exponential`, `LogSigmoid` or `TAN`; `SquashType::is_discontinuous`), through
`reaches_decision`, which Issue #820 widened, and moving the value into any of
its outbound weights would change the `f32` term the forward pass computes. Every other constant is rescaled as
before. `enforce_constant_cap` no longer merges such a kept constant at scale
one, and the `MINIMUM`/`MAXIMUM` two-edge merge now accepts a constant of any
bias, so a kept constant does not turn a merge that succeeded before into
`InexactMerge`. The README section "Every rewrite is exact" no longer says the
rescale is exact in `f32`, and "Constants are support nodes" states the
exception. Closes #819.

## Spec

### Intent and Rationale

- Before this fix, the guard lived only in `compact_creature`'s `Safe` and
  `Aggressive` exactness probe. Calling `cleanup_creature` directly, through a
  prune operation or `CompactMode::PostPrune`, returned the flipped creature
  with no signal. The guard now sits in the cleanup primitive, so every caller
  gets it.
- The guard is a per-term check (`rescale_term_is_exact`). It needs no compile
  and no probe records, and it covers the case where the consumer's other inputs
  vary across records. That case is why the issue's "compare the consumer's
  activation" option could not be used as written: the consumer `if-1` depends
  on `input-0`.

### Essential Design Decisions

- The bit-exactness test compares exact products: `limit(1) · f32(w·b)` against
  `limit(f32(b)) · f32(w)`, each widened to `f64`. A product of two `f32`s is
  exact in `f64`, so one test covers the scalar multiply in
  `CompiledNetwork::activate` and the fused multiply-add in the SIMD kernels.
- The guard is limited to constants in `reaches_decision`, which is the same
  set `fold_constants` guards: sources of an `IF` condition and everything
  reaching a discontinuous-squash neuron (`STEP`, `BIPOLAR`, `StdInverse`,
  `Exponential`, `LogSigmoid` or `TAN`; Issue #820). It is `pub(crate)` and
  reused, not copied. A constant that reaches no decision is still rescaled even
  when a term moves by one ulp. This keeps the bias-1 support invariant for
  everything except the decision case.
- The `MINIMUM`/`MAXIMUM` merge in `merge_weights` takes the constant's bias
  `b` instead of a "is a bias-1 constant" flag. Both terms are `b · w`, which is
  monotone in `w`, so at a `MINIMUM` the smaller weight survives for `b >= 0`
  and the larger one for `b < 0` (mirrored at a `MAXIMUM`). At bias 1 this is
  the old rule. `is_support_constant` keeps its bias-1 meaning for the cap, and
  its doc now says it rejects a kept constant.
- A kept constant (bias ≠ 1) is never a surplus or a host in
  `enforce_constant_cap`, because `repoint_outward(.., 1.0)` is only exact
  between bias-1 constants. It still counts towards `MAX_SUPPORT_CONSTANTS`, so
  `surplus_constants` names any constant left over. Surplus and host are both
  taken from the bias-1 support constants alone: the hosts are the first
  `max(1, MAX_SUPPORT_CONSTANTS - kept)` of them and every later support
  constant is a surplus candidate. A kept constant listed anywhere therefore
  never stops an exact merge between two support constants, and with no kept
  constant the rule is the old positional one (first three host, the rest
  merge).
- No field was added to `CleanupOutcome`: adding a public field is a public-API
  change (AGENTS.md three-phase flow). A kept constant shows as an absence from
  `rescaled_constants`, and its own bias remains in the creature.

### Undiscoverable Facts

- The issue's fixture (`const-a` bias 0.1, weight 0.9, `if-1` bias
  -0.08999999612569809) gives 0.6000000238418579 at x = 0.5 on the base branch
  and 1.1 after the fix. This was observed through the new test.

## Evidence

Backend-only change, with no UI files. The red-then-green record for the new
tests:

- Before the fix, `cargo test -p neat-core --test prune_cleanup` gave 54 passed
  and 2 failed:
  - `a_constant_whose_rescale_would_flip_an_if_arm_keeps_its_bias` failed with
    `cleaned: x = 0.5 gave 0.6000000238418579, want 1.1`.
  - `a_kept_constant_is_never_merged_into_a_support_constant_at_scale_one`
    failed with `no neuron const-a`.
- After the fix, `prune_cleanup` gives 61 passed and `compact_creature` 53
  passed (counts on the commit that carries this summary, after the Develop
  merge of #837 and the tests below).
- Mutation evidence for the review-round additions, each reverted after its run:
  - `constant_bias` filtered to bias 1 (the old `is_support_constant` meaning
    in the merge): `a_kept_constant_with_two_edges_into_extremes_merges_exactly`
    and `a_kept_negative_constant_merges_with_the_extremes_swapped` went red.
  - `|| has_discontinuous_squash(input)` (the threshold-squash trigger) removed
    from `exactness_probe`:
    `the_threshold_probe_discards_a_safe_result_whose_step_output_moved` and
    `safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`
    went red.
  - The decision guard in `normalise_constants` forced off (always rescale):
    the `STEP` test, the `IF` test, both merge tests and both cap tests went
    red.
- The cap picks surplus and host from the bias-1 support constants only, and
  that selection is covered by three tests:
  - With the support filter removed (every constant eligible, as before the
    selection moved to support constants), `a_kept_constant_is_never_merged_into_a_support_constant_at_scale_one`,
    `a_surplus_constant_is_never_merged_onto_a_kept_constant` and
    `three_kept_constants_do_not_stop_ordinary_constants_merging` went red.
  - With the previous positional rule restored (`skip` / `take` over all
    constants with the two `is_support_constant` skips), the first and third
    went red: the kept constant listed fourth was the only surplus, so
    `const-d` was not merged and `merged_constants` was empty
    (`a_kept_constant_...` at its `merged_constants` assertion), and three kept
    constants listed first left every ordinary constant unmerged.
  - Both mutations were reverted after each run.

```mermaid
flowchart TD
    C["constant, bias b ≠ 1"] --> R{"value reaches an IF condition<br/>or a discontinuous-squash neuron<br/>(STEP, BIPOLAR, StdInverse, Exponential, LogSigmoid, TAN)?"}
    R -- no --> S["rescale: bias 1, weights × b"]
    R -- yes --> E{"every outbound term bit-identical<br/>limit(1)·f32(w·b) == limit(f32 b)·f32 w"}
    E -- yes --> S
    E -- no --> K["keep bias b, weights unchanged<br/>never merged by the cap"]
```

## Test Plan

- Added in `neat-core/tests/prune_cleanup.rs`:
  - `a_constant_whose_rescale_would_flip_an_if_arm_keeps_its_bias` is the
    issue's fixture. Outputs stay at 1.1 (x = 0.5) and 4.1 (x = 2.0), `const-a`
    keeps bias 0.1 and weight 0.9, and it is absent from `rescaled_constants`.
    The original creature is also asserted to give 1.1, which shows the fixture
    really takes the negative arm.
  - `an_if_reaching_constant_whose_rescale_is_exact_is_still_rescaled` is the
    allowed case. With 0.25 · 2.0 = 0.5 exactly, the constant reaches an `IF`
    condition and is still rescaled to bias 1 and weight 0.5.
  - `a_constant_that_reaches_no_if_condition_is_rescaled_even_when_the_product_rounds`
    is the scope control. The same rounding product into an `IDENTITY` output is
    still rescaled.
  - `a_kept_constant_is_never_merged_into_a_support_constant_at_scale_one` has
    more than three constants, with the kept one listed past the cap. Outputs
    are unchanged and the kept constant survives with bias 0.1. `const-d` still
    merges exactly onto a bias-1 host (`merged_constants` is `[const-d]`), three
    constants remain and `surplus_constants` is empty, so the result does not
    depend on listing order.
  - `three_kept_constants_do_not_stop_ordinary_constants_merging` lists three
    kept constants (bias 0.1, weight 0.9 each into an `IF` positive port) ahead
    of three ordinary constants. Outputs are unchanged, the kept constants keep
    bias 0.1, `const-c` and `const-d` merge (`merged_constants`), four constants
    remain and `surplus_constants` names the one still over the cap.
  - `a_kept_constant_with_two_edges_into_extremes_merges_exactly` is a kept
    `const-a` (bias 0.1) with a positive (2.0) and a negative (0.5) edge into
    both a `MINIMUM` and a `MAXIMUM`. Cleanup succeeds, `const-a` keeps bias 0.1,
    `min-1` keeps weight 0.5 and `max-1` weight 2.0, and the outputs are the
    hand-derived `if-0 + min(x, 0.05) + max(x, 0.2)` (1.65 at x = 0.5, 6.15 at
    x = 2.0). The fixture does not compile as written (a typed duplicate), which
    is why the expected values are derived by hand rather than read off the
    original.
  - `a_kept_negative_constant_merges_with_the_extremes_swapped` is the same shape
    at bias -0.1: `min-1` keeps weight 2.0 and `max-1` weight 0.5 (terms -0.2 and
    -0.05), outputs 1.4 and 5.9.
  - `a_constant_whose_rescale_would_move_a_step_neurons_input_keeps_its_bias` is
    the `STEP` case: `const-a` (0.7, weight 0.3 into a `MAXIMUM` feeding a `STEP`)
    keeps bias and weight, is absent from `rescaled_constants`, and the output
    stays 1.0.
  - `a_surplus_constant_is_never_merged_onto_a_kept_constant` covers the host
    half. The kept `const-a` is listed first, inside the cap, so the cap offers
    it as a host for the surplus `const-d` (bias 2.0, weight 0.125). Outputs are
    unchanged at x = -1.5, 0.0, 0.5 and 2.0. `const-a` keeps bias 0.1 and its
    single edge to `if-1` (weight 0.9). `merged_constants` is `[const-d]`, every
    other surviving constant has bias 1, and `surplus_constants` is empty.
- Edited `neat-core/tests/compact_creature.rs`: the test
  `a_constant_rescale_that_flips_an_if_arm_is_discarded_in_safe_mode` is renamed
  `a_constant_rescale_that_would_flip_an_if_arm_is_not_made`.
  - Obsolete base behaviour: `cleanup_creature` alone moves the x = 0.5 output
    to 0.6, and the exactness probe is what discards that result in Safe mode.
    The issue calls the 0.6 the defect, so the assertion now expects 1.1, plus
    4.1 at x = 2.0.
  - Remaining behaviour: Safe mode still returns 1.1 and 4.1,
    `CompactOutcome::NoOp` and `report.creature == input`. On this fixture
    cleanup now rewrites nothing, so these assertions no longer reach the
    probe's discard branch. A `CompactMode::PostPrune` run of the same fixture
    is added and keeps 1.1 and 4.1.
  - Covering path::test for the discard branch:
    `neat-core/tests/compact_creature.rs::the_exactness_probe_discards_a_safe_result_whose_outputs_moved`.
    It uses the issue's chain with `const-a` replaced by a hidden `IDENTITY`
    neuron of bias 0.1 and no inward edge. Cleanup's zero-inward fold (not
    covered here, tracked as #826) gives its edge the weight
    `0.9 · f32(0.1)`, which rounds, so cleanup alone returns 0.6 at x = 0.5.
    The test asserts that, then asserts Safe mode returns `NoOp`, no steps, the
    unchanged creature and the original outputs (1.1 and 4.1).
  - `neat-core/tests/compact_creature.rs::the_threshold_probe_discards_a_safe_result_whose_step_output_moved`
    covers the threshold trigger of the probe. It replaces `const-a` of the
    `STEP` fixture with a hidden `IDENTITY` neuron of bias 0.7 and no inward
    edge. Cleanup alone closes the step (output 0.0 against 1.0), and Safe mode
    returns `NoOp`, no steps, the unchanged creature and output 1.0.
    `safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`
    keeps its assertions (`NoOp`, no steps, unchanged creature, output 1.0).
    Cleanup alone keeps `const-a`, but compaction's constant merge still
    rewires `const-a -> h` onto `constant-0` (`h` is an aggregate, judged on
    sign alone) and moves `h` by one ulp, which records a `ConstantMerge` step.
    The threshold-squash trigger of the probe is what discards that result, which
    is why that test went red when the trigger was removed.
  - `a_discarded_safe_result_leaves_the_aggressive_mode_unchanged_too` is
    retargeted to the same fixture, so it again proves that Aggressive mode
    returns `NoOp` with no steps after the safe stage is discarded.
  - Mutation evidence: with the probe unwired (`&& false` in
    `exactness_probe`), both tests above went red on the `report.outcome`
    assertion. The mutation was reverted.
- The full `./quality.sh < /dev/null` gate passed on the final source commit
  (`✅ All quality checks passed!`). It covers fmt, clippy, deny, lockfile
  freshness, tests, docs and the release build.

## Not done / remaining risk

- Not changed: cleanup's other rewrites (the zero-inward hidden fold, the
  two-edge merge and the `IDENTITY` splice) also round a rewritten weight once
  in `f32`. They can therefore move a term by one ulp, including into an `IF`
  condition. They are outside this issue's scope. The README intro now states
  the general real-arithmetic caveat rather than claiming `f32` exactness.
- `cargo check -p neat-core --target wasm32-unknown-unknown` was not run. The
  change touches no wasm-gated code.
