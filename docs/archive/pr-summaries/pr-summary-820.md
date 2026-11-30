# PR summary — Issue #820

## Summary

`fold_constants` valued a constant hidden neuron with an `f64` sum, while the
forward pass sums in `f32` with the bias first. It also checked a fold for a
bit-identical `f32` activation only when the consumer reached an `IF` condition.
A `STEP` or `BIPOLAR` neuron whose forward pre-activation is exactly 0 could
therefore be flipped on every record. This PR does three things:

- `constant_values` now reads each constant hidden neuron's value from one
  forward activation.
- The fold's bit-identical guard now also covers every neuron that reaches a
  threshold squash, the threshold neuron included.
- `compact_creature` now runs its exactness probe for a creature with a
  threshold squash too. That catches the issue comment's second instance,
  cleanup's constant rescale flipping a `STEP` neuron.

Closes #820.

## Spec

### Intent and Rationale

- The issue offered two fixes: compute the values in `f32`, or widen the
  bit-identical check. Both are needed. With the guard alone, the `STEP`
  neuron's own value was still the wrong `f64` one (1 instead of 0) and was
  folded into the output. With forward values alone, folding `const-b` into
  `h`'s bias in `f64` still moved `h` by an ulp.
- The values come from `compile_creature` plus `activate`, not from a
  hand-written `f32` emulation. That reuses the one activation rule, including
  SIMD summation order and limit-range clamping, instead of restating it.
- The comment's instance lives in `prune_cleanup`'s `normalise_constants`. Its
  "every constant has bias 1" form is cleanup's canonical-form invariant, so it
  is caught by the `compact_creature` probe instead of being changed in cleanup.

### Essential Design Decisions

- `SquashType::is_threshold` (`Step`, `Bipolar`) is the one membership list.
  `compact_behaviour_guard::is_threshold_neuron` is the one neuron-level check,
  used by both the fold's `reaches_decision` and the probe trigger
  `has_threshold_squash`.
- As with the `IF` rule from #814, a fold into a threshold-reaching neuron
  whose value depends on the inputs is refused. A fold into a constant one is
  allowed only when its `f32` activation stays bit-identical. This is
  conservative: some exact-in-reals folds upstream of a `STEP` are now left in
  place.
- A creature that does not compile has no forward pass to match. Its values
  keep the previous `f64` emulation. `constant`-type neurons keep their `f64`
  bias as their value.
- Running the probe for a threshold squash is a deliberate departure from
  TypeScript `buildSafeCompact`, which runs it only for role-typed `IF`
  structure. It is documented in the module docs, the README and
  `docs/research/compaction-native-api.md`.

### Undiscoverable Facts

- The issue comment was truncated after its failure scenario. The suggested
  fix for the cleanup instance was not visible, so the probe trigger is this
  run's choice.
- `cleanup_creature` called directly, outside `compact_creature`, still
  rescales constants in `f64`. Only the compaction entry point is protected
  against the flip.

## Evidence

Backend-only change, with no UI files. On the unfixed code, the issue's
fixture compacted to `x + 1`. It now stays `x`.

```mermaid
flowchart LR
    S["safe pass"] --> F["fold_constants<br/>values from forward pass<br/>bit-identical guard on IF and STEP/BIPOLAR reach"]
    F --> C["cleanup<br/>(constant rescale unchanged)"]
    C --> P{"role-typed IF<br/>or threshold squash?"}
    P -- yes --> Q{"probe outputs move?"}
    Q -- yes --> N["NoOp: input returned"]
    Q -- no --> R["Changed"]
    P -- no --> R
```

## Test Plan

New tests:

- `neat-core/tests/compact_constant_fold.rs`:
  - `a_constant_chain_into_a_step_neuron_keeps_the_step_closed`, the issue's
    fixture. It failed on the unfixed code with `folded: 1.5 != 0.5`.
  - `a_constant_chain_into_a_bipolar_neuron_keeps_it_negative`. It failed with
    `folded: 1.5 != -0.5`.
  - `a_fold_into_a_step_neuron_that_reads_an_input_is_refused`. Its positive
    control is the same fixture with an `IDENTITY` neuron, which does fold. It
    failed on `has_edge`.
  - `a_step_neuron_fed_by_an_exact_constant_chain_folds_away`, an allowed
    control. It is green on both the unfixed and the fixed code.
- `neat-core/tests/compact_creature.rs`:
  - `safe_compaction_keeps_a_step_neuron_closed_after_folding_its_constant_chain`.
    It failed at `x = 0.5`.
  - `safe_compaction_keeps_a_step_neuron_open_after_rescaling_its_constant`,
    the comment's cleanup fixture. It failed at `x = -1` with `0.0` against
    `1.0`. It now asserts `NoOp`, which is the threshold probe discarding the
    result.
  - `safe_compaction_of_an_exact_step_creature_is_still_changed`, an allowed
    control showing the probe keeps an exact result. It is green on both.

Edited existing tests. Each now goes through an exact rewrite because the
values come from the forward pass:

- `neat-core/tests/compact_constant_fold.rs::a_fold_two_neurons_upstream_of_an_if_condition_keeps_the_branch`,
  renamed from `..._is_refused`. The old assertion that nothing folds no longer
  holds: folding `hidden-h`'s forward value into `hidden-g` is bit-identical,
  so it is allowed. What it still protects: the non-exact fold of `const-a`
  into `hidden-h` is refused. If it went through, the selector would turn
  positive and the kept output assertions at x = 0.5 and 2.0 would fail. It
  now also asserts `changed()`.
- `neat-core/tests/compact_if_collapse.rs::a_hidden_source_whose_f32_activation_rounds_the_selector_to_zero_collapses_to_the_negative_branch`,
  renamed from `..._leaves_the_if_in_place`. The collapse's value route and the
  forward pass now agree, so collapsing to the negative branch is exact. It now
  asserts `changed()`, that no `IF` is left, and the kept negative-branch
  outputs.
- `neat-core/tests/compact_creature.rs::a_hidden_source_that_rounds_the_selector_to_zero_keeps_the_original_output_in_safe_mode`
  drops its "no `ConstantIfCollapse` step" assertion for the same reason. Its
  output assertion, which protects the branch, is kept.
- `a_selector_that_rounds_to_zero_in_f32_leaves_the_if_in_place` has only
  `constant` sources, so this change does not affect it. It is unchanged and
  still asserts the refusal.

Copies and callers checked: `constant_values` has two callers,
`fold_constants` and `collapse_constant_if`, and both suites pass.
`collapse_constant_if` keeps its own `forward_constants` check, because
`constant`-type sources are still valued at their `f64` bias. No second copy of
the threshold membership exists.

Results on the final code (head `HEAD`):

- `cargo test -p neat-core --test compact_constant_fold --test compact_creature --test compact_if_collapse`
  passed (18, 41 and 14 tests).
- `cargo test -p neat-core --lib` passed (300 tests).
- `cargo clippy -p neat-core --all-targets -- -D warnings` was clean.
- `./quality.sh < /dev/null` exited 0 ("All quality checks passed!"). The
  first run failed on markdownlint MD018 in the research doc, which is fixed in
  this diff.

Not checked:

- The `wasm32` build was not run. The change touches no wasm-only code.
- `scripts/check-downstream-consumers.sh` was not run; CI runs it. No public
  signature changed: `is_threshold` and the new guard helpers are `pub(crate)`.
- The parity captures still match, but the change moves `fold_constants` and
  `collapse_constant_if` further from the frozen TypeScript on ulp-boundary
  creatures. That is intended.
