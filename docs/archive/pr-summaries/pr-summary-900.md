# PR summary — Issue #900: fold a hidden neuron whose squash is flat on the scored corpus

## Summary

Adds `fold_flat_squashes(creature, &[ObservedRange])`
(`neat-core/src/compact_flat_squash.rs`), re-exported from the crate root with
`FlatSquashError`.

- The caller's `ObservedRange` claims (#902) bound each observation input. A
  hidden or constant source with no claim is bounded by its squash's output
  range (`activation_bound`). An observation with no claim is not bounded, so a
  neuron reading it is not proven.
- A hidden, non-frozen RELU, RELU6, HARD_TANH, STEP or BIPOLAR neuron is proven
  constant when its f32 preactivation interval, widened by a rounding margin,
  lies on a flat side:
  - RELU at or below 0 → 0.
  - RELU6 at or below 0 → 0, or at or above 6 → 6.
  - HARD_TANH at or below -1 → -1, or at or above 1 → 1.
  - STEP and BIPOLAR above 0 → 1, or at or below 0 → 0 / -1.

  The value is the scorer's own `apply_squash` at both widened ends, which must
  agree bit for bit.
- The proven constants go through the #899 corpus fold (`fold_observed`), which
  now takes a `flat` map. The fold adds `weight · value` to each plain
  consumer's bias, and drops a zero product. A zero term into an `IF` is dropped
  while the `IF` keeps its roles. A nonzero term into an `IF` goes onto an
  existing `constant` neuron's edge of the same role (#899's `route_into_if`),
  so no zero-weight or fake support edge is created (#908). Aggregate targets
  and decision-guarded consumers keep their edge. The flat neuron and every
  feeder left with no outward edge are removed through the canonical orphan
  cascade.
- When no neuron is proven flat, the creature comes back unchanged.
- A fold that breaks the frozen-topology rule is refused with
  `FlatSquashError::FrozenTopology`.

The saturated smooth tails (SELU, ELU, logistic, Gaussian) from the owner
comments are not folded yet. Part of #900.

## Spec

### Intent and Rationale

- The caller measures the corpus and core proves flatness only from the ranges
  it is given, so core never scans a corpus or scores. The result is a
  corpus-specific candidate the caller keeps only on a strictly higher paired
  authoritative score.
- The fold reuses #899's corpus fold rather than a second implementation. That
  fold already owns the consumer rules (aggregates, the `IF` zero drop,
  `route_into_if`, the decision guard, no zero edges, the orphan cascade). The
  range evidence and source bounds reuse #902's `ObservedRange`,
  `validate_observed_ranges` and `activation_bound`.

### Essential Design Decisions

- Rounding margin: `(n + 2) · 2^-23 · (|bias| + Σ |w|·max|source|)` on the f32
  bias and weights, for n inward terms. That is at least `2·γ_{n+1}·scale`, so
  it covers any summation order, SIMD re-association and FMA. A bound that only
  touches the flat edge is declined, as the issue asks ("clears the flat edge
  with room for rounding").
- The relative margin assumes no underflow or overflow, so the proof also
  follows the scorer's full f32 arithmetic (review of the first push). The
  margin adds an absolute `(n + 2) · 2^-148`, above the `n · 2^-150` that
  subnormal product rounding can lose, so a sum that the scorer flushes to 0
  while the exact sum is a hair positive is no longer certified. A candidate
  with `2 · (|bias| + Σ |w|·max|source|)` above `f32::MAX` is declined, since a
  product or partial sum could then become infinite and the scorer's NaN and
  range limiter would give 0 instead of the proven constant.
- A flat neuron's value comes from the proof, never from the forward pass.
  `read_forward_pass_values` skips it, and a neuron fed by it is not treated as
  constant through it. The probe input (all zeros) need not lie in the measured
  range, so a probe activation could be a different value. The cascade instead
  runs through the consumer bias on the next fixpoint step.
- A back edge from a flat neuron is not folded. `is_current_edge` stays keyed on
  observation inputs only, because a late read sees the previous tick, or 0.
- Smooth tails are declined. For some squashes, the batched scorer uses the
  vectorised approximations in `squash_simd.rs` (for example `exp_approx` for
  logistic and Gaussian). Their f32 flatness on a tail is not proven here, and
  the issue allows them "only when the actual scorer-width implementation proves
  the result".
- No score-gate function is added. The issue keeps full-corpus scoring out of
  the core primitive, and the owner comments score with the caller's
  `rust_scorer`.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@fedfe41de108 — since
  2026-12-04T07:36:06Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **actionable**. Dependencies #899, #908
  and #894 are closed. #904 (input removal for a still-live saturated neuron) is
  open and is not touched here.
- The STEP implementation is `x > 0 → 1, else 0` (`squash.rs`), matching the
  issue. The `SquashType::Step` doc comment says "`0` for `x < 0`", which is
  inaccurate but outside this change.

## Evidence

Library change, no UI files. Additive public API (`fold_flat_squashes`,
`FlatSquashError`); `fold_observed` is `pub(crate)`, so no public signature
changes. README gains an "Issue #900" paragraph after the #899 one; AGENTS.md
lists `fold_flat_squashes` under the frozen-topology "Host-driven rewrites".

```mermaid
flowchart LR
    R["caller ObservedRange claims"] --> P["prove_flat: f32 interval + rounding margin on a flat side"]
    P -- none --> U["unchanged creature"]
    P -- "uuid → constant" --> F["fold_observed (#899 corpus fold) with flat map"]
    F --> B["consumer bias += w·v, zero products dropped, IF/aggregate rules"]
    B --> C["orphan cascade removes flat neuron and lone feeders"]
    C --> K{"check_frozen_topology"}
    K -- ok --> OK["Ok(ConstantFold) — candidate for the caller to score"]
    K -- break --> E["Err(FlatSquashError::FrozenTopology)"]
```

## Acceptance Criteria

- **missing** — "including f32-saturated tails (SELU, ELU, logistic, Gaussian)
  only when the actual scorer-width implementation proves the result" — reason:
  not done. Folding these needs a proof that the scalar `apply_squash` and the
  vectorised `squash_simd.rs` approximations each stay constant over the tail
  interval in f32. Until then the fold leaves such neurons as they are.

## Test Plan

- Added `neat-core/tests/flat_squash_fold.rs` (24 tests). The output oracle is
  the original creature compiled and activated on a min/mid/max grid inside the
  claimed ranges, independent of the fold. Expected biases are hand-derived
  literals. Cases:
  - Each flat side folds:
    `relu_pinned_at_zero_is_removed_with_its_zero_product`,
    `hard_tanh_saturated_high_folds_one_into_the_consumer_bias`,
    `hard_tanh_saturated_low_folds_minus_one`,
    `relu6_at_or_above_six_folds_six`, `relu6_below_zero_folds_zero`,
    `step_strictly_positive_folds_one`, `step_not_positive_folds_zero`,
    `bipolar_low_side_folds_minus_one` and `bipolar_high_side_folds_one`.
  - The margin pair
    `a_bound_that_clears_zero_by_the_rounding_margin_folds_and_one_that_does_not_is_kept`
    uses `[-1, -1e-3]` (folds) against `[-1, -1e-9]` (kept).
  - `step_whose_bound_touches_zero_from_above_is_kept` and
    `an_unmeasured_input_is_not_assumed_bounded`.
  - `a_hidden_source_is_bounded_by_its_squash_range`: a LOGISTIC source folds,
    while an IDENTITY source is kept.
  - `a_feeder_that_only_fed_the_flat_neuron_is_removed`.
  - `a_maximum_consumer_keeps_the_flat_edge`.
  - `a_zero_flat_term_into_an_if_condition_is_dropped_when_the_if_keeps_its_roles`.
  - `a_nonzero_flat_term_into_a_step_consumer_is_kept`.
  - `invalid_range_is_refused` and `a_frozen_neuron_is_never_proven_flat`.
  - `a_frozen_synapse_from_the_flat_neuron_refuses_the_fold` asserts the
    `FrozenTopology` variant.
  - `nothing_flat_leaves_the_creature_unchanged_even_with_a_zero_weight_neuron`
    is checked against `fold_observed_constants`, which does fold that neuron.
  - `a_back_edge_from_a_flat_neuron_is_not_folded`.
  - `a_sum_that_underflows_in_f32_is_not_proven_flat`: a zero-bias STEP over
    three inputs of `2^-75` with weights `2^-75` (each product rounds to 0 in
    f32, exact sum `3 · 2^-150`); the original's output is asserted as `0.25`
    and the creature must come back unchanged.
  - `a_product_that_overflows_in_f32_is_not_proven_flat`: a zero-bias
    HARD_TANH with weights `±2^100` and singleton inputs `2^30`, `2^31` (the
    exact sum `-2^130` would fold as -1, but the f32 products overflow); the
    original's output is asserted and the creature must come back unchanged.
- Red run for the two f32 cases: before the margin change both failed on
  `assert!(!folded.changed())`, and they pass after it.
- Red run: before the implementation, the file failed to compile on the missing
  API
  (`E0432: unresolved imports neat_core::FlatSquashError,
  neat_core::fold_flat_squashes`).
  One fixture was corrected during implementation:
  `step_not_positive_folds_zero` first used `[-4, 0]`, which is correctly
  declined because the margin widens the bound above 0. It now uses
  `[-4, -1e-3]`.
- No existing test was edited. The #899 suites (`observed_constant_fold`,
  `observed_constant_score`) and `compact_constant_fold` stay green with the new
  `flat` hook.
- `./quality.sh < /dev/null` passed (exit 0) on the implementation commit
  `305f509` and again with the f32 fix. That run covered fmt, clippy `-D warnings`, the full test suite
  with `flat_squash_fold` included, docs and the release build.

## Not checked

- No paired full-corpus score was run. This is a core primitive, and the
  candidate is scored by the caller.
- `cargo check --target wasm32-unknown-unknown` was not run. No wasm-only code
  changed.
- No Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.
