# PR summary — Issue #900: fold saturated smooth tails on the scored corpus

## Summary

PR #984 added `fold_flat_squashes` for RELU, RELU6, HARD_TANH, STEP and BIPOLAR.
This PR delivers what #984 left open: f32-saturated smooth tails, folded "only
when the actual scorer-width implementation proves the result".

- A hidden SELU or ELU whose widened preactivation interval is at or below -28,
  or a LOGISTIC at or above 28, is now proven constant
  (`neat-core/src/compact_flat_squash.rs`, `SMOOTH_TAIL`). SELU gives
  `-(SELU_ALPHA · SELU_LAMBDA)` rounded to f32, ELU gives -1 and LOGISTIC
  gives 1.
- The constant is the scorer's own activation at both widened ends. Two paths
  are evaluated: the scalar `inline_squash` (which defers to `apply_squash`) and
  the vectorised `squash_simd::squash_xn` that the batched scorer uses. Both go
  through the range clamp, and all four values must agree bit for bit
  (`scorer_activation`). This check now also covers the flat squashes from #984.
- GAUSSIAN and the LOGISTIC negative tail are never proven. Far out, the scalar
  exp underflows to 0, but the vectorised `exp_approx` clamps its argument and
  stays a tiny nonzero value. The scorer's two paths therefore never share one
  constant.
- Folding still goes through the #899 corpus fold with the same rules: no
  zero-weight or fake support edge (#908), aggregate and IF terms kept, and the
  #894 orphan cascade.

Closes #900.

## Spec

### Intent and Rationale

- The owner comments fold SELU, ELU and logistic tails "once each preactivation
  is far enough onto the tail that the scorer's squash cannot move". The proof
  needs every scorer path to round to the same constant, not just the scalar
  formula. A record in a full SIMD group is squashed by `squash_xn`, while a
  remainder record goes through `inline_squash`.
- The rule needed no new folding code: the tail sides join the existing
  `on_flat_side` closed set. Only the value check was widened to cover every
  path.

### Essential Design Decisions

- Threshold 28, fixed. Beyond it the exponential term is at most about
  `exp(-28) ≈ 6.9e-13`, far below 2^-25. That is the smallest term the ELU
  `-1 + e` can absorb, and it is tighter than SELU's `-α + α·e` and logistic's
  `1 + e`. The scalar f64 SELU path also needs the f64 product `α·λ` to sit
  further from an f32 rounding midpoint than its tail term `α·λ·e` (at most
  about 1.2e-12). It does: the f64 product of the two f32 constants is
  1.7580993463430303, which rounds to the f32 1.7580993175506592, and the
  midpoint above that is 1.758099377155304. The gap is about 3.08e-8.
- Constancy between the two ends comes from this absorption, not from the end
  values alone. The vectorised path is proven by an exhaustive sweep, because
  `exp_approx` clamps its argument below about -87.34, so every distinct input
  it sees lies in the swept range. The scalar path rests on libm's sub-ulp
  accuracy and is swept on the host.
- The bound must clear 28 after the rounding margin. A bound that only reaches
  -28 is kept (`a_smooth_tail_bound_that_reaches_minus_28_is_kept`).
- GAUSSIAN is declined, not folded to either path's value. Folding the
  vectorised constant would be wrong on the scalar remainder path, and the
  reverse is just as wrong. The owner's Gaussian comment removed tiny-product
  edges (the #895 territory), not a folded neuron.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4309b1f995bc — since
  2026-12-04T07:36:06Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classified **actionable**. PR #984 (merged as
  4309b1f) delivered the non-smooth squashes and recorded the smooth tails as
  the open remainder, which this PR implements.
- #904 (input removal for a still-live saturated neuron) is not touched.

## Evidence

Library change, no UI files. No public signature changes. The README "Flat
squashes on the scored corpus (Issue #900)" paragraph now lists the new tails,
the multi-path value check and why GAUSSIAN is declined.

```mermaid
flowchart LR
    R["ObservedRange claims"] --> P["f32 interval + rounding margin"]
    P --> S{"flat side? RELU/RELU6/HARD_TANH/STEP/BIPOLAR, or SELU/ELU ≤ -28, LOGISTIC ≥ 28"}
    S -- no --> K["neuron kept"]
    S -- yes --> V{"inline_squash and squash_xn, clamped, agree bit for bit at both ends?"}
    V -- no --> K
    V -- yes --> F["fold_observed (#899) → bias += w·v, orphan cascade (#894)"]
```

## Test Plan

- New `neat-core/tests/flat_squash_tails.rs` pins the invariant the fold relies
  on, through the public `apply_squash` and `squash_simd::squash_xn`. Expected
  values are literals.
  - `elu_is_exactly_minus_one_at_and_below_minus_28`,
    `selu_is_one_constant_at_and_below_minus_28` and
    `logistic_is_exactly_one_at_and_above_28` check every f32 from 28 to 88 on
    the tail, then a geometric sweep to `f32::MAX`, on both paths.
  - `gaussian_far_tail_differs_between_scalar_and_vectorised` shows why GAUSSIAN
    is declined.
- `neat-core/tests/flat_squash_fold.rs` has seven new tests. The output oracle
  is the original creature activated on a grid inside the claimed ranges.
  - Fold cases with literal biases:
    `selu_on_its_negative_tail_folds_its_f32_constant`,
    `elu_on_its_negative_tail_folds_minus_one` and
    `logistic_on_its_positive_tail_folds_one`.
  - Boundary pair: `a_smooth_tail_bound_that_reaches_minus_28_is_kept` (-28
    kept, -28.01 folds).
  - Kept cases: `the_negative_logistic_tail_is_kept`,
    `a_far_gaussian_tail_is_kept` and `a_smooth_tail_short_of_28_is_kept`.
- Red run: before the source change, the three fold cases and the -28.01 half of
  the boundary test failed
  (`assertion failed: !has_neuron(&folded.creature,
  "r")`). The kept cases and
  all 24 existing tests passed. After the change, 31 of 31 pass and
  `flat_squash_tails` passes 4 of 4.
- No existing test was edited. `observed_constant_fold` (20) and
  `frozen_host_rewrites` (10) stay green.
- `./quality.sh < /dev/null` exited 0 on the head (fmt, clippy `-D warnings`,
  the full test suite including both files, docs and the release build).

## Not checked

- The scalar sweep ran on this host's libm only. The wasm builds' `libm` is not
  swept, and `cargo check --target wasm32-unknown-unknown` was not run. No
  wasm-only code changed.
- No paired full-corpus score was run. The candidate is scored by the caller.
- No Spec or Standards reviewer was dispatched, because the issue states no
  acceptance-criteria list.
