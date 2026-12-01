# PR Summary — Issue #836

## Summary

`ISRU` and `BentIdentity` squared their pre-activation in `f32`. Once
|x| >= 2^64 (about 1.8447e19), `x * x` overflowed to infinity, so `ISRU`
returned `0` instead of `±1`, and `BentIdentity` returned `+inf`, which has the
wrong sign for a large negative `x`.

Two new `pub(crate)` helpers in `neat-core/src/squash.rs`, `isru` and
`bent_identity`, now own the formulas. Each keeps the existing `f32` arithmetic
while `x * x` is finite and switches to `f64`, as the TypeScript does, only when
it is not. The scalar `apply_squash` arms and the batched `isru_lanes` /
`bent_identity_lanes` in `neat-core/src/squash_simd.rs` all call these helpers,
so the single-record and batched paths stay bit-identical. Closes #836.

## Spec

### Intent and Rationale

- An `ISRU` neuron whose pre-activation reached 2^64 output `0` instead of `1`.
  The jump between two adjacent `f32` values also let a one-ulp compaction
  rewrite change the output by a whole unit.
- The issue offered two fixes: compute in `f64`, or saturate when `x * x` is
  not finite. This PR does both at once. It uses the `f64` formula only on the
  overflow branch, so the saturated value comes from the real formula rather
  than a hand-written asymptote.

### Essential Design Decisions

- The `f64` branch is guarded by `!(x * x).is_finite()`, so every result that
  was finite before is bit-for-bit unchanged. Always using `f64` would move
  ordinary `ISRU` and `BentIdentity` outputs by up to one ulp, which would
  change scoring for existing creatures.
- The batched lanes call the scalar helpers instead of carrying a second copy
  of the formula. That keeps the documented exact agreement with
  `apply_squash`, but it adds one branch per lane.
- Non-finite inputs give the same result as before: NaN gives NaN,
  `isru(±inf)` gives NaN, `bent_identity(+inf)` gives `+inf`, and
  `bent_identity(-inf)` gives NaN. The new tests do not assert these; they
  follow from the code.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@3fd7a2c92640 — since
  2026-11-30T09:02:47Z (issue opened) — 1 overlapping, 0 cited by an owner, 0
  delivered by this issue — INCOMPLETE. Classification: **actionable**. The
  listed commit `bc5541095177` (#824) touches `neat-core/src/squash.rs`, but
  the base still has the unguarded `f32` formulas. The new tests below failed
  against the base code, which shows the bug was still there.
- `SquashType::is_discontinuous` is unchanged. As the issue expected, `ISRU`
  does not need to be listed now that its arithmetic no longer jumps.

## Evidence

This is a backend-only numeric fix with no UI files. The regression tests below
cover it.

## Test Plan

New tests in `neat-core/tests/squash.rs` (no existing test edited or removed):

- `isru_saturates_to_plus_or_minus_one_past_the_f32_square_overflow`:
  `apply_squash(Isru, ±x)` is exactly `±1` for x = 1.8e19, 2e19 and
  `f32::MAX`.
- `bent_identity_follows_its_asymptote_past_the_f32_square_overflow`: for
  x = 1.8e19 and 2e19, `BentIdentity(x)` equals `(1.5 * x as f64) as f32`, and
  `BentIdentity(-x)` equals `-(x / 2)` and is negative and finite.
- `batched_isru_and_bent_identity_match_scalar_past_the_f32_square_overflow`:
  `squash_x4` and `squash_x8` match `apply_squash` bit-for-bit on lanes
  `[2e19, -2e19, 1.8e19, -1.8e19]`. The 2e19 lanes are also checked against
  hand-computed expected values, so the test does not rely on the shared helper
  alone.

Red check, against the unfixed base code:

- `isru(2e19)` gave `0.0` instead of `1.0`.
- `bent_identity(-2e19)` gave `inf`.
- The batched `Isru +2e19` lane gave `0.0`.

The 1.8e19 cases already passed on base, because they sit just below 2^64. They
are boundary controls on the unchanged `f32` path.

Results on the final head:

- `cargo test -p neat-core --test squash --test score_squash_simd_parity --test mse_squash_simd_parity --test squash_profile_parity`
  passed (9, 4, 3 and 4 tests).
- `cargo test -p neat-core --lib squash_simd` passed (10 tests).
- `cargo clippy -p neat-core --all-targets -- -D warnings` passed.
- `./quality.sh < /dev/null` passed (`✅ All quality checks passed!`).

Not checked:

- `cargo check -p neat-core --target wasm32-unknown-unknown` could not run in
  this container, because the wasm32 `std` is not installed (`E0463`). The
  change uses only `f64::from` and plain float arithmetic.
- `apply_derivative`'s `BentIdentity` arm (`neat-core/src/derivative.rs`) has
  the same `x * x` overflow pattern. The issue covers only the forward squash,
  so that arm is unchanged.
