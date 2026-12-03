## Summary

`apply_derivative(SquashType::BentIdentity, x)` returned `1.0` for every finite
input with |x| >= 2^64. The cause was the f32 square `x * x` overflowing to
infinity. The BentIdentity arm in `neat-core/src/derivative.rs` now keeps the
existing f32 expression while `x * x` is finite, and computes in f64 only once
it overflows. Large positive inputs now return `1.5` and large negative inputs
return `0.5`, as the formula requires. Closes #875.

## Spec

### Intent and Rationale

- The fix follows the forward-activation fix for #836 (`bent_identity` in
  `neat-core/src/squash.rs`): an f32 path guarded by `(x * x).is_finite()`, with
  an f64 fallback. The forward and derivative paths now handle the overflow the
  same way.
- `apply_calculate_error` (`neat-core/src/error.rs`) gets its BentIdentity slope
  from `apply_derivative`, so it picks up the fix with no change of its own.

### Essential Design Decisions

- Every input whose f32 square is finite still takes the original f32
  expression, so its result is bit-identical to before. Only inputs that
  previously gave `1.0` from overflow take the f64 path.
- Infinite and NaN inputs behave as before (`NaN`). The issue covers finite
  inputs only.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@b71977584137 — since
  2026-12-01T19:49:50Z (issue opened). Classification: **actionable**. The
  worker's check was unverified, so I ran
  `gh api "repos/stSoftwareAU/NEAT-AI-core/commits?sha=Develop&since=2026-12-01T19:49:50Z&path=…"`
  for `neat-core/src/derivative.rs` and `INTENT.md`. Neither has a commit in
  that window.
- `apply_unsquash` (`neat-core/src/unsquash.rs`) has its own BentIdentity Newton
  iteration. It returns early at `|x| >= 1e10` (`OVERFLOW_LIMIT`), so this
  overflow never reaches it, and it is unchanged.

## Evidence

Backend-only numeric fix. No UI files are touched.

- #836: ISRU and BentIdentity square the pre-activation in f32 and return wrong
  values from |x| >= 2^64 (the forward fix this one mirrors; closed).
- Red run on the unfixed `derivative.rs`, `cargo test --test derivative`:
  `bent_identity_derivative_survives_square_overflow` failed with `left: 1.0` /
  `right: 1.5` (15 passed, 1 failed).
- Green after the fix: 16 passed, 0 failed.

## Test Plan

Added to `neat-core/tests/derivative.rs`. Each test calls the public
`apply_derivative`:

- `bent_identity_derivative_survives_square_overflow`: for 2^64, `2e19`, and
  `f32::MAX`, it first asserts that `x * x` overflows f32. It then expects
  exactly `1.5` for `x` and `0.5` for `-x`. Failed before the fix, passes after.
- `bent_identity_derivative_just_below_square_overflow_stays_finite_and_exact`:
  uses the largest f32 below 2^64. It asserts that its square is still finite,
  then expects exactly `1.5` / `0.5`. This pins the existing f32 path on the
  other side of the boundary and was green on base, as expected.
- `bent_identity_derivative_matches_formula_for_ordinary_inputs`: `0 → 1.0`,
  `4/3 → 1.4`, `-4/3 → 0.6`. These are ordinary inputs and were green on base,
  as expected.
- No existing test was edited.
- `./quality.sh < /dev/null` on the head commit exited 0 with "All quality
  checks passed!" (fmt, clippy and `cargo test --workspace` included).

Not done: the wasm targets were not compiled. The change is plain scalar Rust
with no `cfg` or SIMD code. No other risks remain.
