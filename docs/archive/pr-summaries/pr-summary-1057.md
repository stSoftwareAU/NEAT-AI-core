# PR Summary — stSoftwareAU/NEAT-AI#4296

## Summary

**Before:** `apply_calculate_error` (WASM `calculate_error`) divided the
activation error by the derivative for Swish, Mish and GELU at every
pre-activation. Past each squash's global minimum the derivative is negative
and vanishes in the tail, so the error was degenerate there:

| squash | x | target | Develop | this PR | mpmath `x* − x` |
|---|---|---|---|---|---|
| Mish | −10 | 0.5 | 0 | 10.63611 | 10.6361099 |
| Mish | −20 | 1.0 | 0 | 21.127333 | 21.1273324 |
| Swish | −10 | 0.5 | −100 (clamp) | 10.738835 | 10.7388350 |
| Swish | −20 | 1.0 | −100 (clamp) | 21.278465 | 21.2784645 |
| GELU | −5 | 0.5 | −100 (clamp) | 5.6684456 | 5.6684454 |
| GELU | −10 | 1.0 | 0 | 11.14463 | 11.1446303 |

The issue's table reproduces with the targets the removed TypeScript tests
(Issue #1588) used, 0.5 and 1.0. Three faults combine:

- a positive target is reached only on the rising branch, but `Δa / f'(x)`
  with `f'(x) < 0` steps down the falling branch, away from it, and the step
  is huge, so it is the −100 clamp (Swish, GELU at −5);
- Mish's `apply_derivative` is clamped to `≥ 0` (TypeScript parity), so it is
  0 on the whole falling branch, `Δa / 0 = ±∞`, and `clamp_error` maps that
  to 0;
- GELU's slope underflows to 0 at −10, and the `unsquash` fallback's Newton
  iteration cannot leave the flat tail, so `unsquash − x = 0`.

Even a target on the falling branch itself was wrong where the tail is not
linear: Swish at x = −1.33 towards `squash(−2.08)` gave −4.47 against −0.75.

**After:** for a pre-activation on the falling branch (`x < x_min`) the error
is `x* − x`, `x*` the exact preimage of the target: on the falling branch for
a target in `[f(x_min), 0)`, on the rising branch for a target `≥ 0`, and
`x_min` itself (the minimiser of `|f(x*) − target|`) for a target below
`f(x_min)`. The ±100 clamp and the `ERROR_EPSILON` short circuit are
unchanged, and so is everything for `x ≥ x_min` and for every other squash.

With the issue's own framing, `target = squash(x + 0.5)`: Mish −10 → 0.5001733,
Swish −10 → 0.5000000, GELU −5 → 0.4986123, each the mpmath preimage of the
`f32` target (the `f32` squash rounds the target, which moves `x*` off
`x + 0.5` by up to 1.4e-3). At Swish −20 the two `f32` activations are 2.5e-8
apart, under `ERROR_EPSILON`, and at Mish −20 and GELU −10 both round to −0,
so those stay 0: there is no error to propagate. The removed TypeScript tests
used far targets (0.5, 1.0), which these points satisfy.

## Why this behaviour

The value-space error is the change in pre-activation that reaches the
target; `Δa / f'(x)` is its first-order approximation, faithful on an
increasing piece. ELU and SELU are increasing everywhere and keep that step,
taking the exact inverse once the slope is ≤ 1e-8. On the falling piece of a
non-monotone squash no slope threshold helps: the sign is wrong for every
target only the rising piece reaches, and in the tail the squash is
log-linear, so the linear step misses by `O(e^{Δx})`. Computing the preimage
exactly is the quantity the derivative step and ELU's inverse both aim at, so
it is the same rule rather than a guess. A non-convergent solve or a bracket
that does not hold panics: those are defects, not inputs to paper over.
Non-finite inputs are not routed to the solver and keep the existing path,
where `clamp_error` maps a non-finite error to 0 for every squash.

## How

- `neat-core/src/falling_branch.rs` (new, private module): `NonMonotone`
  (`Swish`, `Mish`, `Gelu`) with `x_min` from mpmath (60 digits; GELU with
  core's `f32` constants), cancellation-free `f64` value and slope
  (`x·σ(x)`; `x·u(u+2)/((u+1)²+1)` with `u = eˣ`, and `1 − 2/((u+1)²+1)`
  for `x > 0`; `x·σ(2z)`), and the preimage by bracketed, safeguarded Newton
  (Numerical Recipes' `rtsafe`): bracket `[−1000, x_min]` on the falling
  branch, `[0, 2t + 2]` on the rising branch (`f(x) ≥ x/2` for `x ≥ 0`),
  tolerance `1e-12 · max(1, |x|)`, at most 200 steps.
- `neat-core/src/error.rs`: the Swish, Mish and GELU arms call it first when
  `x < x_min`; the doc's algorithm gains the step.

No public item, type or signature changes; results change only for
Swish/Mish/GELU with `x < x_min`. Patch bump, by `version-increment`.

## Test plan

New `neat-core/tests/error_calculate_falling_branch.rs` (7 "what" tests):

- `issue_points_with_a_positive_target_step_to_the_rising_branch` — the six
  issue points, expected `x*(t) − x` from mpmath rising-branch preimages.
- `issue_points_with_a_nearby_falling_target_return_the_value_step` — the
  issue's `squash(x + 0.5)` framing against mpmath preimages of the `f32`
  targets, and the four unresolvable points pinned at 0 with the reason.
- `falling_branch_sweep_with_rising_targets_matches_the_oracle` — x from
  `x_min − 0.05` to −60 in steps of 0.37, targets 0, 0.5, 1, 2 and 37
  (795–800 cases per squash).
- `falling_branch_sweep_with_falling_targets_matches_the_oracle` — targets
  `squash(x + δ)` still past the minimum; 193 Swish, 198 Mish and 54 GELU
  cases arm the solver, with floors (150, 150, 40) so a sweep that skips
  everything fails.
- `falling_branch_target_below_the_minimum_steps_to_the_minimum` — `x_min − x`.
- `oracle_minimum_and_bisection_are_sound` — the oracle tested on its own:
  the textbook formulas' minima match the mpmath literals and bisection
  recovers known preimages on both branches.
- `rising_branch_keeps_the_first_order_step` — six rising-branch values pinned
  from Develop at c93d6ed.

The sweep oracle is a plain 200-step bisection over the textbook `f64`
formulas (`x / (1 + e^-x)`, `x · tanh(ln(1 + eˣ))`,
`0.5 · x · (1 + tanh(√(2/π)(x + 0.044715x³)))`), sharing no code with core;
every case asserts the value (tolerance `1e-5 · max(1, |expected|)`) and the
sign.

Red first: on Develop, 5 of the 7 fail (all but the oracle self-test and the
rising-branch characterisation), e.g. `issue point: Mish x=-10 target=5e-1:
error 0, expected 10.636109946326227` and `rising target: Swish
x=-1.3284645 target=0e0: error -26.428612, expected 1.3284645080566406`.

### Mutation evidence

Each mutation applied on its own against `error_calculate_falling_branch`,
`error_calculate` and `fused_error`, and reverted.

| Mutation | Result |
|---|---|
| Falling-branch test never fires (`x < x_min` → `x < −100`) | red: 5 tests |
| Swish value `σ(x)` → `σ(1.01x)` | red: 4 tests |
| Mish falling form `u(u+2)` → `u(u+2.1)` | red: falling sweep, `x + 0.5` points |
| Mish rising form `1 − 2/w` → `1 − 2.1/w` | red: issue points, rising sweep |
| GELU value `σ(2z)` → `σ(2.02z)` | red: 4 tests |
| Below-minimum preimage `x_min` → `x_min − 0.1` | red: below-minimum test |
| Falling/rising split `t < 0` → `t < −0.01` | red: falling sweep, `x + 0.5` points |
| Tolerance `1e-12` → `1e-2` | red: 3 tests |
| Mish `x_min` → −1.0 | red: falling sweep, below-minimum test |
| Swish dispatch removed | red: 5 tests |
| Mish dispatch removed | red: 5 tests |
| GELU dispatch removed | red: 5 tests |
| Error sign `x* − x` → `x − x*` | red: 5 tests |
| Swish slope ×1000 | survives |
| `rtsafe` "Newton too slow" guard removed | survives |

The two survivors change only how fast `rtsafe` converges, never where: the
bracket and bisection fix the root, and a wrong slope moves the stopping point
by `tolerance × error factor` (1e-12 × 1000 here), far below `f32`. They are
equivalent mutants for every observable result.

### Gates

- [x] `cargo +1.99.0 test --workspace` — 2564 passed, 0 failed, 1 ignored.
- [x] `cargo +1.99.0 fmt --all --check`, `clippy --workspace --all-targets
  --all-features -- -D warnings`, `check --all-features`, doctests,
  `scripts/check-f32-rewrite-isolation.sh`, `cargo doc -D warnings`,
  `scripts/lockfile-freshness.sh --check` — clean.
- [x] codespell on the changed files — clean.
- [ ] `./quality.sh` in full: stops at the bats suite on the 6 cases that fail
  on untouched Develop in this environment (5 `runlib.bats`, 1
  `bump_deps.bats`); `cargo-deny` is not installed here and the release build
  was not run locally. CI runs them.
- `neat-cli/tests/scorer.rs` failed once locally with `Text file busy (os error
  26)` (a spawn race in the stub, unrelated to this change) and passed on the
  re-runs.

## Follow-up for NEAT-AI

After this release, NEAT-AI moves its `neatCore` pin and restores the
Mish/Swish/GELU cases in `test/methods/activations/VanishingGradientError.ts`
against `calculateError(name, …)` (Issue #4296's second criterion).
