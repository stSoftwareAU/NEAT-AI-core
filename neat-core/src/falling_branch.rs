//! Value-space error on the falling branch of the non-monotone squashes
//! Swish, Mish and GELU (stSoftwareAU/NEAT-AI#4296).
//!
//! Each of the three falls from `0⁻` (as `x → −∞`) to one global minimum
//! `f(x_min)`, then rises without bound:
//!
//! | squash | `x_min` | `f(x_min)` |
//! |---|---|---|
//! | Swish | −1.2784645 | −0.2784645 |
//! | Mish | −1.1924312 | −0.3088434 |
//! | GELU (tanh form, core's `f32` constants) | −0.7524614 | −0.1700407 |
//!
//! [`crate::apply_calculate_error`] returns the change in pre-activation that
//! moves the activation to the target. On a monotone piece its first-order
//! step `Δa / f'(x)` approximates that change, but on the falling piece it
//! does not: the slope is negative, so a target only the rising piece reaches
//! (any target `≥ 0`) gets a step down the tail, away from it, and the slope
//! vanishes exponentially (super-exponentially for GELU), so the step is the
//! ±100 clamp, or 0 once the slope underflows. Mish was 0 on the whole
//! falling piece, because its derivative is clamped to `≥ 0` for TypeScript
//! parity. In the tail the squash is log-linear rather than linear, so no
//! threshold on the slope makes the first-order step right there.
//!
//! So for `x < x_min` the error is computed exactly, as `x* − x` with `x*` the
//! preimage of the target:
//!
//! * a target in `[f(x_min), 0)` is reached on the falling piece itself, so
//!   `x*` is the falling-piece preimage;
//! * a target `≥ 0` is reached only on the rising piece, so `x*` is the
//!   rising-piece preimage;
//! * a target below `f(x_min)` is reached nowhere; `f(x_min)` is the closest
//!   activation the squash can produce, so `x* = x_min` (the minimiser of
//!   `|f(x*) − target|`).
//!
//! The preimage is found in `f64` with a bracketed, safeguarded Newton
//! iteration (Numerical Recipes' `rtsafe`) on formulas rewritten so that no
//! intermediate cancels or overflows: `x · σ(x)` for Swish,
//! `x · u(u+2) / ((u+1)² + 1)` with `u = eˣ` for Mish (the closed form of
//! `tanh(ln(1+u))`), and `x · σ(2z)` for GELU (`½(1 + tanh z) = σ(2z)`). The
//! bracket always holds the root and every iteration at least halves the
//! step, so the iteration converges; a bracket that does not hold, or one that
//! does not converge, is a defect here and panics.

use crate::squash::{GELU_COEFF, SQRT_2_OVER_PI};

/// The non-monotone squashes whose falling piece this module covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NonMonotone {
    Swish,
    Mish,
    Gelu,
}

/// Left end of the falling-piece bracket. Every squash here is `−0` in `f64`
/// at this point, above the smallest negative `f32` target (`−1.4e-45`),
/// whose preimage is near −108 for Swish and Mish and −11 for GELU.
const FALLING_FLOOR: f64 = -1000.0;

/// `rtsafe` stops once the step is below this, relative to `max(1, |x|)`:
/// far below the `f32` resolution of the returned error.
const RELATIVE_TOLERANCE: f64 = 1e-12;

/// Bisection alone reaches the tolerance from `FALLING_FLOOR` in about 50
/// steps, and `rtsafe` never takes a step longer than half its last one.
const MAX_STEPS: usize = 200;

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl NonMonotone {
    /// The pre-activation of the squash's global minimum, from `mpmath`
    /// `findroot` on `diff(f)` at 60 digits.
    pub(crate) const fn x_min(self) -> f64 {
        match self {
            NonMonotone::Swish => -1.278_464_542_761_074,
            NonMonotone::Mish => -1.192_431_214_515_495_2,
            NonMonotone::Gelu => -0.752_461_404_408_722_6,
        }
    }

    /// `(f(x), f'(x))` in `f64`, without cancellation or overflow for any
    /// finite `x` this module evaluates.
    fn value_and_slope(self, x: f64) -> (f64, f64) {
        match self {
            NonMonotone::Swish => {
                // f = x σ(x), f' = σ(x) + x σ(x) σ(−x)
                let s = sigmoid(x);
                (x * s, s + x * s * sigmoid(-x))
            }
            NonMonotone::Mish => {
                // f = x t, t = tanh(ln(1 + u)) = ((u+1)² − 1) / ((u+1)² + 1)
                // f' = t + x (1 − t²) σ(x)
                let u = x.exp();
                let w = (u + 1.0) * (u + 1.0) + 1.0;
                let t = if x <= 0.0 {
                    u * (u + 2.0) / w
                } else {
                    1.0 - 2.0 / w
                };
                (x * t, t + x * (1.0 - t * t) * sigmoid(x))
            }
            NonMonotone::Gelu => {
                // f = x σ(2z), z = k (x + c x³)
                // f' = σ(2z) + 2x σ(2z) σ(−2z) k (1 + 3c x²)
                let c = f64::from(GELU_COEFF);
                let k = f64::from(SQRT_2_OVER_PI);
                let z = k * (x + c * x * x * x);
                let s = sigmoid(2.0 * z);
                let slope = s + 2.0 * x * s * sigmoid(-2.0 * z) * k * (1.0 + 3.0 * c * x * x);
                (x * s, slope)
            }
        }
    }

    /// Is a neuron at `current_value`, asked for `target_activation`, on the
    /// falling piece? Non-finite inputs are not: they keep the per-squash
    /// path, whose clamp maps a non-finite error to 0.
    #[inline]
    pub(crate) fn on_falling_branch(self, current_value: f32, target_activation: f32) -> bool {
        current_value.is_finite()
            && target_activation.is_finite()
            && f64::from(current_value) < self.x_min()
    }

    /// `x* − x` for a neuron on the falling piece, unclamped (see the module
    /// documentation for which preimage `x*` is).
    #[inline(never)]
    pub(crate) fn falling_branch_error(self, target_activation: f32, current_value: f32) -> f64 {
        debug_assert!(self.on_falling_branch(current_value, target_activation));
        let x = f64::from(current_value);
        let t = f64::from(target_activation);
        let x_min = self.x_min();
        let (f_min, _) = self.value_and_slope(x_min);
        let preimage = if t <= f_min {
            x_min
        } else if t < 0.0 {
            self.preimage(t, FALLING_FLOOR, x_min, x, true)
        } else {
            // f(0) = 0 and f(x) ≥ x/2 for x ≥ 0, so f(2t + 2) ≥ t + 1 > t.
            self.preimage(t, 0.0, 2.0 * t + 2.0, t, false)
        };
        preimage - x
    }

    /// The `x` in `[lo, hi]` with `f(x) = t`, where `f` is monotone on the
    /// bracket: decreasing when `falling`, increasing otherwise. Safeguarded
    /// Newton (`rtsafe`): a Newton step is taken only when it stays inside
    /// the bracket and is at most half the step before it; otherwise the
    /// bracket is bisected.
    fn preimage(self, t: f64, mut lo: f64, mut hi: f64, start: f64, falling: bool) -> f64 {
        // h is increasing on the bracket in both cases.
        let sign = if falling { -1.0 } else { 1.0 };
        let h = |x: f64| {
            let (f, slope) = self.value_and_slope(x);
            (sign * (f - t), sign * slope)
        };
        let (h_lo, _) = h(lo);
        let (h_hi, _) = h(hi);
        assert!(
            h_lo <= 0.0 && h_hi >= 0.0,
            "{self:?} preimage of {t:e}: bracket [{lo}, {hi}] does not hold the root \
             (h = {h_lo:e}, {h_hi:e}); this is a defect in neat-core's falling_branch"
        );
        if h_lo == 0.0 {
            return lo;
        }
        if h_hi == 0.0 {
            return hi;
        }

        let mut x = start.clamp(lo, hi);
        let mut step_before = hi - lo;
        let mut step = step_before;
        let (mut hx, mut slope) = h(x);
        for _ in 0..MAX_STEPS {
            let newton_leaves_bracket = ((x - hi) * slope - hx) * ((x - lo) * slope - hx) > 0.0;
            let newton_too_slow = (2.0 * hx).abs() > (step_before * slope).abs();
            if slope.is_nan() || slope <= 0.0 || newton_leaves_bracket || newton_too_slow {
                step_before = step;
                step = 0.5 * (hi - lo);
                x = lo + step;
            } else {
                step_before = step;
                step = hx / slope;
                x -= step;
            }
            if step.abs() <= RELATIVE_TOLERANCE * x.abs().max(1.0) {
                return x;
            }
            (hx, slope) = h(x);
            if hx == 0.0 {
                return x;
            }
            if hx < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
        }
        panic!(
            "{self:?} preimage of {t:e}: rtsafe did not converge in {MAX_STEPS} steps \
             (bracket [{lo}, {hi}]); this is a defect in neat-core's falling_branch"
        );
    }
}
