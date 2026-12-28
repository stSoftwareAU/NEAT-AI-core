//! `apply_calculate_error` on the falling branch of the non-monotone squashes
//! Swish, Mish and GELU (stSoftwareAU/NEAT-AI#4296).
//!
//! Each of the three falls from `0⁻` (as `x → −∞`) to a single global minimum
//! `f(x_min) = f_min`, then rises without bound. The value-space error of a
//! neuron whose pre-activation `x` sits on the falling branch (`x < x_min`) is
//! the distance from `x` to the preimage of the target activation:
//!
//! * a target in `[f_min, 0)` is reached on the falling branch itself;
//! * a target `≥ 0` is reached only on the rising branch;
//! * a target `< f_min` is reached nowhere, and the closest activation the
//!   squash can produce is `f_min`, at `x_min`.
//!
//! The expected values here come from two oracles that share no code with
//! `neat-core`: literals computed with `mpmath` at 60 significant digits
//! (the minima, and the rising-branch preimages of the targets the removed
//! TypeScript tests used), and a plain 200-step bisection over the textbook
//! `f64` formulas (`x / (1 + e^-x)`, `x · tanh(ln(1 + e^x))`,
//! `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 x³)))`), for the sweeps.

use neat_core::squash::apply_squash;
use neat_core::{SquashType, apply_calculate_error};

/// `ERROR_EPSILON` and `MAX_ERROR_MAGNITUDE` from `neat_core::error`, the
/// short circuit and the clamp that bound every result.
const ERROR_EPSILON: f32 = 1e-6;
const MAX_ERROR_MAGNITUDE: f64 = 100.0;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Swish,
    Mish,
    Gelu,
}

const KINDS: [Kind; 3] = [Kind::Swish, Kind::Mish, Kind::Gelu];

impl Kind {
    fn squash_type(self) -> SquashType {
        match self {
            Kind::Swish => SquashType::Swish,
            Kind::Mish => SquashType::Mish,
            Kind::Gelu => SquashType::Gelu,
        }
    }

    /// `x_min`, from `mpmath.findroot` on `mpmath.diff(f)` at 60 digits.
    /// GELU uses the `f32` constants core squashes with (`0.044715f32`,
    /// `0.7978846f32`), so its minimum is that function's minimum.
    fn x_min(self) -> f64 {
        match self {
            Kind::Swish => -1.278_464_542_761_074,
            Kind::Mish => -1.192_431_214_515_495_2,
            Kind::Gelu => -0.752_461_404_408_722_6,
        }
    }

    /// `f(x_min)`, same derivation.
    fn f_min(self) -> f64 {
        match self {
            Kind::Swish => -0.278_464_542_761_073_8,
            Kind::Mish => -0.308_843_413_017_250_4,
            Kind::Gelu => -0.170_040_746_105_594_33,
        }
    }

    /// Textbook `f64` formula: the oracle's own definition of the squash.
    fn naive(self, x: f64) -> f64 {
        match self {
            Kind::Swish => x / (1.0 + (-x).exp()),
            Kind::Mish => x * (1.0 + x.exp()).ln().tanh(),
            Kind::Gelu => {
                let c = f64::from(0.044_715_f32);
                let s = f64::from(0.797_884_6_f32);
                0.5 * x * (1.0 + (s * (x + c * x * x * x)).tanh())
            }
        }
    }
}

/// Plain bisection for `naive(x) = t` on one monotone branch.
fn oracle_preimage(kind: Kind, t: f64, falling: bool) -> f64 {
    let (mut lo, mut hi) = if falling {
        (-200.0, kind.x_min())
    } else {
        (kind.x_min(), 2.0 * t.abs() + 2.0)
    };
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let above = kind.naive(mid) > t;
        // Falling: f(mid) > t means the root is to the right of mid.
        if above == falling {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The value-space error the module doc defines, clamped as core clamps,
/// and 0 where the activations differ by less than `ERROR_EPSILON`.
fn oracle_error(kind: Kind, current_value: f32, target: f32) -> f64 {
    let current = apply_squash(kind.squash_type(), current_value);
    if (target - current).abs() < ERROR_EPSILON {
        return 0.0;
    }
    let x = f64::from(current_value);
    let t = f64::from(target);
    let preimage = if t < kind.f_min() {
        kind.x_min()
    } else if t < 0.0 {
        oracle_preimage(kind, t, true)
    } else {
        oracle_preimage(kind, t, false)
    };
    (preimage - x).clamp(-MAX_ERROR_MAGNITUDE, MAX_ERROR_MAGNITUDE)
}

fn assert_matches_oracle(kind: Kind, x: f32, target: f32, expected: f64, label: &str) {
    let current = apply_squash(kind.squash_type(), x);
    let error = apply_calculate_error(kind.squash_type(), current, target, x);
    let tol = 1e-5 * expected.abs().max(1.0);
    assert!(
        (f64::from(error) - expected).abs() <= tol,
        "{label}: {kind:?} x={x} target={target:e}: error {error}, expected {expected} (tol {tol})"
    );
    assert_eq!(
        error.partial_cmp(&0.0),
        expected.partial_cmp(&0.0),
        "{label}: {kind:?} x={x}: error {error} has the wrong sign for {expected}"
    );
}

/// The oracle itself: the textbook formulas have their minimum where the
/// `mpmath` literals put it, and bisection recovers a known preimage on each
/// branch.
#[test]
fn oracle_minimum_and_bisection_are_sound() {
    for kind in KINDS {
        let (xm, fm) = (kind.x_min(), kind.f_min());
        assert!(
            (kind.naive(xm) - fm).abs() < 1e-12,
            "{kind:?}: naive(x_min) = {}, expected f_min = {fm}",
            kind.naive(xm)
        );
        assert!(kind.naive(xm - 1e-3) > fm && kind.naive(xm + 1e-3) > fm);
        // GELU's textbook `1 + tanh(z)` cancels to nothing below about
        // x = −6 in f64, past where its f32 squash is already −0 (x ≈ −5.3).
        let deep = if matches!(kind, Kind::Gelu) {
            -4.5
        } else {
            -9.5
        };
        for x in [deep, -3.0, xm - 0.01] {
            let back = oracle_preimage(kind, kind.naive(x), true);
            assert!((back - x).abs() < 1e-9, "{kind:?}: falling {x} -> {back}");
        }
        for x in [xm + 0.01, 0.3, 2.0, 7.0] {
            let back = oracle_preimage(kind, kind.naive(x), false);
            assert!((back - x).abs() < 1e-9, "{kind:?}: rising {x} -> {back}");
        }
    }
}

/// The issue's points with the targets the removed TypeScript tests used
/// (Issue #1588): a positive target is reached only on the rising branch, so
/// the error is `f⁻¹(t) − x` with `f⁻¹(t)` the `mpmath` rising-branch preimage.
/// Before the fix these were 0 (Mish, GELU −10) or the −100 clamp (Swish,
/// GELU −5): the first-order step `Δa / f'(x)` points down the falling branch,
/// away from a target that only the rising branch reaches.
#[test]
fn issue_points_with_a_positive_target_step_to_the_rising_branch() {
    // (kind, x, target, mpmath f⁻¹(target) on the rising branch)
    let cases: [(Kind, f32, f32, f64); 6] = [
        (Kind::Mish, -10.0, 0.5, 0.636_109_946_326_227_6),
        (Kind::Mish, -20.0, 1.0, 1.127_332_431_855_187_4),
        (Kind::Swish, -10.0, 0.5, 0.738_835_031_131_607_8),
        (Kind::Swish, -20.0, 1.0, 1.278_464_542_761_074),
        (Kind::Gelu, -5.0, 0.5, 0.668_445_403_908_680_6),
        (Kind::Gelu, -10.0, 1.0, 1.144_630_303_193_858_7),
    ];
    for (kind, x, target, preimage) in cases {
        // e.g. Mish x = −10, t = 0.5: 0.63611 − (−10) = 10.63611.
        let expected = preimage - f64::from(x);
        assert!(expected > 0.0 && expected < MAX_ERROR_MAGNITUDE);
        assert_matches_oracle(kind, x, target, expected, "issue point");
    }
}

/// The issue's own framing, `target = squash(x + 0.5)`: a target on the
/// falling branch, so the preimage is `x + 0.5` up to the `f32` rounding of
/// the two squashes, and the error is `0.5`. Where `f32` cannot tell the two
/// activations apart by `ERROR_EPSILON` (Swish at −20: `−4.12e-8` against
/// `−6.63e-8`), or rounds both to `−0` (Mish at −20, GELU at −10), there is no
/// error left to propagate and the documented short circuit returns 0.
#[test]
fn issue_points_with_a_nearby_falling_target_return_the_value_step() {
    // (kind, x, mpmath x* − x for the f32 target squash(x + 0.5)): the
    // f32 squash rounds the target, so x* is x + 0.5 only to about 1e-3.
    let resolvable: [(Kind, f32, f64); 3] = [
        (Kind::Mish, -10.0, 0.500_173_283_9),
        (Kind::Swish, -10.0, 0.500_000_020_4),
        (Kind::Gelu, -5.0, 0.498_612_300_8),
    ];
    for (kind, x, expected) in resolvable {
        let current = apply_squash(kind.squash_type(), x);
        let target = apply_squash(kind.squash_type(), x + 0.5);
        assert!((target - current).abs() >= ERROR_EPSILON);
        assert!((expected - 0.5).abs() < 2e-3);
        assert_matches_oracle(kind, x, target, expected, "x + 0.5 (mpmath)");
        assert_matches_oracle(kind, x, target, oracle_error(kind, x, target), "x + 0.5");
    }

    let unresolvable: [(Kind, f32); 4] = [
        (Kind::Mish, -20.0),
        (Kind::Swish, -20.0),
        (Kind::Gelu, -10.0),
        (Kind::Gelu, -20.0),
    ];
    for (kind, x) in unresolvable {
        let current = apply_squash(kind.squash_type(), x);
        let target = apply_squash(kind.squash_type(), x + 0.5);
        assert!((target - current).abs() < ERROR_EPSILON);
        let error = apply_calculate_error(kind.squash_type(), current, target, x);
        assert_eq!(error, 0.0, "{kind:?} x={x}: below ERROR_EPSILON");
    }
}

/// Pre-activations swept down the falling branch (an off-grid step so no
/// point lands on a round number), against targets on the rising branch.
#[test]
fn falling_branch_sweep_with_rising_targets_matches_the_oracle() {
    for kind in KINDS {
        let mut checked = 0;
        let mut x = kind.x_min() as f32 - 0.05;
        while x > -60.0 {
            for target in [0.0_f32, 0.5, 1.0, 2.0, 37.0] {
                let expected = oracle_error(kind, x, target);
                assert_matches_oracle(kind, x, target, expected, "rising target");
                checked += 1;
            }
            x -= 0.37;
        }
        // (60 − 1.33) / 0.37 ≈ 158 points for each of the 5 targets.
        assert!(checked > 5 * 150, "{kind:?}: only {checked} cases");
    }
}

/// The same sweep against targets on the falling branch itself: the
/// activation of a nearby pre-activation that is still past the minimum.
#[test]
fn falling_branch_sweep_with_falling_targets_matches_the_oracle() {
    for kind in KINDS {
        let mut checked = 0;
        let mut x = kind.x_min() as f32 - 0.05;
        while x > -60.0 {
            for delta in [-0.75_f32, -0.25, 0.25, 0.5, 1.5] {
                let moved = x + delta;
                if f64::from(moved) >= kind.x_min() {
                    continue;
                }
                let current = apply_squash(kind.squash_type(), x);
                let target = apply_squash(kind.squash_type(), moved);
                if (target - current).abs() < ERROR_EPSILON || target >= 0.0 {
                    continue;
                }
                let expected = oracle_error(kind, x, target);
                assert_matches_oracle(kind, x, target, expected, "falling target");
                checked += 1;
            }
            x -= 0.37;
        }
        // f32 resolves a 1e-6 activation step down to about x = −15 for Swish
        // and Mish (about 39 points × 5 deltas, 193 and 198 cases) and to about
        // x = −4.8 for GELU, whose tail falls as e^(−0.07 x³) (54 cases).
        let floor = if matches!(kind, Kind::Gelu) { 40 } else { 150 };
        assert!(checked >= floor, "{kind:?}: only {checked} cases");
    }
}

/// A target below the squash's minimum is reached nowhere; the closest
/// activation is `f_min`, at `x_min`, so the error is `x_min − x`.
#[test]
fn falling_branch_target_below_the_minimum_steps_to_the_minimum() {
    for kind in KINDS {
        let target = (kind.f_min() - 0.05) as f32;
        for x in [-1.5_f32, -4.0, -10.0, -30.0] {
            if f64::from(x) >= kind.x_min() {
                continue;
            }
            let expected = kind.x_min() - f64::from(x);
            assert_matches_oracle(kind, x, target, expected, "below minimum");
        }
    }
}

/// The rising branch keeps its first-order step `Δa / f'(x)`: values pinned
/// from the pre-change implementation (Develop at c93d6ed), e.g. Swish at
/// x = 1 towards squash(2): (1.761594 − 0.731059) / 0.927671 = 1.110885.
/// Mish divides by its true slope since #1103: at x = 1 towards squash(2),
/// (1.943959 − 0.865098) / 1.049036 = 1.028430.
#[test]
fn rising_branch_keeps_the_first_order_step() {
    let cases: [(SquashType, f32, f32, f32); 6] = [
        (SquashType::Swish, 1.0, 2.0, 1.110_885_1),
        (SquashType::Swish, -1.0, -0.5, 1.108_415_1),
        (SquashType::Mish, 1.0, 2.0, 1.028_430_2),
        (SquashType::Mish, -1.0, -0.5, 1.395_849_6),
        (SquashType::Gelu, 1.0, 2.0, 1.028_109_6),
        (SquashType::Gelu, -0.5, 0.0, 1.163_280_4),
    ];
    for (squash, x, moved, expected) in cases {
        let current = apply_squash(squash, x);
        let target = apply_squash(squash, moved);
        let error = apply_calculate_error(squash, current, target, x);
        assert!(
            (error - expected).abs() < 1e-5,
            "{squash:?} x={x}: error {error}, expected {expected}"
        );
    }
}
