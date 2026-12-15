//! The saturated smooth tails folded by fold_flat_squashes (Issue #900): beyond 28 on the tail, the scalar and the vectorised squash each give one f32 constant.

use neat_core::squash_simd::squash_xn;
use neat_core::{SquashType, apply_squash};

fn both(squash: SquashType, x: f32) -> (f32, f32) {
    (
        apply_squash(squash, x),
        squash_xn::<1>(squash, [x]).expect("vectorised squash available")[0],
    )
}

fn check(squash: SquashType, x: f32, expected: f32) {
    let (scalar, vector) = both(squash, x);
    assert_eq!(
        scalar.to_bits(),
        expected.to_bits(),
        "{squash:?} scalar at x = {x:e}: {scalar:e}"
    );
    assert_eq!(
        vector.to_bits(),
        expected.to_bits(),
        "{squash:?} vectorised at x = {x:e}: {vector:e}"
    );
}

/// Every f32 from -28 down to -88 (negative floats grow in magnitude as the bit
/// pattern grows), then a geometric sweep out to -f32::MAX. Below about -87.34
/// the vectorised exp argument is clamped, so the exhaustive range covers every
/// distinct vectorised input.
fn sweep_negative_tail(squash: SquashType, expected: f32) {
    let mut bits = (-28.0f32).to_bits();
    let end = (-88.0f32).to_bits();
    while bits <= end {
        check(squash, f32::from_bits(bits), expected);
        bits += 1;
    }
    let mut x = -88.0f32;
    while x.is_finite() && x >= -f32::MAX {
        check(squash, x, expected);
        x *= 1.01;
    }
}

#[test]
fn elu_is_exactly_minus_one_at_and_below_minus_28() {
    sweep_negative_tail(SquashType::Elu, -1.0);
}

#[test]
fn selu_is_one_constant_at_and_below_minus_28() {
    // -(SELU_ALPHA * SELU_LAMBDA) rounded to f32, 1.7580993175506592 in f64
    const SELU_TAIL: f32 = -1.758_099_3;
    sweep_negative_tail(SquashType::Selu, SELU_TAIL);
}

#[test]
fn logistic_is_exactly_one_at_and_above_28() {
    let mut bits = 28.0f32.to_bits();
    let end = 88.0f32.to_bits();
    while bits <= end {
        check(SquashType::Logistic, f32::from_bits(bits), 1.0);
        bits += 1;
    }
    let mut x = 88.0f32;
    while x.is_finite() && x <= f32::MAX {
        check(SquashType::Logistic, x, 1.0);
        x *= 1.01;
    }
}

#[test]
fn gaussian_far_tail_differs_between_scalar_and_vectorised() {
    // The scalar exp underflows to 0 while the vectorised exp clamps its
    // argument, so no single constant exists and the fold declines GAUSSIAN.
    for x in [20.0f32, 100.0, 1.0e6] {
        let (scalar, vector) = both(SquashType::Gaussian, x);
        assert_eq!(scalar, 0.0, "scalar at {x}");
        assert!(vector > 0.0, "vectorised at {x}: {vector:e}");
    }
}
