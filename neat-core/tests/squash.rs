//! Squash activation tests (moved from `src/squash.rs`).

use neat_core::squash::{SquashType, apply_squash};
use neat_core::squash_simd::{squash_x4, squash_x8};

#[test]
fn test_relu() {
    assert_eq!(apply_squash(SquashType::Relu, 1.0), 1.0);
    assert_eq!(apply_squash(SquashType::Relu, -1.0), 0.0);
    assert_eq!(apply_squash(SquashType::Relu, 0.0), 0.0);
}

#[test]
fn test_tanh() {
    let result = apply_squash(SquashType::Tanh, 0.0);
    assert!((result - 0.0).abs() < 1e-6);
}

#[test]
fn test_logistic() {
    let result = apply_squash(SquashType::Logistic, 0.0);
    assert!((result - 0.5).abs() < 1e-6);
}

// --- Output clamping tests (#2151) ---

#[test]
fn test_tan_clamped_f32() {
    // Near asymptote: should be clamped to ±1000
    let near_pi_half = std::f32::consts::FRAC_PI_2 - 1e-7;
    let result = apply_squash(SquashType::Tan, near_pi_half);
    assert!(result.is_finite(), "TAN f32 near asymptote not finite");
    assert!(
        result.abs() <= 1000.0,
        "TAN f32 near asymptote exceeded 1000: {}",
        result
    );
}

#[test]
fn test_square_clamped_f32() {
    let result = apply_squash(SquashType::Square, 1e15);
    assert!(result.is_finite(), "SQUARE f32 large input not finite");
    assert!(result <= 1e6, "SQUARE f32 exceeded 1e6: {}", result);
}

#[test]
fn test_cube_clamped_f32() {
    let result = apply_squash(SquashType::Cube, 1e10);
    assert!(result.is_finite(), "CUBE f32 large positive not finite");
    assert!(result <= 1e6, "CUBE f32 positive exceeded 1e6: {}", result);

    let result_neg = apply_squash(SquashType::Cube, -1e10);
    assert!(result_neg.is_finite(), "CUBE f32 large negative not finite");
    assert!(
        result_neg >= -1e6,
        "CUBE f32 negative below -1e6: {}",
        result_neg
    );
}

// Issue #836: `x * x` overflows f32 from |x| >= 2^64 (~1.8447e19).

#[test]
fn isru_saturates_to_plus_or_minus_one_past_the_f32_square_overflow() {
    // x / sqrt(1 + x^2) tends to +/-1 as |x| grows; at these magnitudes the
    // f64 evaluation rounds to exactly +/-1.
    for x in [1.8e19_f32, 2e19, f32::MAX] {
        assert_eq!(apply_squash(SquashType::Isru, x), 1.0, "isru({x})");
        assert_eq!(apply_squash(SquashType::Isru, -x), -1.0, "isru(-{x})");
    }
}

#[test]
fn bent_identity_follows_its_asymptote_past_the_f32_square_overflow() {
    for x in [1.8e19_f32, 2e19] {
        // Positive: sqrt(x^2 + 1) ~ x, so (x - 1) / 2 + x = 1.5x.
        let pos = apply_squash(SquashType::BentIdentity, x);
        let want_pos = (1.5_f64 * f64::from(x)) as f32;
        // Negative: |x| / 2 - |x| = -x / 2 (exact in f32).
        let neg = apply_squash(SquashType::BentIdentity, -x);
        let want_neg = -(x / 2.0);
        assert!(neg.is_finite() && neg < 0.0, "bent_identity(-{x}) = {neg}");
        assert_eq!(pos, want_pos, "bent_identity({x})");
        assert_eq!(neg, want_neg, "bent_identity(-{x})");
    }
}

#[test]
fn batched_isru_and_bent_identity_match_scalar_past_the_f32_square_overflow() {
    let lanes = [2e19_f32, -2e19, 1.8e19, -1.8e19];
    let wide = [
        lanes[0], lanes[1], lanes[2], lanes[3], lanes[0], lanes[1], lanes[2], lanes[3],
    ];
    for sq in [SquashType::Isru, SquashType::BentIdentity] {
        let x4 = squash_x4(sq, lanes).unwrap();
        let x8 = squash_x8(sq, wide).unwrap();
        for (i, v) in wide.iter().enumerate() {
            let want = apply_squash(sq, *v);
            assert_eq!(x8[i].to_bits(), want.to_bits(), "{sq:?} x8 lane {i}");
            if i < 4 {
                assert_eq!(x4[i].to_bits(), want.to_bits(), "{sq:?} x4 lane {i}");
            }
        }
        // Independent literal oracle for the 2e19 lanes.
        let (pos, neg) = match sq {
            SquashType::Isru => (1.0_f32, -1.0_f32),
            _ => ((1.5_f64 * f64::from(2e19_f32)) as f32, -(2e19_f32 / 2.0)),
        };
        assert_eq!(x4[0], pos, "{sq:?} +2e19");
        assert_eq!(x4[1], neg, "{sq:?} -2e19");
        assert_eq!(x8[4], pos, "{sq:?} x8 +2e19");
        assert_eq!(x8[5], neg, "{sq:?} x8 -2e19");
    }
}
