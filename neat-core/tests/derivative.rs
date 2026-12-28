//! Derivative tests (moved from `src/derivative.rs`).

use neat_core::squash::LEAKY_RELU_ALPHA;
use neat_core::{SquashType, apply_derivative};

#[test]
fn test_derivative_identity() {
    assert_eq!(apply_derivative(SquashType::Identity, 0.0), 1.0);
    assert_eq!(apply_derivative(SquashType::Identity, 5.0), 1.0);
    assert_eq!(apply_derivative(SquashType::Identity, -5.0), 1.0);
}

#[test]
fn test_derivative_relu() {
    assert_eq!(apply_derivative(SquashType::Relu, 1.0), 1.0);
    assert_eq!(apply_derivative(SquashType::Relu, -1.0), 0.0);
    assert_eq!(apply_derivative(SquashType::Relu, 0.0), 0.0);
}

#[test]
fn test_derivative_leaky_relu() {
    assert_eq!(apply_derivative(SquashType::LeakyRelu, 1.0), 1.0);
    assert_eq!(
        apply_derivative(SquashType::LeakyRelu, -1.0),
        LEAKY_RELU_ALPHA
    );
    assert_eq!(apply_derivative(SquashType::LeakyRelu, 0.0), 1.0);
}

#[test]
fn test_derivative_logistic() {
    // At x=0, sigmoid(0) = 0.5, so derivative = 0.5 * 0.5 = 0.25
    let result = apply_derivative(SquashType::Logistic, 0.0);
    assert!((result - 0.25).abs() < 1e-6);
}

#[test]
fn test_derivative_tanh() {
    // At x=0, tanh(0) = 0, so derivative = 1 - 0^2 = 1
    let result = apply_derivative(SquashType::Tanh, 0.0);
    assert!((result - 1.0).abs() < 1e-6);
}

#[test]
fn test_derivative_sine() {
    // sin'(x) = cos(x)
    let result = apply_derivative(SquashType::Sine, 0.0);
    assert!((result - 1.0).abs() < 1e-6); // cos(0) = 1
}

#[test]
fn test_derivative_cosine() {
    // cos'(x) = -sin(x)
    let result = apply_derivative(SquashType::Cosine, 0.0);
    assert!((result - 0.0).abs() < 1e-6); // -sin(0) = 0
}

#[test]
fn test_derivative_square() {
    // (x^2)' = 2x
    assert_eq!(apply_derivative(SquashType::Square, 0.0), 0.0);
    assert_eq!(apply_derivative(SquashType::Square, 2.0), 4.0);
    assert_eq!(apply_derivative(SquashType::Square, -3.0), -6.0);
}

#[test]
fn test_derivative_cube() {
    // (x^3)' = 3x^2
    assert_eq!(apply_derivative(SquashType::Cube, 0.0), 0.0);
    assert_eq!(apply_derivative(SquashType::Cube, 2.0), 12.0);
    assert_eq!(apply_derivative(SquashType::Cube, -2.0), 12.0);
}

#[test]
fn test_derivative_complement() {
    // (1-x)' = -1
    assert_eq!(apply_derivative(SquashType::Complement, 0.0), -1.0);
    assert_eq!(apply_derivative(SquashType::Complement, 5.0), -1.0);
}

#[test]
fn test_derivative_absolute() {
    assert_eq!(apply_derivative(SquashType::Absolute, 1.0), 1.0);
    assert_eq!(apply_derivative(SquashType::Absolute, -1.0), -1.0);
    assert_eq!(apply_derivative(SquashType::Absolute, 0.0), 0.0);
}

#[test]
fn test_derivative_arctan() {
    // atan'(x) = 1/(1+x^2)
    let result = apply_derivative(SquashType::ArcTan, 0.0);
    assert!((result - 1.0).abs() < 1e-6); // 1/(1+0) = 1

    let result2 = apply_derivative(SquashType::ArcTan, 1.0);
    assert!((result2 - 0.5).abs() < 1e-6); // 1/(1+1) = 0.5
}

#[test]
fn test_derivative_aggregate_functions() {
    // Aggregate functions return 0
    assert_eq!(apply_derivative(SquashType::Minimum, 1.0), 0.0);
    assert_eq!(apply_derivative(SquashType::Maximum, 1.0), 0.0);
    assert_eq!(apply_derivative(SquashType::If, 1.0), 0.0);
}

#[test]
fn bent_identity_derivative_matches_formula_for_ordinary_inputs() {
    assert_eq!(apply_derivative(SquashType::BentIdentity, 0.0), 1.0);

    // x = 4/3: sqrt((4/3)^2 + 1) = 5/3, so (4/3) / (2 * 5/3) = 0.4, plus 1 = 1.4.
    let positive = apply_derivative(SquashType::BentIdentity, 4.0 / 3.0);
    assert!((positive - 1.4).abs() < 1e-6, "got {positive}");

    // x = -4/3: -0.4 + 1 = 0.6.
    let negative = apply_derivative(SquashType::BentIdentity, -4.0 / 3.0);
    assert!((negative - 0.6).abs() < 1e-6, "got {negative}");
}

#[test]
fn bent_identity_derivative_just_below_square_overflow_stays_finite_and_exact() {
    // Largest f32 below 2^64; its square is still finite in f32.
    let below = f32::from_bits(2.0_f32.powi(64).to_bits() - 1);
    assert!((below * below).is_finite());

    assert_eq!(apply_derivative(SquashType::BentIdentity, below), 1.5);
    assert_eq!(apply_derivative(SquashType::BentIdentity, -below), 0.5);
}

#[test]
fn bent_identity_derivative_survives_square_overflow() {
    // sqrt(x^2 + 1) equals |x| to f64 precision at these magnitudes, so
    // x / (2|x|) = +/-0.5 and the derivative is exactly 1.5 / 0.5.
    for x in [2.0_f32.powi(64), 2e19_f32, f32::MAX] {
        assert!(!(x * x).is_finite(), "fixture must overflow f32 square");
        assert_eq!(apply_derivative(SquashType::BentIdentity, x), 1.5);
        assert_eq!(apply_derivative(SquashType::BentIdentity, -x), 0.5);
    }
}

#[test]
fn log_sigmoid_slope_is_1_far_below_zero() {
    // From -88.73 down, `exp` of its negative is more than an f32 holds.
    for x in [
        -20.0,
        -87.99,
        -88.0,
        -88.8,
        -400.0,
        -708.9,
        -709.0,
        f32::MIN,
    ] {
        assert_eq!(apply_derivative(SquashType::LogSigmoid, x), 1.0, "x={x}");
    }
}

#[test]
fn no_slope_is_nan() {
    for kind in 0..=u8::MAX {
        let squash = SquashType::from(kind);
        for step in -100_000..=100_000_i32 {
            let x = step as f32 / 100.0;
            assert!(!apply_derivative(squash, x).is_nan(), "{squash:?} at {x}");
        }
    }
}
