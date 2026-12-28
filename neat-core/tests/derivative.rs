//! Derivative tests (moved from `src/derivative.rs`).

use neat_core::squash::LEAKY_RELU_ALPHA;
use neat_core::{SquashType, apply_derivative, apply_squash};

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

/// The slope of core's own forward pass at `x`, by central difference.
fn measured_slope(squash: SquashType, x: f32) -> f64 {
    let (below, above) = (x - 1.0 / 64.0, x + 1.0 / 64.0);
    let rise = f64::from(apply_squash(squash, above)) - f64::from(apply_squash(squash, below));
    rise / (f64::from(above) - f64::from(below))
}

#[test]
fn mish_slope_matches_its_own_forward_pass() {
    // The slopes were worked out from `x * tanh(ln(1 + exp(x)))` in f64.
    for (x, expected) in [
        (-5.0, -0.026_747_5),
        (-2.0, -0.108_355),
        (0.0, 0.6),
        (1.0, 1.049_036_3),
        (3.0, 1.021_107),
        (5.0, 1.000_800_3),
        (1000.0, 1.0),
        (-1000.0, 0.0),
        (f32::MAX, 1.0),
        (f32::MIN, 0.0),
    ] {
        let slope = apply_derivative(SquashType::Mish, x);
        assert!(
            (slope - expected).abs() < 1e-6,
            "x={x}: slope {slope}, expected {expected}"
        );
    }
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(apply_derivative(SquashType::Mish, x), 0.0);
    }
}

/// Every smooth squash, against a numerical derivative of its forward pass.
/// Where core changes a slope on purpose, the change is named here.
#[test]
fn smooth_slopes_match_their_own_forward_pass() {
    let smooth = [
        SquashType::Identity,
        SquashType::Selu,
        SquashType::Elu,
        SquashType::Logistic,
        SquashType::Tanh,
        SquashType::Softsign,
        SquashType::Softplus,
        SquashType::Swish,
        SquashType::Mish,
        SquashType::Gelu,
        SquashType::Sine,
        SquashType::Cosine,
        SquashType::Tan,
        SquashType::ArcTan,
        SquashType::Gaussian,
        SquashType::BentIdentity,
        SquashType::BipolarSigmoid,
        SquashType::Complement,
        SquashType::Square,
        SquashType::Cube,
        SquashType::Sqrt,
        SquashType::Exponential,
        SquashType::LogSigmoid,
        SquashType::Isru,
    ];
    for squash in smooth {
        for step in -160_i16..=160 {
            let x = f32::from(step) / 8.0;
            let skipped = match squash {
                // The slope, or how fast it changes, jumps at 0.
                SquashType::Selu | SquashType::Elu | SquashType::Softsign => x == 0.0,
                // Flat below 0, and too steep to measure just above it.
                SquashType::Sqrt => x < 0.5,
                // Too steep to measure near an asymptote.
                SquashType::Tan => x.cos().abs() < 0.7,
                _ => false,
            };
            if skipped {
                continue;
            }
            let measured = measured_slope(squash, x);
            let expected = match squash {
                // Capped at 50, so that a gradient cannot explode.
                SquashType::Exponential => measured.min(50.0),
                // Never below 1e-6, so that a gradient cannot vanish.
                SquashType::LogSigmoid => measured.max(1e-6),
                _ => measured,
            };
            let slope = f64::from(apply_derivative(squash, x));
            let tolerance = 1e-3 * (1.0 + expected.abs());
            assert!(
                (slope - expected).abs() < tolerance,
                "{squash:?} x={x}: slope {slope}, measured {expected}"
            );
        }
    }
}

/// The caps and floors outside the range above, and the two slopes that are
/// deliberately not the derivative of the forward pass.
#[test]
fn deliberate_slope_exceptions() {
    // Capped at 1000 near an asymptote.
    assert_eq!(
        apply_derivative(SquashType::Tan, std::f32::consts::FRAC_PI_2),
        1000.0
    );
    // Cut to 0 once it is below 1e-12.
    assert_eq!(apply_derivative(SquashType::Exponential, -28.0), 0.0);
    // A small slope around the step, whose true slope is 0 or undefined.
    assert_eq!(apply_derivative(SquashType::Step, 0.005), 0.01);
    assert_eq!(apply_derivative(SquashType::Step, 0.02), 0.0);
    // The slope of `1 / (1 + |x|)`, though the forward pass is `1 / x`.
    assert_eq!(apply_derivative(SquashType::StdInverse, 1.0), -0.25);
}
