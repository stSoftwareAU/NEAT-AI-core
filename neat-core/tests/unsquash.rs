//! Unsquash tests (moved from `src/unsquash.rs`).

use neat_core::{SquashType, apply_limit_range, apply_squash, apply_unsquash};

#[test]
fn test_unsquash_identity() {
    // Identity: f^(-1)(y) = y
    assert_eq!(apply_unsquash(SquashType::Identity, 0.0, 0.0), 0.0);
    assert_eq!(apply_unsquash(SquashType::Identity, 5.0, 0.0), 5.0);
    assert_eq!(apply_unsquash(SquashType::Identity, -5.0, 0.0), -5.0);
}

#[test]
fn test_unsquash_relu() {
    // ReLU: f^(-1)(y) = y for y > 0, else hint
    assert_eq!(apply_unsquash(SquashType::Relu, 5.0, 0.0), 5.0);
    assert_eq!(apply_unsquash(SquashType::Relu, 0.0, -3.0), -3.0);
    assert_eq!(apply_unsquash(SquashType::Relu, 0.0, f32::NAN), 0.0);
}

#[test]
fn test_unsquash_leaky_relu() {
    // LeakyReLU: f^(-1)(y) = y >= 0 ? y : y / alpha
    assert_eq!(apply_unsquash(SquashType::LeakyRelu, 1.0, 0.0), 1.0);
    // For y = -0.01, x = -0.01 / 0.01 = -1.0
    let result = apply_unsquash(SquashType::LeakyRelu, -0.01, 0.0);
    assert!((result - (-1.0)).abs() < 1e-5);
}

#[test]
fn test_unsquash_logistic() {
    // Logistic: f^(-1)(y) = log(y / (1 - y))
    // At y = 0.5, x = log(0.5 / 0.5) = log(1) = 0
    let result = apply_unsquash(SquashType::Logistic, 0.5, 0.0);
    assert!(result.abs() < 1e-5);
}

#[test]
fn test_unsquash_tanh() {
    // TANH: f^(-1)(y) = 0.5 * log((1 + y) / (1 - y))
    // At y = 0, x = 0.5 * log(1/1) = 0
    let result = apply_unsquash(SquashType::Tanh, 0.0, 0.0);
    assert!(result.abs() < 1e-5);
}

#[test]
fn test_unsquash_complement() {
    // Complement: f^(-1)(y) = 1 - y
    assert_eq!(apply_unsquash(SquashType::Complement, 0.0, 0.0), 1.0);
    assert_eq!(apply_unsquash(SquashType::Complement, 0.5, 0.0), 0.5);
    assert_eq!(apply_unsquash(SquashType::Complement, 1.0, 0.0), 0.0);
}

#[test]
fn test_unsquash_cube() {
    // Cube: f^(-1)(y) = cbrt(y)
    assert_eq!(apply_unsquash(SquashType::Cube, 0.0, 0.0), 0.0);
    let result = apply_unsquash(SquashType::Cube, 8.0, 0.0);
    assert!((result - 2.0).abs() < 1e-5);
    let result2 = apply_unsquash(SquashType::Cube, -8.0, 0.0);
    assert!((result2 - (-2.0)).abs() < 1e-5);
}

#[test]
fn test_unsquash_square() {
    // Square: f^(-1)(y) = +/-sqrt(y) based on hint
    let result = apply_unsquash(SquashType::Square, 4.0, 2.0);
    assert!((result - 2.0).abs() < 1e-5);
    let result2 = apply_unsquash(SquashType::Square, 4.0, -2.0);
    assert!((result2 - (-2.0)).abs() < 1e-5);
}

#[test]
fn test_unsquash_roundtrip() {
    // Test roundtrip: squash(x) -> unsquash(activation, x) should give x back
    let test_values = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];

    for &x in &test_values {
        // Identity
        let activation = apply_squash(SquashType::Identity, x);
        let recovered = apply_unsquash(SquashType::Identity, activation, x);
        assert!(
            (recovered - x).abs() < 1e-5,
            "Identity roundtrip failed for x={}",
            x
        );

        // LeakyReLU
        let activation = apply_squash(SquashType::LeakyRelu, x);
        let recovered = apply_unsquash(SquashType::LeakyRelu, activation, x);
        assert!(
            (recovered - x).abs() < 1e-4,
            "LeakyReLU roundtrip failed for x={}",
            x
        );

        // Complement
        let activation = apply_squash(SquashType::Complement, x);
        let recovered = apply_unsquash(SquashType::Complement, activation, x);
        assert!(
            (recovered - x).abs() < 1e-5,
            "Complement roundtrip failed for x={}",
            x
        );

        // Cube
        let activation = apply_squash(SquashType::Cube, x);
        let recovered = apply_unsquash(SquashType::Cube, activation, x);
        assert!(
            (recovered - x).abs() < 1e-5,
            "Cube roundtrip failed for x={}",
            x
        );
    }
}

#[test]
fn test_unsquash_mish_roundtrip() {
    // Mish is non-invertible (it dips below zero around x = -1.19), so we assert
    // the achievable invariant: squash(unsquash(y)) approx y, with the raw x as
    // the hint to steer Newton-Raphson onto the correct branch. Issue #157.
    let xs = [-3.0_f32, -1.5, -0.5, 0.0, 0.25, 0.42, 1.0, 2.5, 5.0, 8.0];
    for &x in &xs {
        let activation = apply_squash(SquashType::Mish, x);
        let recovered = apply_unsquash(SquashType::Mish, activation, x);
        let reactivation = apply_squash(SquashType::Mish, recovered);
        assert!(
            (reactivation - activation).abs() < 1e-3,
            "Mish roundtrip failed for x={x}: activation={activation}, recovered={recovered}, reactivation={reactivation}"
        );
    }
}

#[test]
fn test_unsquash_gelu_roundtrip() {
    // Gelu is non-invertible near its negative dip, so assert squash(unsquash(y))
    // approx y using the raw x as the Newton-Raphson hint. Issue #157.
    let xs = [-3.0_f32, -1.0, -0.5, 0.25, 0.42, 1.0, 2.5, 5.0];
    for &x in &xs {
        let activation = apply_squash(SquashType::Gelu, x);
        let recovered = apply_unsquash(SquashType::Gelu, activation, x);
        let reactivation = apply_squash(SquashType::Gelu, recovered);
        assert!(
            (reactivation - activation).abs() < 1e-3,
            "Gelu roundtrip failed for x={x}: activation={activation}, recovered={recovered}, reactivation={reactivation}"
        );
    }
}

#[test]
fn test_unsquash_aggregate_functions() {
    // Aggregate functions return hint if provided
    assert_eq!(apply_unsquash(SquashType::Minimum, 1.0, 42.0), 42.0);
    assert_eq!(apply_unsquash(SquashType::Maximum, 1.0, 42.0), 42.0);
    assert_eq!(apply_unsquash(SquashType::If, 1.0, 42.0), 42.0);
}

/// Every activation a neuron can hold (a probe out to a magnitude of 1e30,
/// clamped to the squash's range as the backprop loop clamps its targets)
/// unsquashes to a finite pre-activation. A non-finite one makes the checked backprop
/// loop refuse the record ("non-finite target pre-activation"), which stops
/// training on a creature the TypeScript loop (working in f64) trained
/// (NEAT-AI #4241).
#[test]
fn every_finite_activation_unsquashes_to_a_finite_value() {
    let mut probes: Vec<f32> = vec![0.0, -0.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE];
    let mut magnitude = 1e-38_f32;
    while magnitude <= 1e30 {
        probes.push(magnitude);
        probes.push(-magnitude);
        magnitude *= 1.7;
    }
    let mut failures = Vec::new();
    for code in 0..=37u8 {
        let squash = SquashType::from(code);
        for &probe in &probes {
            let activation = apply_limit_range(squash, probe);
            for hint in [0.0_f32, f32::NAN] {
                let value = apply_unsquash(squash, activation, hint);
                if !value.is_finite() {
                    failures.push(format!("{squash:?}({activation:e}, hint {hint}) = {value}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `LogSigmoid` below about -87 underflows `exp` in f32: its inverse there is
/// the activation itself to f32 precision, as the TypeScript loop (which works
/// in f64) computes.
#[test]
fn log_sigmoid_unsquash_matches_the_f64_inverse_where_f32_exp_underflows() {
    for activation in [-90.0_f32, -200.0, -699.0] {
        let expected = {
            let y = activation as f64;
            (y.exp() / (1.0 - y.exp())).ln() as f32
        };
        assert_eq!(
            apply_unsquash(SquashType::LogSigmoid, activation, 0.0),
            expected
        );
    }
}
