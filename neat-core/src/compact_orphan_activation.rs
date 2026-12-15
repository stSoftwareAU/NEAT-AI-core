//! The legacy f64 bias-only activation used when an orphan becomes a constant.
//!
//! Wire-level structural conversion must not round the stored bias to f32.
//! This is deliberately separate from the forward kernel's f32 contract:
//! it ports the scalar `.squash(bias)` calls in `OrphanedNeuronCleanup.ts`.
//! Aggregate objects have no scalar squash method there, so retain their bias.
//! Callers validate that the bias is finite before entering this primitive.
use crate::squash::{SquashType, aggregate_squash_patterns};

pub(crate) fn orphan_bias_activation(squash: SquashType, bias: f64) -> f64 {
    const MAX: f64 = 9_007_199_254_740_991.0;
    let x = bias;
    let bounded = |value: f64| value.clamp(-MAX, MAX);
    match squash {
        SquashType::Identity => bounded(x),
        SquashType::Relu => {
            if x > 0.0 {
                x.min(MAX)
            } else {
                0.0
            }
        }
        SquashType::Relu6 => {
            if x > 0.0 {
                x.min(6.0)
            } else {
                0.0
            }
        }
        SquashType::LeakyRelu => (if x > 0.0 { x } else { 0.01 * x }).clamp(-MAX * 0.01, MAX),
        SquashType::Selu => {
            let safe = x.min(709.0);
            let value = if safe > 0.0 {
                safe
            } else {
                1.673_263_242_354_377_2 * safe.exp() - 1.673_263_242_354_377_2
            };
            bounded(value * 1.050_700_987_355_480_5)
        }
        SquashType::Elu => (if x > 0.0 { x } else { x.exp() - 1.0 }).clamp(-1.0, MAX),
        SquashType::Logistic => (1.0 / (1.0 + (-x).exp())).clamp(0.0, 1.0),
        SquashType::Tanh => x.tanh(),
        SquashType::HardTanh => x.clamp(-1.0, 1.0),
        SquashType::Softsign => (x / (1.0 + x.abs())).clamp(-0.99, 0.99),
        SquashType::Softplus => {
            if x >= 709.0 {
                100.0
            } else {
                (1.0 + x.exp()).ln().clamp(1e-15, 100.0)
            }
        }
        SquashType::Swish => bounded(x / (1.0 + if x > 20.0 { 0.0 } else { (-x).exp() })),
        SquashType::Mish => bounded(x * (1.0 + x.exp()).ln().tanh()),
        SquashType::Gelu => {
            let value = if x < -10.0 {
                -0.0
            } else if x > 10.0 {
                x
            } else {
                0.5 * x
                    * (1.0
                        + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x))
                            .tanh())
            };
            value.clamp(-0.17, MAX)
        }
        SquashType::Sine => x.sin(),
        SquashType::Cosine => x.cos(),
        SquashType::Tan => x.tan().clamp(-1000.0, 1000.0),
        SquashType::ArcTan => x.atan(),
        SquashType::Gaussian => {
            let safe = x.abs().min(100.0);
            (-safe * safe).exp().clamp(0.0, 1.0)
        }
        SquashType::BentIdentity => bounded(if x.abs() >= 1e153 {
            x
        } else {
            ((x * x + 1.0).sqrt() - 1.0) / 2.0 + x
        }),
        SquashType::BipolarSigmoid => 2.0 / (1.0 + (-x).exp()) - 1.0,
        SquashType::Bipolar => {
            if x > 0.0 {
                1.0
            } else {
                -1.0
            }
        }
        SquashType::Step => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SquashType::Complement => bounded(1.0 - x),
        SquashType::Absolute => x.abs().min(MAX),
        SquashType::Square => (x * x).clamp(0.0, 1e6),
        SquashType::Cube => x.clamp(-100.0, 100.0).powi(3).clamp(-1e6, 1e6),
        SquashType::Sqrt => {
            if x < 0.0 {
                0.0
            } else {
                x.sqrt().min(MAX)
            }
        }
        SquashType::StdInverse => {
            let safe = if x.abs() < 1e-15 {
                if x > 0.0 { 1e-15 } else { -1e-15 }
            } else {
                x
            };
            bounded(1.0 / safe)
        }
        SquashType::Exponential => {
            if x >= 36.0 {
                MAX
            } else {
                x.exp().clamp(0.0, MAX)
            }
        }
        SquashType::LogSigmoid => {
            if x <= -709.0 {
                -MAX
            } else {
                (-(1.0 + (-x).exp()).ln()).clamp(-MAX, 0.0)
            }
        }
        SquashType::Isru => (x / (1.0 + x * x).sqrt()).clamp(-1.0, 1.0),
        #[allow(deprecated)]
        // #978: aggregate_squash_patterns! contains the deprecated Mean variant
        aggregate_squash_patterns!() => bias,
    }
}

#[cfg(test)]
#[path = "../tests/common/retired_squash.rs"]
mod retired_squash;

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(serde::Deserialize)]
    struct Row {
        name: String,
        bias: f64,
        value: f64,
    }

    #[test]
    fn original_typescript_scalar_and_aggregate_bias_values_are_preserved() {
        let rows: Vec<Row> = serde_json::from_str(include_str!(
            "../tests/golden/orphan_activation_legacy.json"
        ))
        .unwrap();
        let mut rejected = 0;
        for row in rows {
            // Core rejects these names since Issue #830; the capture stays byte-identical.
            if super::retired_squash::RETIRED_SQUASH_NAMES.contains(&row.name.as_str()) {
                assert!(matches!(
                    crate::creature::parse_squash_name(&row.name),
                    Err(crate::creature::CreatureError::UnknownSquash(n)) if n == row.name
                ));
                rejected += 1;
                continue;
            }
            let squash = crate::creature::parse_squash_name(&row.name).unwrap();
            let actual = orphan_bias_activation(squash, row.bias);
            // Transcendentals may differ by a few f64 ulps across V8/libm;
            // the f32 rounding this migration must avoid is ~1e-8.
            let tolerance = 4e-15 * row.value.abs().max(1.0);
            assert!(
                (actual - row.value).abs() <= tolerance,
                "{}({}): {actual} != {}",
                row.name,
                row.bias,
                row.value
            );
        }
        assert!(rejected > 0, "no retired-name rows were skipped");
    }

    #[test]
    fn identity_bias_is_not_rounded_to_single_precision() {
        assert_eq!(
            orphan_bias_activation(SquashType::Identity, -0.58).to_bits(),
            (-0.58_f64).to_bits()
        );
    }
}
