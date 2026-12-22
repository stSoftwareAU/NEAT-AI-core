//! Score and complexity formula, shared home (Ockham #321).
//!
//! The single owner of the scorer's public formula
//! `score = 1 - error - complexityPenalty - versionPenalty`, its complexity
//! components and the per-value magnitude penalty. Consumers that need to
//! turn a measured error into a score — Ockham's exact feasibility scan is
//! the first — call this instead of depending on the `rust_scorer` crate or
//! copying the formula, so the reported number can never drift from the
//! scorer's.
//!
//! This module is the one owner of the formula and of the per-value magnitude
//! penalty; `crate::magnitude_penalty` is an adapter over it, not a copy.
//! NEAT-AI-scorer's `rust_scorer/src/scoring.rs` still holds its own copy until
//! it imports these from `neat_core::score` (Issue #994); the shared corpus
//! tests in both repositories pin the two against each other.

use crate::creature::{CreatureError, CreatureExport, parse_squash_name, validate_creature_width};
use crate::squash::SquashType;

/// Multiplier of the mean per-value magnitude penalty in
/// [`complexity_penalty`].
pub const MAGNITUDE_COST: f64 = 100.0;
/// Decades of magnitude a single value may cost before the asymptotic tail.
pub const MAGNITUDE_DECADE_CAP: f64 = 12.0;
/// Largest magnitude charged; bigger ones are clamped to it (`2^53 - 1`).
pub const MAX_SAFE_MAGNITUDE: f64 = 9_007_199_254_740_991.0;
/// The semantic-version major the zero version penalty applies to.
const SEMANTIC_MAJOR_VERSION: u32 = 4;

/// Why a score could not be computed. Every variant mirrors the scorer's
/// structured rejection: malformed input is an error, never a number.
#[derive(Debug)]
pub enum ScoreError {
    /// The creature's declared observation width fails
    /// [`validate_creature_width`]: no inputs, no outputs, or more inputs than
    /// [`crate::network::MAX_NODE_COUNT`]. Carries that check's own error, so
    /// the reason and its wording are the ones every other creature boundary
    /// reports.
    InvalidObservationWidth(CreatureError),
    /// A synapse weight is not finite.
    NonFiniteSynapseWeight {
        /// The offending weight.
        weight: f64,
        /// The offending edge's source uuid.
        from: String,
        /// The offending edge's target uuid.
        to: String,
    },
    /// A neuron bias is not finite.
    NonFiniteNeuronBias {
        /// The offending bias.
        bias: f64,
        /// The offending neuron's uuid.
        uuid: String,
    },
    /// `value_penalty` was given a negative value.
    NegativeValue {
        /// The offending value.
        value: f64,
    },
    /// `value_penalty` was given a non-finite value above 1.0.
    NonFiniteValue {
        /// The offending value.
        value: f64,
    },
    /// The average error is NaN.
    AverageErrorNaN,
    /// The average error is not finite.
    NonFiniteAverageError {
        /// The offending average error.
        error: f64,
    },
    /// The average error is negative.
    NegativeAverageError {
        /// The offending average error.
        error: f64,
    },
}

impl std::fmt::Display for ScoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScoreError::InvalidObservationWidth(err) => write!(f, "{err}"),
            ScoreError::NonFiniteSynapseWeight { weight, from, to } => {
                write!(f, "synapse {from} -> {to} weight {weight} is not finite")
            }
            ScoreError::NonFiniteNeuronBias { bias, uuid } => {
                write!(f, "neuron {uuid} bias {bias} is not finite")
            }
            ScoreError::NegativeValue { value } => {
                write!(f, "magnitude penalty of negative value {value}")
            }
            ScoreError::NonFiniteValue { value } => {
                write!(f, "magnitude penalty of non-finite value {value}")
            }
            ScoreError::AverageErrorNaN => write!(f, "average error is NaN"),
            ScoreError::NonFiniteAverageError { error } => {
                write!(f, "average error {error} is not finite")
            }
            ScoreError::NegativeAverageError { error } => {
                write!(f, "average error {error} is negative")
            }
        }
    }
}

impl std::error::Error for ScoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ScoreError::InvalidObservationWidth(err) => Some(err),
            _ => None,
        }
    }
}

/// Components extracted from a creature for score calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreComponents {
    /// Number of hidden neurons (hidden and constant, excluding input and
    /// output).
    pub hidden_neuron_count: usize,
    /// Total number of synapses.
    pub synapse_count: usize,
    /// Maximum absolute weight or bias value.
    pub max_weight_bias: f64,
    /// Average absolute weight or bias value.
    pub avg_weight_bias: f64,
    /// Sum of squash function complexity penalties for all non-input neurons.
    pub squash_complexity_penalty: f64,
    /// Mean of [`magnitude_penalty`] over **every** weight and bias.
    pub mean_value_penalty: f64,
}

/// Penalty charged for a single weight or bias of absolute value `value`.
///
/// Each decade of magnitude above 1.0 costs a constant amount, so growth is
/// never free: `0.999 * log10(v) / MAGNITUDE_DECADE_CAP` up to the cap, then
/// an asymptotic tail that approaches — but never reaches — 1.
///
/// Returns `Err` for negative or non-finite input, so malformed input yields
/// a structured error rather than a release-build panic.
pub fn value_penalty(value: f64) -> Result<f64, ScoreError> {
    if value < 0.0 {
        return Err(ScoreError::NegativeValue { value });
    }

    if value <= 1.0 {
        return Ok(0.0);
    }

    if !value.is_finite() {
        return Err(ScoreError::NonFiniteValue { value });
    }

    let decades = value.log10();
    let penalty = if decades < MAGNITUDE_DECADE_CAP {
        0.999 * decades / MAGNITUDE_DECADE_CAP
    } else {
        // Asymptotic tail: monotonic, continuous at the cap, always < 1.
        0.999 + 0.001 * (1.0 - MAGNITUDE_DECADE_CAP / decades)
    };

    debug_assert!(penalty >= 0.0, "Penalty: {penalty} is negative");
    debug_assert!(penalty < 1.0, "Penalty: {penalty} is >= 1");
    Ok(penalty)
}

/// Penalty charged for a single weight or bias of absolute value `value`.
///
/// The magnitude is made absolute and clamped to `MAX_SAFE_MAGNITUDE` first:
/// individual values reach 1e+195 through compaction multiplications long
/// before any aggregate overflow guard sees them, and clamping is what keeps
/// this engine returning the same number as the scorer for the magnitudes
/// production actually produces.
///
/// # Errors
///
/// Only [`ScoreError::NonFiniteValue`], for `NaN`; infinities are clamped.
pub fn magnitude_penalty(value: f64) -> Result<f64, ScoreError> {
    if value.is_nan() {
        return Err(ScoreError::NonFiniteValue { value });
    }
    value_penalty(value.abs().min(MAX_SAFE_MAGNITUDE))
}

/// Sum of [`magnitude_penalty`] over every weight, then every bias.
///
/// The aggregate NEAT-AI caches for incremental scoring: a sum, not a mean, so
/// one weight or bias change moves it in O(1); the mean the score charges is
/// this sum over the count. The sum starts at `0.0` and adds each weight's
/// penalty and then each bias's, left to right — the order NEAT-AI's
/// `sumOfValuePenalties` used, so a cached sum keeps its bits.
///
/// # Errors
///
/// [`ScoreError::NonFiniteValue`] for the first `NaN` in either slice;
/// infinities are clamped by [`magnitude_penalty`].
pub fn sum_magnitude_penalties(weights: &[f64], biases: &[f64]) -> Result<f64, ScoreError> {
    let mut sum = 0.0;
    for &weight in weights {
        sum += magnitude_penalty(weight)?;
    }
    for &bias in biases {
        sum += magnitude_penalty(bias)?;
    }
    Ok(sum)
}

/// The squash function complexity penalty for a squash type.
///
/// Only the IF aggregate carries a non-zero penalty (3); every other
/// activation function is free.
pub fn squash_complexity_penalty(squash_type: SquashType) -> f64 {
    match squash_type {
        SquashType::If => 3.0,
        _ => 0.0,
    }
}

/// Extract every score component from a creature in one data-free pass.
///
/// The observation width is checked by the shared [`validate_creature_width`]
/// rule (including its `MAX_NODE_COUNT` ceiling), and non-finite weights or
/// biases are rejected, the way the scorer does: a malformed creature is an
/// error, never a scored number.
pub fn compute_score_components(creature: &CreatureExport) -> Result<ScoreComponents, ScoreError> {
    validate_creature_width(creature).map_err(ScoreError::InvalidObservationWidth)?;

    let mut max_weight_bias: f64 = 0.0;
    let mut total_weight_bias: f64 = 0.0;
    let mut count_weight_bias: usize = 0;
    let mut squash_penalty: f64 = 0.0;
    let mut sum_value_penalty: f64 = 0.0;

    for synapse in &creature.synapses {
        if !synapse.weight.is_finite() {
            return Err(ScoreError::NonFiniteSynapseWeight {
                weight: synapse.weight,
                from: synapse.from_uuid.clone(),
                to: synapse.to_uuid.clone(),
            });
        }
        let w = synapse.weight.abs();
        if w > max_weight_bias {
            max_weight_bias = w;
        }
        total_weight_bias += w;
        count_weight_bias += 1;
        sum_value_penalty += magnitude_penalty(w)?;
    }

    for neuron in &creature.neurons {
        if !neuron.bias.is_finite() {
            return Err(ScoreError::NonFiniteNeuronBias {
                bias: neuron.bias,
                uuid: neuron.uuid.clone(),
            });
        }
        let b = neuron.bias.abs();
        if b > max_weight_bias {
            max_weight_bias = b;
        }
        total_weight_bias += b;
        count_weight_bias += 1;
        sum_value_penalty += magnitude_penalty(b)?;

        let squash_name = neuron.squash.as_deref().unwrap_or("IDENTITY");
        if let Ok(squash_type) = parse_squash_name(squash_name) {
            squash_penalty += squash_complexity_penalty(squash_type);
        }
    }

    // Overflow protection matching the scorer's behaviour.
    let safe_max = if max_weight_bias > 9_007_199_254_740_992.0 {
        9_007_199_254_740_992.0 // Number.MAX_SAFE_INTEGER
    } else {
        max_weight_bias
    };
    let safe_total = if total_weight_bias > 9_007_199_254_740_992.0 {
        9_007_199_254_740_992.0
    } else {
        total_weight_bias
    };

    let avg_weight_bias = if count_weight_bias > 0 {
        safe_total / count_weight_bias as f64
    } else {
        0.0
    };

    let mean_value_penalty = if count_weight_bias > 0 {
        sum_value_penalty / count_weight_bias as f64
    } else {
        0.0
    };

    let hidden_neuron_count = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden" || n.neuron_type == "constant")
        .count();

    Ok(ScoreComponents {
        hidden_neuron_count,
        synapse_count: creature.synapses.len(),
        max_weight_bias: safe_max,
        avg_weight_bias,
        squash_complexity_penalty: squash_penalty,
        mean_value_penalty,
    })
}

/// Canonical complexity-penalty formula.
///
/// `complexityPenalty = hiddenNeurons * growthCost + synapses * growthCost /
/// 10 + squashComplexityPenalty * growthCost / 100 + meanValuePenalty *
/// growthCost * MAGNITUDE_COST` — the magnitude term carries its own
/// coefficient rather than sharing the squash term's `/100`.
pub fn complexity_penalty(components: &ScoreComponents, growth_cost: f64) -> f64 {
    let penalty = components.hidden_neuron_count as f64 * growth_cost
        + components.synapse_count as f64 * growth_cost / 10.0
        + components.squash_complexity_penalty * growth_cost / 100.0
        + components.mean_value_penalty * growth_cost * MAGNITUDE_COST;

    debug_assert!(
        penalty.is_finite(),
        "Complexity penalty {penalty} is not finite"
    );
    debug_assert!(penalty >= 0.0, "Complexity penalty {penalty} is negative");
    penalty
}

/// The scorer's final formula: `score = 1 - error - complexityPenalty -
/// versionPenalty`.
///
/// The version penalty is zero only for creatures whose semantic version
/// starts with the current major (`4.`), otherwise `1e-6`.
pub fn calculate_score(
    error: f64,
    components: &ScoreComponents,
    growth_cost: f64,
    semantic_version: Option<&str>,
) -> Result<f64, ScoreError> {
    if error.is_nan() {
        return Err(ScoreError::AverageErrorNaN);
    }
    if !error.is_finite() {
        return Err(ScoreError::NonFiniteAverageError { error });
    }
    if error < 0.0 {
        return Err(ScoreError::NegativeAverageError { error });
    }

    let complexity_penalty = complexity_penalty(components, growth_cost);

    let version_penalty = match semantic_version {
        Some(v) if v.starts_with(&format!("{SEMANTIC_MAJOR_VERSION}.")) => 0.0,
        _ => 1e-6,
    };

    let score = 1.0 - error - complexity_penalty - version_penalty;
    debug_assert!(score <= 1.0, "Score: {score} is greater than 1");
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::{CreatureError, NeuronExport, SynapseExport};

    fn creature_fixture() -> CreatureExport {
        CreatureExport {
            input: 1,
            output: 1,
            neurons: vec![NeuronExport {
                id: None,
                neuron_type: "output".to_string(),
                uuid: "output-0".to_string(),
                bias: -0.3,
                squash: Some("IDENTITY".to_string()),
                tags: None,
                frozen: None,
            }],
            synapses: vec![SynapseExport {
                from_uuid: "input-0".to_string(),
                to_uuid: "output-0".to_string(),
                weight: 2.0,
                synapse_type: None,
                frozen: None,
            }],
            semantic_version: Some("4.0.0".to_string()),
            forward_only: true,
            memetic: None,
        }
    }

    #[test]
    fn components_match_the_scorer_fixture() {
        let components = compute_score_components(&creature_fixture()).unwrap();
        assert_eq!(components.synapse_count, 1);
        assert_eq!(components.hidden_neuron_count, 0);
        assert!((components.max_weight_bias - 2.0).abs() < 1e-12);
        assert!((components.avg_weight_bias - (2.0 + 0.3) / 2.0).abs() < 1e-12);
        assert_eq!(components.squash_complexity_penalty, 0.0);
        // Weight 2.0 is a tenth of a decade: 0.999·log10(2)/12, halved by
        // the 0.3 bias which stays under 1.0.
        let expected_mean = value_penalty(2.0).unwrap() / 2.0;
        assert!((components.mean_value_penalty - expected_mean).abs() < 1e-12);
    }

    #[test]
    fn magnitudes_at_or_below_one_carry_no_penalty() {
        assert_eq!(value_penalty(0.0).unwrap(), 0.0);
        assert_eq!(value_penalty(1.0).unwrap(), 0.0);
        assert_eq!(magnitude_penalty(-1.0).unwrap(), 0.0);
    }

    #[test]
    fn every_decade_costs_the_same() {
        let (a, b) = (value_penalty(10.0).unwrap(), value_penalty(100.0).unwrap());
        let (c, d) = (value_penalty(1e6).unwrap(), value_penalty(1e7).unwrap());
        assert!(((b - a) - (d - c)).abs() < 1e-12);
        let p = value_penalty(10.0).unwrap();
        assert!(p > 0.0 && p < 1.0);
    }

    #[test]
    fn negative_or_non_finite_values_are_errors() {
        assert!(matches!(
            value_penalty(-1.0),
            Err(ScoreError::NegativeValue { .. })
        ));
        assert!(matches!(
            value_penalty(f64::INFINITY),
            Err(ScoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            magnitude_penalty(f64::NAN),
            Err(ScoreError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn magnitudes_past_the_safe_bound_are_clamped_not_rejected() {
        let clamped = magnitude_penalty(1.1559466326634707e195).unwrap();
        assert!(clamped < 1.0);
        assert_eq!(clamped, magnitude_penalty(9_007_199_254_740_991.0).unwrap());
    }

    #[test]
    fn an_if_carries_the_only_squash_penalty() {
        let creature = CreatureExport {
            neurons: vec![NeuronExport {
                id: None,
                neuron_type: "hidden".to_string(),
                uuid: "h".to_string(),
                bias: 0.0,
                squash: Some("IF".to_string()),
                tags: None,
                frozen: None,
            }],
            ..creature_fixture()
        };
        let components = compute_score_components(&creature).unwrap();
        assert_eq!(components.squash_complexity_penalty, 3.0);
        assert_eq!(components.hidden_neuron_count, 1);
    }

    #[test]
    fn the_score_formula_and_version_penalty_match_the_scorer() {
        let components = compute_score_components(&creature_fixture()).unwrap();
        // error 0.1, one synapse and the magnitude term at growth cost 0.01.
        let penalty = complexity_penalty(&components, 0.01);
        let score_v4 = calculate_score(0.1, &components, 0.01, Some("4.0.0")).unwrap();
        assert!((score_v4 - (1.0 - 0.1 - penalty)).abs() < 1e-12);
        let score_v3 = calculate_score(0.1, &components, 0.01, Some("3.9.0")).unwrap();
        assert!((score_v3 - (1.0 - 0.1 - penalty - 1e-6)).abs() < 1e-12);
        let score_none = calculate_score(0.1, &components, 0.01, None).unwrap();
        assert!((score_none - score_v3).abs() < 1e-15);
    }

    #[test]
    fn invalid_errors_are_rejected() {
        let components = compute_score_components(&creature_fixture()).unwrap();
        assert!(matches!(
            calculate_score(f64::NAN, &components, 0.01, None),
            Err(ScoreError::AverageErrorNaN)
        ));
        assert!(matches!(
            calculate_score(-0.1, &components, 0.01, None),
            Err(ScoreError::NegativeAverageError { .. })
        ));
        assert!(matches!(
            calculate_score(f64::INFINITY, &components, 0.01, None),
            Err(ScoreError::NonFiniteAverageError { .. })
        ));
    }

    #[test]
    fn a_creature_with_no_inputs_is_refused_with_the_reference_wording() {
        let creature = CreatureExport {
            input: 0,
            ..creature_fixture()
        };
        let err = compute_score_components(&creature).unwrap_err();
        assert!(matches!(
            err,
            ScoreError::InvalidObservationWidth(CreatureError::InvalidInputCount { found: 0 })
        ));
        assert_eq!(
            err.to_string(),
            "Must have at least one input neurons was: 0"
        );
    }

    #[test]
    fn a_creature_with_no_outputs_is_refused_with_the_reference_wording() {
        let creature = CreatureExport {
            input: 1,
            output: 0,
            ..creature_fixture()
        };
        let err = compute_score_components(&creature).unwrap_err();
        assert!(matches!(
            err,
            ScoreError::InvalidObservationWidth(CreatureError::InvalidOutputCount { found: 0 })
        ));
        assert_eq!(
            err.to_string(),
            "Must have at least one output neurons was: 0"
        );
    }

    #[test]
    fn the_input_refusal_wins_when_both_widths_are_zero() {
        let creature = CreatureExport {
            input: 0,
            output: 0,
            ..creature_fixture()
        };
        assert!(matches!(
            compute_score_components(&creature),
            Err(ScoreError::InvalidObservationWidth(
                CreatureError::InvalidInputCount { found: 0 }
            ))
        ));
    }

    #[test]
    fn inputs_past_the_node_ceiling_are_refused_but_the_ceiling_itself_scores() {
        let over = CreatureExport {
            input: crate::network::MAX_NODE_COUNT + 1,
            output: 1,
            ..creature_fixture()
        };
        assert!(matches!(
            compute_score_components(&over),
            Err(ScoreError::InvalidObservationWidth(
                CreatureError::TooManyNodes { .. }
            ))
        ));

        let at = CreatureExport {
            input: crate::network::MAX_NODE_COUNT,
            output: 1,
            ..creature_fixture()
        };
        assert!(compute_score_components(&at).is_ok());
    }
}
