//! The score formula on the arguments a JavaScript host holds (NEAT-AI#4303).
//!
//! NEAT-AI caches a creature's score components (hidden-neuron count, synapse
//! count, squash complexity and the mean per-value magnitude penalty) and
//! scores from the cache, so it calls [`crate::score::calculate_score`] with
//! the parts, not with a creature. The WASM export `calculate_score` is one
//! `map_err` over [`calculate_score_from_parts`]; the formula itself stays in
//! [`crate::score`].
//!
//! A JS number is not a count, so the counts arrive as `f64` and are refused
//! unless they are whole, non-negative and exactly representable: a truncating
//! or wrapping conversion would quietly score a different creature. The cost
//! terms are refused when negative or non-finite, because the formula is only
//! defined for them non-negative (NEAT-AI's `costOfGrowth` option has minimum
//! 0). The error is checked by `calculate_score` itself.

use crate::score::{MAX_SAFE_MAGNITUDE, ScoreComponents, ScoreError, calculate_score};

/// Why [`calculate_score_from_parts`] refused its arguments.
#[derive(Debug)]
pub enum ScoreWireError {
    /// The formula refused the error (NaN, non-finite or negative).
    Score(ScoreError),
    /// A count is not a whole number in `0..=2^53 - 1`, or does not fit in a
    /// `usize` on this target.
    InvalidCount {
        /// The argument's JS name.
        name: &'static str,
        /// The offending value.
        value: f64,
    },
    /// A cost term is negative or not finite.
    InvalidTerm {
        /// The argument's JS name.
        name: &'static str,
        /// The offending value.
        value: f64,
    },
}

impl std::fmt::Display for ScoreWireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScoreWireError::Score(err) => write!(f, "{err}"),
            ScoreWireError::InvalidCount { name, value } => {
                write!(f, "{name} {value} is not a whole number of at least 0")
            }
            ScoreWireError::InvalidTerm { name, value } => {
                write!(f, "{name} {value} is not a finite number of at least 0")
            }
        }
    }
}

impl std::error::Error for ScoreWireError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ScoreWireError::Score(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ScoreError> for ScoreWireError {
    fn from(err: ScoreError) -> Self {
        ScoreWireError::Score(err)
    }
}

fn count(name: &'static str, value: f64) -> Result<usize, ScoreWireError> {
    let refuse = || ScoreWireError::InvalidCount { name, value };
    // The range check also refuses NaN and the infinities.
    if !(0.0..=MAX_SAFE_MAGNITUDE).contains(&value) || value.fract() != 0.0 {
        return Err(refuse());
    }
    // Whole and at most 2^53 - 1, so the cast to u64 is exact.
    usize::try_from(value as u64).map_err(|_| refuse())
}

fn term(name: &'static str, value: f64) -> Result<f64, ScoreWireError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ScoreWireError::InvalidTerm { name, value })
    }
}

/// [`calculate_score`] from cached components:
/// `1 - error - complexityPenalty - versionPenalty`.
///
/// Arguments are checked in order — the two counts, then the three cost terms,
/// then (inside [`calculate_score`]) the error — and the first refusal is the
/// answer.
///
/// # Errors
///
/// [`ScoreWireError::InvalidCount`], [`ScoreWireError::InvalidTerm`], or
/// [`ScoreWireError::Score`] carrying `calculate_score`'s refusal of the error.
pub fn calculate_score_from_parts(
    error: f64,
    hidden_neuron_count: f64,
    synapse_count: f64,
    squash_complexity_penalty: f64,
    mean_value_penalty: f64,
    growth_cost: f64,
    semantic_version: Option<&str>,
) -> Result<f64, ScoreWireError> {
    let components = ScoreComponents {
        hidden_neuron_count: count("hiddenNeuronCount", hidden_neuron_count)?,
        synapse_count: count("synapseCount", synapse_count)?,
        squash_complexity_penalty: term("squashComplexityPenalty", squash_complexity_penalty)?,
        mean_value_penalty: term("meanValuePenalty", mean_value_penalty)?,
        // The score reads neither statistic; only `compute_score_components`
        // reports them.
        max_weight_bias: 0.0,
        avg_weight_bias: 0.0,
    };
    let growth_cost = term("growthCost", growth_cost)?;
    Ok(calculate_score(
        error,
        &components,
        growth_cost,
        semantic_version,
    )?)
}
