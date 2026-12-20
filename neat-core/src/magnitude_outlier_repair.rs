//! Graduated repair of a weight or bias beyond its regularisation limit
//! (NEAT-AI#4306, moved here by NEAT-AI#4340).
//!
//! A lone weight near 9e15 in a large creature is almost free under the mean
//! [`mod@crate::magnitude_penalty`], and snapping it to the limit in one jump
//! usually changes the output and is rejected by selection. So a repair step
//! walks the value down one decade at a time ([`shrink_outlier`]), and
//! [`pick_outlier`] chooses which out-of-range value a step takes, weighted by
//! the decades it still sits above the limit. Both use the same decade model
//! as the penalty: every decade costs the same, so every decade step saves the
//! same.
//!
//! Core owns only this arithmetic. How often a host spends a mutation on a
//! repair, which values are candidates (frozen, focus) and whether a step is
//! kept stay with the host.

use std::fmt;

/// Why a repair step was refused. Nothing is changed on a refusal.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OutlierRepairError {
    /// The limit is not a finite number greater than zero.
    InvalidLimit {
        /// The refused limit.
        limit: f64,
    },
    /// No candidate values were given.
    NoCandidates,
    /// A candidate is NaN or infinite.
    NonFiniteValue {
        /// The candidate's index (`0` for [`shrink_outlier`]).
        index: usize,
        /// The refused value.
        value: f64,
    },
    /// A candidate is not beyond the limit, so it is not an outlier.
    WithinLimit {
        /// The candidate's index (`0` for [`shrink_outlier`]).
        index: usize,
        /// The candidate's value.
        value: f64,
        /// The limit it does not exceed.
        limit: f64,
    },
    /// The draw is not in `[0, 1)`.
    InvalidDraw {
        /// The refused draw.
        draw: f64,
    },
}

impl fmt::Display for OutlierRepairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimit { limit } => write!(
                f,
                "outlier repair limit {limit} must be a finite number greater than zero"
            ),
            Self::NoCandidates => write!(f, "outlier repair needs at least one candidate value"),
            Self::NonFiniteValue { index, value } => {
                write!(f, "outlier candidate {index} is {value}; it must be finite")
            }
            Self::WithinLimit {
                index,
                value,
                limit,
            } => write!(
                f,
                "outlier candidate {index} is {value}, which is not beyond the limit {limit}"
            ),
            Self::InvalidDraw { draw } => {
                write!(f, "outlier pick draw {draw} must be in [0, 1)")
            }
        }
    }
}

impl std::error::Error for OutlierRepairError {}

fn check_limit(limit: f64) -> Result<(), OutlierRepairError> {
    if limit.is_finite() && limit > 0.0 {
        Ok(())
    } else {
        Err(OutlierRepairError::InvalidLimit { limit })
    }
}

fn check_candidate(index: usize, value: f64, limit: f64) -> Result<(), OutlierRepairError> {
    if !value.is_finite() {
        return Err(OutlierRepairError::NonFiniteValue { index, value });
    }
    if value.abs() <= limit {
        return Err(OutlierRepairError::WithinLimit {
            index,
            value,
            limit,
        });
    }
    Ok(())
}

/// One repair step for a value beyond `limit`: one decade closer to the
/// limit (`|value| / 10`), never below `limit`, with the sign kept.
///
/// A decade rather than a snap is deliberate: a neuron fed by a ~1e15 weight
/// into a saturating squash is pinned, so one decade down is expected to leave
/// its output unchanged while the penalty strictly falls. About 14 steps walk
/// 9e15 down to 100.
///
/// # Errors
/// [`OutlierRepairError::InvalidLimit`], or
/// [`OutlierRepairError::NonFiniteValue`] / [`OutlierRepairError::WithinLimit`]
/// when `value` is not a finite value beyond `limit`.
pub fn shrink_outlier(value: f64, limit: f64) -> Result<f64, OutlierRepairError> {
    check_limit(limit)?;
    check_candidate(0, value, limit)?;
    Ok(limit.max(value.abs() / 10.0).copysign(value))
}

/// Which of `values` a repair step should take, with probability proportional
/// to `log10(|value| / limit)`, the decade steps it still needs. Each decade
/// step saves the same penalty, so spending steps in proportion to the steps
/// left is the fair allocation; a uniform pick almost never reaches a lone 9e15
/// among thousands of values just above the limit.
///
/// The weights are summed in order and `draw · total` is located in their
/// running sum; a rounding overrun past the end answers the last index.
///
/// # Errors
/// [`OutlierRepairError::InvalidLimit`], [`OutlierRepairError::NoCandidates`],
/// [`OutlierRepairError::InvalidDraw`] for a draw outside `[0, 1)`, or the
/// first candidate that is not a finite value beyond `limit`.
pub fn pick_outlier(values: &[f64], limit: f64, draw: f64) -> Result<usize, OutlierRepairError> {
    check_limit(limit)?;
    if values.is_empty() {
        return Err(OutlierRepairError::NoCandidates);
    }
    if !(0.0..1.0).contains(&draw) {
        return Err(OutlierRepairError::InvalidDraw { draw });
    }
    for (index, &value) in values.iter().enumerate() {
        check_candidate(index, value, limit)?;
    }
    let decades: Vec<f64> = values.iter().map(|v| (v.abs() / limit).log10()).collect();
    let total: f64 = decades.iter().sum();
    let target = draw * total;
    let mut cumulative = 0.0;
    for (index, decade) in decades.iter().enumerate() {
        cumulative += decade;
        if target < cumulative {
            return Ok(index);
        }
    }
    Ok(decades.len() - 1)
}
