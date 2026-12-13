//! Caller-observed activation ranges (Issue #902).
//!
//! A caller (the scorer or a GRQ sampler) may have measured that a neuron's
//! activation stays inside `[min, max]` on every record of the corpus it
//! scores. [`ObservedRange`] carries that claim, and is the range evidence
//! other corpus-dependent rewrites can reuse. Core never scans a corpus: it
//! trusts the claim only to build a candidate the caller must then score.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::creature::{CreatureExport, canonical_input_index, parse_squash_name};
use crate::range::{apply_get_range, apply_limit_range};
use crate::squash::SquashType;

/// The caller's claim that every activation of the neuron `uuid` on every
/// record of the corpus it scores lies in `[min, max]`.
///
/// `uuid` is an observation (`input-N`) or a listed hidden, output or constant
/// neuron. The claim excludes NaN.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservedRange {
    /// The observation or neuron the claim is about.
    pub uuid: String,
    /// Smallest activation seen.
    pub min: f32,
    /// Largest activation seen.
    pub max: f32,
}

/// Why an observed range was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservedRangeError {
    /// An unknown uuid, a non-finite or reversed bound, or a uuid listed twice.
    InvalidRange(String),
}

impl fmt::Display for ObservedRangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange(message) => write!(f, "invalid range: {message}"),
        }
    }
}

impl std::error::Error for ObservedRangeError {}

fn is_known(creature: &CreatureExport, uuid: &str) -> bool {
    canonical_input_index(uuid).is_some_and(|index| index < creature.input)
        || creature.neurons.iter().any(|n| n.uuid == uuid)
}

/// Refuse a range that names an unknown neuron, has a non-finite or reversed
/// bound, or repeats a uuid.
pub fn validate_observed_ranges(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<(), ObservedRangeError> {
    let mut seen: HashSet<&str> = HashSet::new();
    for range in ranges {
        let uuid = range.uuid.as_str();
        if !is_known(creature, uuid) {
            return Err(ObservedRangeError::InvalidRange(format!(
                "{uuid} is neither an observation input nor a listed neuron"
            )));
        }
        if !range.min.is_finite() || !range.max.is_finite() {
            return Err(ObservedRangeError::InvalidRange(format!(
                "{uuid} has a non-finite bound"
            )));
        }
        if range.min > range.max {
            return Err(ObservedRangeError::InvalidRange(format!(
                "{uuid} has min {} above max {}",
                range.min, range.max
            )));
        }
        if !seen.insert(uuid) {
            return Err(ObservedRangeError::InvalidRange(format!(
                "{uuid} is listed twice"
            )));
        }
    }
    Ok(())
}

/// Bounds on the value a synapse reads from `source_uuid`, or `None` when
/// unknown. Ranges must already be validated.
///
/// An observation is bounded only by the caller's range. A constant neuron is
/// the single value `apply_limit_range(Identity, bias)`. Any other neuron is
/// bounded by its squash range (widened to include 0, the NaN rule) intersected
/// with the caller's range. A backward read also sees the initial 0, so the
/// bound is widened to include it.
pub(crate) fn activation_bound(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    source_uuid: &str,
    read_is_backward: bool,
) -> Option<(f32, f32)> {
    let claimed = ranges
        .iter()
        .find(|r| r.uuid == source_uuid)
        .map(|r| (r.min, r.max));
    let bound = match creature.neurons.iter().find(|n| n.uuid == source_uuid) {
        None => claimed?,
        Some(neuron) if neuron.neuron_type == "constant" => {
            let v = apply_limit_range(SquashType::Identity, neuron.bias as f32);
            (v, v)
        }
        Some(neuron) => {
            let squash = match neuron.squash.as_deref() {
                None => SquashType::Identity,
                Some(name) => parse_squash_name(name).ok()?,
            };
            let (low, high) = apply_get_range(squash);
            let profile = (low.min(0.0), high.max(0.0));
            match claimed {
                None => profile,
                Some((lo, hi)) => {
                    let (lo, hi) = (lo.max(profile.0), hi.min(profile.1));
                    if lo > hi {
                        // Contradicts the squash range: trust neither.
                        return None;
                    }
                    (lo, hi)
                }
            }
        }
    };
    Some(if read_is_backward {
        (bound.0.min(0.0), bound.1.max(0.0))
    } else {
        bound
    })
}

/// Listed position of each neuron, for the backward-read test.
pub(crate) fn listed_positions(creature: &CreatureExport) -> HashMap<&str, usize> {
    creature
        .neurons
        .iter()
        .enumerate()
        .map(|(i, n)| (n.uuid.as_str(), i))
        .collect()
}
