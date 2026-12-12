//! Caller-observed constant inputs (Issue #899).
//!
//! A caller (the scorer or a GRQ sampler) may have measured that some
//! observation inputs take one value on every record of the corpus it scores.
//! [`fold_observed_constants`] folds the synapses from those inputs through the
//! existing structural constant fold in `compact_constant_fold`.
//!
//! The values are corpus-specific: the result is a candidate the caller must
//! score, and accept only on a strictly higher paired authoritative score. Core
//! never scans a corpus, and plain [`fold_constants`](crate::fold_constants)
//! never treats an observation as constant.

use std::collections::HashMap;
use std::fmt;

use crate::compact_constant_fold::{ConstantFold, fold_observed};
use crate::creature::{CreatureExport, compile_creature};

/// One observation input the caller proved takes `value` on every record of the corpus it scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservedConstant {
    /// Observation input index.
    pub input: usize,
    /// The value the input takes on every record.
    pub value: f32,
}

/// Why an observed-constant fold was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservedConstantError {
    /// The creature does not compile.
    InvalidCreature(String),
    /// An index out of range, a non-finite value, or an input listed twice.
    InvalidObservation(String),
}

impl fmt::Display for ObservedConstantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::InvalidObservation(message) => write!(f, "invalid observation: {message}"),
        }
    }
}

impl std::error::Error for ObservedConstantError {}

/// Fold synapses from the observed constant inputs into their consumers.
///
/// With no observations the result equals [`fold_constants`](crate::fold_constants).
pub fn fold_observed_constants(
    creature: &CreatureExport,
    observed: &[ObservedConstant],
) -> Result<ConstantFold, ObservedConstantError> {
    for constant in observed {
        if constant.input >= creature.input {
            return Err(ObservedConstantError::InvalidObservation(format!(
                "input {} is outside the {} declared inputs",
                constant.input, creature.input
            )));
        }
        if !constant.value.is_finite() {
            return Err(ObservedConstantError::InvalidObservation(format!(
                "input {} has a non-finite value",
                constant.input
            )));
        }
    }
    let mut listed: Vec<usize> = observed.iter().map(|c| c.input).collect();
    listed.sort_unstable();
    if let Some(pair) = listed.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(ObservedConstantError::InvalidObservation(format!(
            "input {} is listed twice",
            pair[0]
        )));
    }
    compile_creature(creature)
        .map_err(|error| ObservedConstantError::InvalidCreature(error.to_string()))?;

    let mut values: HashMap<String, f64> = HashMap::new();
    let mut inputs = vec![0.0_f32; creature.input];
    for constant in observed {
        values.insert(
            format!("input-{}", constant.input),
            f64::from(constant.value),
        );
        inputs[constant.input] = constant.value;
    }
    Ok(fold_observed(creature, &values, &inputs))
}
