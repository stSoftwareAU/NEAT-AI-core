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
use crate::compact_creature::CompactOutcome;
use crate::compact_score_verified::{CandidateScore, ScoreVerifiedError, improves, score_trial};
use crate::creature::{CreatureExport, compile_creature};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};

/// One observation input the caller proved takes `value` on every record of the corpus it scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservedConstant {
    /// Observation input index.
    pub input: usize,
    /// The value the input takes on every record.
    pub value: f32,
}

/// Why an observed-constant fold was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum ObservedConstantError {
    /// The creature does not compile.
    InvalidCreature(String),
    /// An index out of range, a non-finite value, or an input listed twice.
    InvalidObservation(String),
    /// The fold would break the frozen-topology rule against the input
    /// (Issue #964): it removes a frozen neuron, or removes or rewires a synapse
    /// touching one, or a frozen synapse.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for ObservedConstantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::InvalidObservation(message) => write!(f, "invalid observation: {message}"),
            Self::FrozenTopology(error) => {
                write!(f, "fold would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for ObservedConstantError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(error) => Some(error),
            _ => None,
        }
    }
}

/// Fold synapses from the observed constant inputs into their consumers.
///
/// Beyond [`fold_constants`](crate::fold_constants), this corpus-specific entry
/// point also folds a hidden neuron whose every inbound weight is zero (its
/// activation is `squash(bias)`), merges a nonzero constant term into an
/// existing constant edge of the same `IF` role, and rewires a constant neuron's
/// `IF` edge onto a `constant` neuron. With no observations and none of those
/// shapes the result equals [`fold_constants`](crate::fold_constants).
///
/// The result is a candidate: [`score_observed_constants`] is the gate that
/// keeps it only on a strictly higher paired score.
///
/// # Errors
/// [`ObservedConstantError::InvalidObservation`] for an index out of range, a
/// non-finite value or an input listed twice,
/// [`ObservedConstantError::InvalidCreature`] when the creature does not
/// compile, and [`ObservedConstantError::FrozenTopology`] when the fold would
/// remove a frozen neuron, or remove or rewire a synapse touching one, or a
/// frozen synapse (Issue #964).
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
    let fold = fold_observed(creature, &values, &HashMap::new(), &inputs);
    check_frozen_topology(creature, &fold.creature)
        .map_err(ObservedConstantError::FrozenTopology)?;
    Ok(fold)
}

/// What [`score_observed_constants`] decided.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservedFoldReport {
    /// The folded creature when it was accepted, otherwise a clone of the input.
    pub creature: CreatureExport,
    /// [`CompactOutcome::Changed`] only when the candidate scored strictly higher.
    pub outcome: CompactOutcome,
    /// The score of the creature as given.
    pub baseline: CandidateScore,
    /// The candidate's score on the same scorer; `None` when nothing folded, so
    /// there was no candidate to score.
    pub candidate: Option<CandidateScore>,
}

/// Why [`score_observed_constants`] returned no creature.
#[derive(Debug)]
pub enum ObservedFoldScoreError<E> {
    /// The observations or the creature were refused.
    Observation(ObservedConstantError),
    /// The deadline, the scorer or a score was refused.
    Score(ScoreVerifiedError<E>),
}

impl<E: fmt::Display> fmt::Display for ObservedFoldScoreError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Observation(e) => write!(f, "Observed-constant fold refused: {e}"),
            Self::Score(e) => write!(f, "Observed-constant scoring failed: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for ObservedFoldScoreError<E> {}

/// Fold the observed constants and keep the candidate only when the caller's
/// paired scorer says it is strictly better (Issue #899).
///
/// `scorer` is the caller's authoritative scorer on the corpus the observations
/// were measured on. It scores the creature as given, then the candidate from
/// [`fold_observed_constants`]; the candidate is kept only when its score is
/// strictly higher and its out-of-sample score, when present, is no lower (the
/// rule [`score_verified_prune`](crate::score_verified_prune) uses). An equal
/// score keeps the original. When nothing folds, only the baseline is scored.
/// `expired` is polled before each score; a deadline or scorer error returns no
/// creature. A fold that would break the frozen topology is refused before any
/// score as [`ObservedFoldScoreError::Observation`] carrying
/// [`ObservedConstantError::FrozenTopology`] (Issue #964).
pub fn score_observed_constants<E>(
    creature: &CreatureExport,
    observed: &[ObservedConstant],
    mut scorer: impl FnMut(&CreatureExport) -> Result<CandidateScore, E>,
    mut expired: impl FnMut() -> bool,
) -> Result<ObservedFoldReport, ObservedFoldScoreError<E>> {
    use ObservedFoldScoreError::{Observation, Score};

    let fold = fold_observed_constants(creature, observed).map_err(Observation)?;
    let baseline = score_trial(creature, 0, &mut scorer, &mut expired).map_err(Score)?;
    if !fold.changed() {
        return Ok(ObservedFoldReport {
            creature: creature.clone(),
            outcome: CompactOutcome::NoOp,
            baseline,
            candidate: None,
        });
    }
    let candidate = score_trial(&fold.creature, 1, &mut scorer, &mut expired).map_err(Score)?;
    let accepted = improves(candidate, baseline).map_err(Score)?;
    Ok(ObservedFoldReport {
        creature: if accepted {
            fold.creature
        } else {
            creature.clone()
        },
        outcome: if accepted {
            CompactOutcome::Changed
        } else {
            CompactOutcome::NoOp
        },
        baseline,
        candidate: Some(candidate),
    })
}
