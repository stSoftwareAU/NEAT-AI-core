//! What each built-in cost means: its name, the task it describes, how a record
//! and a dataset are scored with it, and when a run has met its target
//! (NEAT-AI#4487).
//!
//! The maths of one record stays in [`crate::loss`] and
//! [`crate::weighted_mse`]; this module says which of it a cost uses. A caller
//! may also score with a cost of its own, which core cannot run. Where that
//! matters a function takes the cost's *name*, and a name core does not know is
//! that caller's own cost: it is a plain mean, nothing is known about its task,
//! and its name is never repeated back.

use crate::loss::{
    cross_entropy_record, hinge_record, mae_record, mape_record, mse_record, msle_record,
};
use serde::Serialize;
use std::fmt;

/// A cost core can score a record with. The names are NEAT-AI's `costName`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CostKind {
    /// `CROSS_ENTROPY`.
    CrossEntropy,
    /// `MSE`: mean squared error.
    Mse,
    /// `RMSE`: the square root of the mean squared error over the whole
    /// dataset. See [`finalise_mean`].
    Rmse,
    /// `MAE`: mean absolute error.
    Mae,
    /// `MAPE`: mean absolute percentage error.
    Mape,
    /// `MSLE`: see [`msle_record`].
    Msle,
    /// `HINGE`.
    Hinge,
}

impl CostKind {
    /// Every cost, in the order NEAT-AI lists them.
    pub const ALL: [Self; 7] = [
        Self::CrossEntropy,
        Self::Mse,
        Self::Rmse,
        Self::Mae,
        Self::Mape,
        Self::Msle,
        Self::Hinge,
    ];

    /// The cost with this exact name, or `None` for a caller's own cost.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// The cost's name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CrossEntropy => "CROSS_ENTROPY",
            Self::Mse => "MSE",
            Self::Rmse => "RMSE",
            Self::Mae => "MAE",
            Self::Mape => "MAPE",
            Self::Msle => "MSLE",
            Self::Hinge => "HINGE",
        }
    }

    /// Whether the dataset figure is the root of the mean, not the mean. A
    /// caller adding records up must then add [`CostKind::Mse`], because the
    /// mean of the roots is a different, smaller number.
    pub const fn is_root_of_mean(self) -> bool {
        matches!(self, Self::Rmse)
    }

    /// Whether each output can have a weight of its own: only where the loss is
    /// a squared error.
    pub const fn accepts_output_weights(self) -> bool {
        matches!(self, Self::Mse | Self::Rmse)
    }

    /// This cost for one record.
    ///
    /// # Errors
    /// [`CostError::WrongCount`] when there is not one target per output, and
    /// [`CostError::NotAProbability`] when cross entropy is given an output
    /// outside `[0, 1]`.
    pub fn record_error(self, targets: &[f32], outputs: &[f32]) -> Result<f64, CostError> {
        if targets.len() != outputs.len() {
            return Err(CostError::WrongCount {
                targets: targets.len(),
                outputs: outputs.len(),
            });
        }
        Ok(match self {
            Self::CrossEntropy => {
                let outside = outputs.iter().position(|o| *o < 0.0 || *o > 1.0);
                if let Some(index) = outside {
                    return Err(CostError::NotAProbability {
                        index,
                        output: outputs[index],
                    });
                }
                cross_entropy_record(targets, outputs)
            }
            Self::Mse => mse_record(targets, outputs),
            Self::Rmse => mse_record(targets, outputs).sqrt(),
            Self::Mae => mae_record(targets, outputs),
            Self::Mape => mape_record(targets, outputs),
            Self::Msle => msle_record(targets, outputs),
            Self::Hinge => hinge_record(targets, outputs),
        })
    }
}

impl fmt::Display for CostKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A record a cost cannot score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CostError {
    /// Core has no loss of that name.
    UnknownCost,
    /// There is not one target per output.
    WrongCount {
        /// Targets given.
        targets: usize,
        /// Outputs given.
        outputs: usize,
    },
    /// Cross entropy takes a logarithm of each output, which must be a
    /// probability.
    NotAProbability {
        /// The output's index.
        index: usize,
        /// The output given.
        output: f32,
    },
}

impl fmt::Display for CostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownCost => f.write_str("core has no loss for a cost of that name"),
            Self::WrongCount { targets, outputs } => {
                write!(f, "{targets} target(s) given for {outputs} output(s)")
            }
            Self::NotAProbability { index, output } => {
                write!(
                    f,
                    "CROSS_ENTROPY: output[{index}] = {output} is outside [0,1]"
                )
            }
        }
    }
}

impl std::error::Error for CostError {}

/// The dataset figure for a sum of record errors: the mean, or for a
/// root-of-mean cost the root of the mean. A caller's own cost is a mean.
///
/// `record_count` must not be zero.
pub fn finalise_mean(cost_name: &str, error_sum: f64, record_count: f64) -> f64 {
    let mean = error_sum / record_count;
    match CostKind::from_name(cost_name) {
        Some(kind) if kind.is_root_of_mean() => mean.sqrt(),
        _ => mean,
    }
}

/// How a record's targets relate to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CostTopology {
    /// Each output has a target of its own.
    Independent,
    /// The targets are probabilities that sum to one.
    Simplex,
    /// A signed margin.
    Margin,
    /// Not known.
    Unknown,
}

/// The values a cost's targets take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CostRange {
    /// Any number.
    Unbounded,
    /// Zero or more.
    Positive,
    /// `[0, 1]`.
    Unit,
    /// `[-1, 1]`.
    SignedUnit,
}

/// The squashes that suit a cost on an output neuron.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSquashFamily {
    /// Any number.
    Unbounded,
    /// Zero or more.
    Positive,
    /// `[0, 1]`.
    BoundedUnipolar,
    /// `[-1, 1]`.
    BoundedBipolar,
    /// No preference.
    Any,
}

/// The task a cost describes. Discovery and the evolution defaults read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskDescriptor {
    /// The cost's name, or [`OTHER_COST_NAME`].
    pub cost_name: &'static str,
    /// How the targets relate to each other.
    pub topology: CostTopology,
    /// The values the targets take.
    pub range: CostRange,
    /// The squashes that suit an output.
    pub output_squash_family: OutputSquashFamily,
}

/// What a caller's own cost is called. Its real name goes no further.
pub const OTHER_COST_NAME: &str = "OTHER";

/// A cost that is described, and given an output squash, but that core has no
/// loss for: cross entropy where every output is a yes or no of its own.
const BINARY_CROSS_ENTROPY: &str = "BINARY_CROSS_ENTROPY";

impl TaskDescriptor {
    /// The task the cost with this exact name describes.
    pub fn from_cost_name(name: &str) -> Self {
        use {CostRange as Range, CostTopology as Topology, OutputSquashFamily as Family};
        let (cost_name, topology, range, output_squash_family) = match CostKind::from_name(name) {
            Some(kind) => {
                let (topology, range, family) = match kind {
                    CostKind::Mse | CostKind::Rmse | CostKind::Mae => {
                        (Topology::Independent, Range::Unbounded, Family::Unbounded)
                    }
                    CostKind::Mape | CostKind::Msle => {
                        (Topology::Independent, Range::Positive, Family::Positive)
                    }
                    CostKind::CrossEntropy => {
                        (Topology::Simplex, Range::Unit, Family::BoundedUnipolar)
                    }
                    CostKind::Hinge => {
                        (Topology::Margin, Range::SignedUnit, Family::BoundedBipolar)
                    }
                };
                (kind.name(), topology, range, family)
            }
            None if name == BINARY_CROSS_ENTROPY => (
                BINARY_CROSS_ENTROPY,
                Topology::Independent,
                Range::Unit,
                Family::BoundedUnipolar,
            ),
            None => (
                OTHER_COST_NAME,
                Topology::Unknown,
                Range::Unbounded,
                Family::Any,
            ),
        };
        Self {
            cost_name,
            topology,
            range,
            output_squash_family,
        }
    }
}

/// The name of the squash a new creature's outputs are given for a cost, or
/// `None` to leave each to chance, as regression and a caller's own cost do.
///
/// A name and not a [`crate::squash::SquashType`], because `SOFTMAX` has none:
/// it marks an output layer as a set of classes and compiles as `LOGISTIC`.
///
/// `outputs` is any number a JavaScript caller holds. One that is not a count
/// gets `None`.
pub fn output_squash_for_cost(cost_name: &str, outputs: f64) -> Option<&'static str> {
    if !outputs.is_finite() || outputs < 1.0 {
        return None;
    }
    if cost_name == BINARY_CROSS_ENTROPY {
        return Some("LOGISTIC");
    }
    match CostKind::from_name(cost_name)? {
        // One class has nothing to be weighed against, so it is a plain
        // probability.
        CostKind::CrossEntropy if outputs < 2.0 => Some("LOGISTIC"),
        CostKind::CrossEntropy => Some("SOFTMAX"),
        CostKind::Hinge => Some("TANH"),
        CostKind::Mse | CostKind::Rmse | CostKind::Mae | CostKind::Mape | CostKind::Msle => None,
    }
}

/// Whether a run has met its target: `error <= target_error`.
///
/// A target the cost can never mean, below zero, or above one for a cost in
/// `[0, 1]`, stops nothing, and the run goes on to its other limits. A caller's
/// own cost can mean any number.
pub fn should_stop_early(error: f64, target_error: f64, cost_name: &str) -> bool {
    let meant = match TaskDescriptor::from_cost_name(cost_name).range {
        CostRange::Unit => (0.0..=1.0).contains(&target_error),
        CostRange::Positive | CostRange::SignedUnit => target_error >= 0.0,
        CostRange::Unbounded => true,
    };
    meant && error <= target_error
}

/// Whether a creature takes the lead: a strictly higher score. A NaN score
/// never leads, and any other takes the lead from one.
pub fn is_better_champion(candidate_score: f64, best_score: f64) -> bool {
    if candidate_score.is_nan() {
        return false;
    }
    best_score.is_nan() || candidate_score > best_score
}

/// What is fixed about a cost, as the JSON the WASM bundle gives NEAT-AI.
///
/// ```json
/// { "costName": "MSE", "rootOfMean": false, "acceptsOutputWeights": true,
///   "topology": "independent", "range": "unbounded",
///   "outputSquashFamily": "unbounded",
///   "discovery": { "targetTopology": "Independent", "targetRange": "Unbounded",
///                  "outputSquashFamily": "Unbounded" } }
/// ```
///
/// `costName` is [`OTHER_COST_NAME`] for a name core does not know.
/// `discovery` is the same task as NEAT-AI-Discovery's library reads it, whose
/// names are the Rust ones.
pub fn cost_facts_json(cost_name: &str) -> String {
    let task = TaskDescriptor::from_cost_name(cost_name);
    let kind = CostKind::from_name(cost_name);
    serde_json::json!({
        "costName": task.cost_name,
        "rootOfMean": kind.is_some_and(CostKind::is_root_of_mean),
        "acceptsOutputWeights": kind.is_some_and(CostKind::accepts_output_weights),
        "topology": task.topology,
        "range": task.range,
        "outputSquashFamily": task.output_squash_family,
        "discovery": {
            "targetTopology": format!("{:?}", task.topology),
            "targetRange": format!("{:?}", task.range),
            "outputSquashFamily": format!("{:?}", task.output_squash_family),
        },
    })
    .to_string()
}

/// [`CostKind::record_error`] for a caller that holds the cost's name.
///
/// # Errors
/// [`CostError::UnknownCost`] for a caller's own cost, and
/// [`CostKind::record_error`]'s.
pub fn cost_record_error(
    cost_name: &str,
    targets: &[f32],
    outputs: &[f32],
) -> Result<f64, CostError> {
    CostKind::from_name(cost_name)
        .ok_or(CostError::UnknownCost)?
        .record_error(targets, outputs)
}
