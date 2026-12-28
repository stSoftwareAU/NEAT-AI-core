//! The settings of a training run: what NEAT-AI's options leave out, how far each
//! may go, and the options it no longer has (NEAT-AI#4488).
//!
//! [`crate::backprop_signal::BackpropConfig`] is another set, with defaults of its
//! own: the ones NEAT-AI-Backpropagation and NEAT-AI-Lamarck apply a learning
//! signal with.
//!
//! [`training_config_json`] is the same across the WASM boundary. It is given the
//! options and answers the settings, or why it cannot:
//!
//! ```json
//! { "learningRate": 0.02, "dropoutRate": 0.1 }
//! { "ok": true, "config": { "learningRate": 0.02, "learningRateStrategy": "fixed" } }
//! { "ok": false, "failure": { "reason": "REMOVED_OPTION", "message": "…" } }
//! ```

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::backprop_signal::LearningRateStrategy;

/// What a decaying learning rate is multiplied by, unless the caller says.
pub const LEARNING_RATE_DECAY: f64 = 0.95;

const NO_REGULARISATION: &str = "the Rust trainer has no L1 or L2 regularisation option";

/// The options NEAT-AI no longer has, with why.
const REMOVED: [(&str, &str); 15] = [
    (
        "warmRestartPeriod",
        "the Rust trainer's warm-restart cycle is fixed at 10 iterations",
    ),
    (
        "biasWeightCoordinationFactor",
        "the Rust trainer has no bias-weight coordination step",
    ),
    (
        "generations",
        "the Rust trainer has no generational dampening",
    ),
    (
        "trainingMutationRate",
        "the Rust trainer has no training mutation step",
    ),
    (
        "limitBiasScale",
        "the Rust trainer has no bias magnitude limit option",
    ),
    (
        "limitWeightScale",
        "the Rust trainer has no weight magnitude limit option",
    ),
    (
        "disableBiasAdjustment",
        "the Rust trainer always adjusts biases",
    ),
    (
        "disableWeightAdjustment",
        "the Rust trainer always adjusts weights",
    ),
    (
        "batchSize",
        "the Rust trainer has no mini-batch size option",
    ),
    (
        "initialLearningRate",
        "the Rust trainer starts every learning-rate strategy from learningRate",
    ),
    ("l1WeightDecay", NO_REGULARISATION),
    ("l2WeightDecay", NO_REGULARISATION),
    ("l1BiasDecay", NO_REGULARISATION),
    ("l2BiasDecay", NO_REGULARISATION),
    ("log", "the Rust trainer does not log per iteration"),
];

/// Whether a trainer makes a layer's weight changes orthogonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GradientOrthogonalisation {
    /// It does not.
    #[default]
    None,
    /// With Muon's Newton-Schulz iteration.
    Muon,
}

/// What a caller asks of a training run. Whatever is `None` is a default.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TrainingOptions {
    /// Take the records in their own order.
    pub disable_random_samples: Option<bool>,
    /// From 0.001 to 1.
    pub learning_rate: Option<f64>,
    /// The furthest one iteration moves a bias. At least 0.
    pub maximum_bias_adjustment_scale: Option<f64>,
    /// The furthest one iteration moves a weight. At least 0.
    pub maximum_weight_adjustment_scale: Option<f64>,
    /// The smallest change worth making.
    pub plank_constant: Option<f64>,
    /// The share of the neurons to update.
    pub sparse_ratio: Option<f64>,
    /// How the learning rate changes over the run.
    pub learning_rate_strategy: Option<LearningRateStrategy>,
    /// From 0.1 to 1.
    pub learning_rate_decay: Option<f64>,
    /// The share of the hidden neurons to switch off, from 0 to 1.
    pub dropout_rate: Option<f64>,
    /// Divide a neuron's error by the square root of how many it feeds.
    pub normalise_gradients: Option<bool>,
    /// Whether a layer's weight changes are made orthogonal.
    pub gradient_orthogonalisation: Option<GradientOrthogonalisation>,
}

/// The settings of a training run, each in range. The fields are those of
/// [`TrainingOptions`].
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
#[allow(missing_docs, reason = "`TrainingOptions` documents each")]
pub struct TrainingConfig {
    pub disable_random_samples: bool,
    pub maximum_bias_adjustment_scale: f64,
    pub maximum_weight_adjustment_scale: f64,
    pub learning_rate: f64,
    pub plank_constant: f64,
    pub sparse_ratio: f64,
    pub learning_rate_strategy: LearningRateStrategy,
    pub learning_rate_decay: f64,
    pub dropout_rate: f64,
    pub normalise_gradients: bool,
    pub gradient_orthogonalisation: GradientOrthogonalisation,
}

impl TrainingConfig {
    /// The settings `options` asks for. `random` answers a number in `[0, 1)`. It
    /// is called once, for the strategy, when neither that nor a learning rate is
    /// given.
    pub fn new(options: &TrainingOptions, random: impl FnOnce() -> f64) -> Self {
        let strategy = options.learning_rate_strategy.unwrap_or_else(|| {
            if options.learning_rate.is_some() {
                return LearningRateStrategy::Fixed;
            }
            match random() {
                draw if draw < 0.3 => LearningRateStrategy::Decay,
                draw if draw < 0.55 => LearningRateStrategy::Adaptive,
                draw if draw < 0.75 => LearningRateStrategy::WarmRestart,
                _ => LearningRateStrategy::Fixed,
            }
        });
        let largest_step = |scale: Option<f64>| scale.unwrap_or(1.0).max(0.0);
        Self {
            disable_random_samples: options.disable_random_samples.unwrap_or(false),
            maximum_bias_adjustment_scale: largest_step(options.maximum_bias_adjustment_scale),
            maximum_weight_adjustment_scale: largest_step(options.maximum_weight_adjustment_scale),
            learning_rate: options.learning_rate.unwrap_or(0.01).clamp(0.001, 1.0),
            plank_constant: options.plank_constant.unwrap_or(1e-7),
            sparse_ratio: options.sparse_ratio.unwrap_or(1.0),
            learning_rate_strategy: strategy,
            learning_rate_decay: options
                .learning_rate_decay
                .unwrap_or(LEARNING_RATE_DECAY)
                .clamp(0.1, 1.0),
            dropout_rate: options.dropout_rate.unwrap_or(0.0).clamp(0.0, 1.0),
            normalise_gradients: options.normalise_gradients.unwrap_or(false),
            gradient_orthogonalisation: options.gradient_orthogonalisation.unwrap_or_default(),
        }
    }
}

/// Why options cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrainingConfigError {
    /// NEAT-AI no longer has the option.
    RemovedOption {
        /// Its name.
        option: &'static str,
        /// Why it went.
        why: &'static str,
    },
    /// An option is not of its type, or the options are not a JSON object.
    InvalidType(String),
    /// The strategy could not be drawn: what the callback threw.
    Random(String),
}

impl TrainingConfigError {
    /// NEAT-AI's `ConfigurationError` reason.
    const fn reason(&self) -> &'static str {
        match self {
            Self::RemovedOption { .. } => "REMOVED_OPTION",
            Self::InvalidType(_) => "INVALID_TYPE",
            Self::Random(_) => "RANDOM",
        }
    }
}

impl fmt::Display for TrainingConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RemovedOption { option, why } => write!(
                f,
                "{option}: {why}, so this option was removed from NEAT-AI (Issues #4240, #4241); \
                 remove it from the training options"
            ),
            Self::InvalidType(message) => write!(f, "invalid training options: {message}"),
            Self::Random(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TrainingConfigError {}

impl TrainingOptions {
    /// Read NEAT-AI's training options. Keys that are none of these are left to
    /// whoever they are for.
    ///
    /// # Errors
    ///
    /// When NEAT-AI no longer has one of them, or one is not of its type.
    pub fn from_json(options: &str) -> Result<Self, TrainingConfigError> {
        let invalid =
            |error: serde_json::Error| TrainingConfigError::InvalidType(error.to_string());
        let options: Map<String, Value> = serde_json::from_str(options).map_err(invalid)?;
        let mut removed = REMOVED.iter();
        if let Some((option, why)) = removed.find(|(option, _)| options.contains_key(*option)) {
            return Err(TrainingConfigError::RemovedOption { option, why });
        }
        serde_json::from_value(Value::Object(options.clone())).map_err(|error| {
            // Serde says what was wrong, but not with which option.
            let named = options.into_iter().find_map(|(option, value)| {
                let alone = Map::from_iter([(option.clone(), value)]);
                let error = serde_json::from_value::<Self>(Value::Object(alone)).err()?;
                Some(TrainingConfigError::InvalidType(format!(
                    "{option}: {error}"
                )))
            });
            named.unwrap_or_else(|| invalid(error))
        })
    }
}

/// [`TrainingConfig::new`], as the module says it. `random` answers a number in
/// `[0, 1)`, or why it could not. This never panics.
#[must_use]
pub fn training_config_json(options: &str, random: impl FnOnce() -> Result<f64, String>) -> String {
    let answer = match configure(options, random) {
        Ok(config) => json!({ "ok": true, "config": config }),
        Err(error) => json!({
            "ok": false,
            "failure": { "reason": error.reason(), "message": error.to_string() },
        }),
    };
    answer.to_string()
}

fn configure(
    options: &str,
    random: impl FnOnce() -> Result<f64, String>,
) -> Result<TrainingConfig, TrainingConfigError> {
    let options = TrainingOptions::from_json(options)?;
    let mut thrown = None;
    let config = TrainingConfig::new(&options, || {
        random().unwrap_or_else(|message| {
            thrown = Some(message);
            f64::NAN
        })
    });
    thrown.map_or(Ok(config), |message| {
        Err(TrainingConfigError::Random(message))
    })
}
