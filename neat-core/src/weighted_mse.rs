//! Weighted MSE: a mean squared error with one weight per output.
//!
//! A creature with several outputs on different scales, such as one forecast
//! per horizon where long horizons move far more than short ones, needs each
//! output's squared error scaled so no output drowns the others out. The usual
//! scale-free choice weights output `i` by `1 / E[target_i²]`, which makes each
//! term the error relative to predicting zero (for a change forecast, relative
//! to predicting no change). The caller picks the weights; this module only
//! applies them, the same way for scoring and for training.
//!
//! With every weight `1.0` this is exactly [`crate::loss::mse_record`].

use crate::network::CompiledNetwork;
use std::fmt;

/// Output weights that cannot weight a creature's outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputWeightsError {
    /// There is not exactly one weight per output.
    WrongCount {
        /// Weights given.
        weights: usize,
        /// The creature's output count.
        outputs: usize,
    },
    /// A weight is zero, negative or not finite.
    NotPositive {
        /// The weight's output index.
        index: usize,
        /// The weight given.
        weight: f32,
    },
}

impl fmt::Display for OutputWeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongCount { weights, outputs } => write!(
                f,
                "{weights} output weights given for a creature with {outputs} outputs; \
                 give exactly one weight per output"
            ),
            Self::NotPositive { index, weight } => write!(
                f,
                "output weight {index} is {weight}; every output weight must be a positive, \
                 finite number"
            ),
        }
    }
}

impl std::error::Error for OutputWeightsError {}

/// Check that `weights` has one positive, finite weight per output.
///
/// # Errors
/// [`OutputWeightsError`] naming the first problem found.
pub fn validate_output_weights(weights: &[f32], outputs: usize) -> Result<(), OutputWeightsError> {
    if weights.len() != outputs {
        return Err(OutputWeightsError::WrongCount {
            weights: weights.len(),
            outputs,
        });
    }
    match weights.iter().position(|w| !(w.is_finite() && *w > 0.0)) {
        Some(index) => Err(OutputWeightsError::NotPositive {
            index,
            weight: weights[index],
        }),
        None => Ok(()),
    }
}

/// [`validate_output_weights`] as the JSON answer the WASM bundle returns to
/// NEAT-AI (NEAT-AI#4339), so the rule has one owner on both sides of the
/// boundary.
///
/// - `{"ok":true}` when the weights pass.
/// - `{"ok":false,"kind":"wrongCount","weights":W,"outputs":O,"message":…}`
/// - `{"ok":false,"kind":"notPositive","index":I,"message":…}`
///
/// The refused weight is not echoed back: JSON cannot carry NaN or an
/// infinity, and the caller still holds the array it passed. `message` is the
/// [`OutputWeightsError`] text.
pub fn validate_output_weights_json(weights: &[f32], outputs: usize) -> String {
    let answer = match validate_output_weights(weights, outputs) {
        Ok(()) => serde_json::json!({ "ok": true }),
        Err(err @ OutputWeightsError::WrongCount { weights, outputs }) => serde_json::json!({
            "ok": false,
            "kind": "wrongCount",
            "weights": weights,
            "outputs": outputs,
            "message": err.to_string(),
        }),
        Err(err @ OutputWeightsError::NotPositive { index, .. }) => serde_json::json!({
            "ok": false,
            "kind": "notPositive",
            "index": index,
            "message": err.to_string(),
        }),
    };
    answer.to_string()
}

/// Weighted MSE for one record: the mean over outputs of
/// `weight_i · (target_i − output_i)²`, accumulated in `f64`.
///
/// Pairs are taken in order and the divisor is `outputs.len()`, as in
/// [`crate::loss::mse_record`]. Returns `0.0` when `outputs` is empty. The
/// weights are not checked here: use [`validate_output_weights`] first, or the
/// batch entry point [`weighted_mse_sum_batch_packed`], which checks them.
pub fn weighted_mse_record(targets: &[f32], outputs: &[f32], weights: &[f32]) -> f64 {
    if outputs.is_empty() {
        return 0.0;
    }
    let inv_outputs = 1.0 / outputs.len() as f64;
    let sum: f64 = targets
        .iter()
        .zip(outputs)
        .zip(weights)
        .map(|((t, o), w)| {
            let diff = f64::from(*t - *o);
            f64::from(*w) * diff * diff
        })
        .sum();
    sum * inv_outputs
}

/// Fused activate + weighted MSE over packed `[inputs…, targets…]` records,
/// returning the sum of the per-record costs (divide by the record count for
/// the mean).
///
/// # Errors
/// [`OutputWeightsError`] when `weights` is not one positive, finite weight
/// per output.
pub fn weighted_mse_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
    weights: &[f32],
) -> Result<f64, OutputWeightsError> {
    validate_output_weights(weights, num_outputs)?;
    Ok(crate::loss::scan_packed_records(
        network,
        records,
        input_size,
        num_outputs,
        forward_only,
        |targets, outputs| weighted_mse_record(targets, outputs, weights),
    ))
}
