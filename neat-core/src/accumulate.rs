//! Issue #1518 - WASM weight/bias batch accumulation for backpropagation.
//!
//! Migrates the tight arithmetic loops from TypeScript to Rust/WASM with
//! SIMD128 optimisation. The batch functions process 4 or 8 items at once,
//! eliminating JS/WASM boundary crossings per synapse/neuron.
//!
//! ## Weight accumulation layout
//!
//! Input arrays (per item): current_weight, target_value, activation
//! Config scalars: plank_constant, learning_rate, max_weight_adj_scale, limit_weight_scale
//!
//! Output array (7 f64s per item):
//!   [count, total_positive_activation, total_negative_activation,
//!    count_positive, count_negative,
//!    total_positive_adjusted_value, total_negative_adjusted_value]
//!
//! ## Bias accumulation layout
//!
//! Input arrays (per item): target_pre_activation, pre_activation, current_bias
//! Config scalars: plank_constant, learning_rate, max_bias_adj_scale, limit_bias_scale
//!
//! Output array (3 f64s per item):
//!   [count, total_bias, total_adjusted_bias]

#[cfg(target_family = "wasm")]
use wasm_bindgen::prelude::*;

use std::fmt;

/// The seven per-synapse weight-accumulation deltas, in the packed order
/// the batch entry points emit.
pub type WeightDeltas = (f64, f64, f64, f64, f64, f64, f64);

/// Why a checked batch-accumulation call was refused (Issue #930).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulateBatchError {
    /// A slice was shorter than the batch width. The legacy entry points
    /// answer an empty `Vec` for this shape; the checked ones name the slice.
    ShortSlice {
        /// The batch width the entry point walks.
        expected: usize,
        /// The length of the short slice.
        found: usize,
        /// Which slice is short — the entry point's parameter name.
        which: &'static str,
    },
    /// A non-finite input value at a lane. The legacy entry points silently
    /// contribute nothing for the lane; the checked ones name the lane and
    /// the field.
    NonFinite {
        /// The lane (0-based) whose value is not finite.
        lane: usize,
        /// Which input field is not finite.
        field: AccumulateField,
    },
    /// A computed value was not finite at a lane — the same silent skip,
    /// now named.
    NonFiniteComputed {
        /// The lane (0-based) whose computed value is not finite.
        lane: usize,
        /// Which computed field is not finite.
        field: AccumulateField,
    },
}

/// Which accumulation field a fault names (Issue #930).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulateField {
    /// The lane's current weight.
    CurrentWeight,
    /// The lane's target value.
    TargetValue,
    /// The lane's source activation.
    Activation,
    /// The lane's target pre-activation.
    TargetPreActivation,
    /// The lane's pre-activation.
    PreActivation,
    /// The lane's current bias.
    CurrentBias,
    /// The computed adjusted weight.
    ComputedWeight,
    /// The computed bias delta.
    BiasDelta,
    /// The computed target bias.
    TargetBias,
}

impl AccumulateField {
    /// A field produced by the accumulation itself, rather than read from
    /// the caller's slices.
    pub fn is_computed(self) -> bool {
        matches!(
            self,
            Self::ComputedWeight | Self::BiasDelta | Self::TargetBias
        )
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CurrentWeight => "current weight",
            Self::TargetValue => "target value",
            Self::Activation => "activation",
            Self::TargetPreActivation => "target pre-activation",
            Self::PreActivation => "pre-activation",
            Self::CurrentBias => "current bias",
            Self::ComputedWeight => "computed weight",
            Self::BiasDelta => "bias delta",
            Self::TargetBias => "target bias",
        }
    }
}

impl fmt::Display for AccumulateBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShortSlice {
                expected,
                found,
                which,
            } => write!(f, "{which} has {found} values, the batch needs {expected}"),
            Self::NonFinite { lane, field } => {
                write!(
                    f,
                    "lane {lane}: {field} is not finite",
                    field = field.name()
                )
            }
            Self::NonFiniteComputed { lane, field } => {
                write!(
                    f,
                    "lane {lane}: {field} is not finite",
                    field = field.name()
                )
            }
        }
    }
}

impl std::error::Error for AccumulateBatchError {}

/// Apply L1/L2 weight regularisation (weight decay).
///
/// Issue #1859/#1953: Mirrors the TypeScript `applyWeightRegularisation()`.
/// L2 shrinks weights proportionally: w *= (1 - lr * λ₂)
/// L1 applies soft-thresholding: w -= lr * λ₁ * sign(w), snapping to zero
/// if the penalty exceeds |w|.
#[inline(always)]
fn apply_weight_regularisation(
    weight: f64,
    learning_rate: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> f64 {
    let mut result = weight;

    // L2 regularisation (weight decay)
    if l2_weight_decay > 0.0 {
        result *= 1.0 - learning_rate * l2_weight_decay;
    }

    // L1 regularisation (sparsity via soft-thresholding)
    if l1_weight_decay > 0.0 && result != 0.0 {
        let l1_penalty = learning_rate * l1_weight_decay;
        if l1_penalty >= result.abs() {
            result = 0.0;
        } else {
            result -= l1_penalty * result.signum();
        }
    }

    result
}

/// Limit a weight within the configured bounds.
///
/// Mirrors the TypeScript `limitWeight()` function exactly.
/// Issue #1953: Now includes L1/L2 regularisation.
#[inline(always)]
fn limit_weight(
    target_weight: f64,
    current_weight: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> f64 {
    // Prevent exceedingly small weights.
    if target_weight.abs() < plank_constant {
        return apply_weight_regularisation(0.0, learning_rate, l1_weight_decay, l2_weight_decay);
    }

    if (target_weight - current_weight).abs() < plank_constant {
        return apply_weight_regularisation(
            current_weight,
            learning_rate,
            l1_weight_decay,
            l2_weight_decay,
        );
    }

    // Calculate and apply the difference with learning rate.
    let difference = learning_rate * (target_weight - current_weight);
    let mut limited_weight = current_weight + difference;

    // Clamp the adjustment based on the configured max scale.
    if difference.abs() > max_weight_adj_scale {
        limited_weight = current_weight
            + if difference > 0.0 {
                max_weight_adj_scale
            } else {
                -max_weight_adj_scale
            };
    }

    // Enforce the global weight scale limit.
    if limited_weight.abs() > limit_weight_scale {
        limited_weight = if limited_weight > 0.0 {
            limit_weight_scale
        } else {
            -limit_weight_scale
        };
    }

    apply_weight_regularisation(
        limited_weight,
        learning_rate,
        l1_weight_decay,
        l2_weight_decay,
    )
}

/// Apply L1/L2 bias regularisation (bias decay).
///
/// Issue #1859/#1953: Mirrors the TypeScript `applyBiasRegularisation()`.
/// L2 shrinks biases proportionally: b *= (1 - lr * λ₂)
/// L1 applies soft-thresholding: b -= lr * λ₁ * sign(b), snapping to zero
/// if the penalty exceeds |b|.
#[inline(always)]
fn apply_bias_regularisation(
    bias: f64,
    learning_rate: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> f64 {
    let mut result = bias;

    // L2 regularisation (bias decay)
    if l2_bias_decay > 0.0 {
        result *= 1.0 - learning_rate * l2_bias_decay;
    }

    // L1 regularisation (sparsity via soft-thresholding)
    if l1_bias_decay > 0.0 && result != 0.0 {
        let l1_penalty = learning_rate * l1_bias_decay;
        if l1_penalty >= result.abs() {
            result = 0.0;
        } else {
            result -= l1_penalty * result.signum();
        }
    }

    result
}

/// Limit a bias within the configured bounds.
///
/// Mirrors the TypeScript `limitBias()` function exactly.
/// Issue #1953: Now includes L1/L2 regularisation.
#[inline(always)]
fn limit_bias(
    target_bias: f64,
    current_bias: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> f64 {
    // Prevent exceedingly small biases.
    if target_bias.abs() < plank_constant {
        return apply_bias_regularisation(0.0, learning_rate, l1_bias_decay, l2_bias_decay);
    }

    if (target_bias - current_bias).abs() < 0.000_000_001 {
        return apply_bias_regularisation(
            current_bias,
            learning_rate,
            l1_bias_decay,
            l2_bias_decay,
        );
    }

    let difference = learning_rate * (target_bias - current_bias);
    let learnt_bias = current_bias + difference;
    let mut limited_bias = learnt_bias;

    if difference.abs() > max_bias_adj_scale {
        limited_bias =
            current_bias + max_bias_adj_scale * if difference > 0.0 { 1.0 } else { -1.0 };
    }

    if limited_bias.abs() >= limit_bias_scale {
        if limited_bias > 0.0 {
            if limited_bias > current_bias {
                limited_bias = current_bias.max(limit_bias_scale);
            }
        } else if limited_bias < current_bias {
            limited_bias = current_bias.min(-limit_bias_scale);
        }
    }

    apply_bias_regularisation(limited_bias, learning_rate, l1_bias_decay, l2_bias_decay)
}

/// Process a single weight accumulation item.
///
/// Returns the 7 delta values to add to the SynapseState fields. The legacy
/// pre-Issue #930 shape: a non-finite input or computed weight contributes
/// nothing, silently.
#[inline(always)]
pub(crate) fn accumulate_weight_single(
    current_weight: f64,
    target_value: f64,
    activation: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
) -> WeightDeltas {
    accumulate_weight_single_checked(
        current_weight,
        target_value,
        activation,
        plank_constant,
        learning_rate,
        max_weight_adj_scale,
        limit_weight_scale,
    )
    .unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
}

/// The Issue #930 checked form of [`accumulate_weight_single`].
///
/// Same maths, but a non-finite input or computed weight is a typed
/// [`AccumulateField`] naming which value failed instead of a silent
/// all-zero contribution.
#[inline(always)]
pub(crate) fn accumulate_weight_single_checked(
    current_weight: f64,
    target_value: f64,
    activation: f64,
    plank_constant: f64,
    _learning_rate: f64,
    _max_weight_adj_scale: f64,
    _limit_weight_scale: f64,
) -> Result<WeightDeltas, AccumulateField> {
    if !current_weight.is_finite() {
        return Err(AccumulateField::CurrentWeight);
    }
    if !target_value.is_finite() {
        return Err(AccumulateField::TargetValue);
    }
    if !activation.is_finite() {
        return Err(AccumulateField::Activation);
    }

    let sign = if activation > 0.0 {
        1.0
    } else if activation < 0.0 {
        -1.0
    } else {
        1.0
    };

    let tmp_activation = if activation.abs() < plank_constant {
        plank_constant * sign
    } else {
        activation
    };

    // Adjust the target value if it's too small.
    let tmp_value = if target_value.abs() > plank_constant {
        target_value
    } else {
        plank_constant
            * if target_value > 0.0 {
                1.0
            } else if target_value < 0.0 {
                -1.0
            } else {
                0.0
            }
    };

    let tmp_weight = tmp_value / tmp_activation;

    // Refuse a computed weight that is not finite.
    if !tmp_weight.is_finite() {
        return Err(AccumulateField::ComputedWeight);
    }

    // Issue #1653: Accumulate raw target weight; limit_weight applied in calculate_weight.

    // Track positive and negative activations separately
    let mut d_pos_act: f64 = 0.0;
    let mut d_neg_act: f64 = 0.0;
    let mut d_cnt_pos: f64 = 0.0;
    let mut d_cnt_neg: f64 = 0.0;
    let mut d_pos_adj: f64 = 0.0;
    let mut d_neg_adj: f64 = 0.0;

    if activation.abs() > plank_constant {
        if activation > 0.0 {
            d_pos_act = activation;
            d_pos_adj = tmp_weight * activation;
            d_cnt_pos = 1.0;
        } else if activation < 0.0 {
            d_neg_act = activation.abs();
            d_neg_adj = tmp_weight * activation;
            d_cnt_neg = 1.0;
        }
    }

    Ok((
        1.0, d_pos_act, d_neg_act, d_cnt_pos, d_cnt_neg, d_pos_adj, d_neg_adj,
    ))
}

/// Issue #1518 - Batch weight accumulation for 4 synapses.
///
/// Processes 4 synapses in a single WASM call, returning a packed f64 array
/// with 7 values per synapse (28 total). The caller unpacks these into the
/// corresponding SynapseState objects.
///
/// # Arguments
/// * `current_weights` - 4 current synapse weights
/// * `target_values` - 4 target values for weight calculation
/// * `activations` - 4 activation values from source neurons
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate for weight adjustment
/// * `max_weight_adj_scale` - Maximum weight adjustment scale
/// * `limit_weight_scale` - Global weight scale limit
///
/// # Returns
/// Float64Array with 28 values (7 per synapse):
///   [count, totalPositiveActivation, totalNegativeActivation,
///    countPositiveActivations, countNegativeActivations,
///    totalPositiveAdjustedValue, totalNegativeAdjustedValue] × 4
///
/// # Malformed input (Issue #658)
/// The three slices are walked with one index, so a caller that passes fewer
/// than 4 values in any of them would index out of range — and a panic on wasm
/// aborts the whole module instance. Such a call returns an empty `Vec` instead,
/// the sentinel a successful call (always 28 values) can never produce.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short slice is answered with an empty `Vec` sentinel and a non-finite value silently contributes nothing. Use `accumulate_weight_batch_4way_checked` for a typed refusal naming the lane or the slice."
)]
pub fn accumulate_weight_batch_4way(
    current_weights: &[f64],
    target_values: &[f64],
    activations: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
) -> Vec<f64> {
    if current_weights.len() < 4 || target_values.len() < 4 || activations.len() < 4 {
        return Vec::new();
    }

    let mut result = vec![0.0_f64; 28];

    for i in 0..4 {
        let (d_count, d_pos_act, d_neg_act, d_cnt_pos, d_cnt_neg, d_pos_adj, d_neg_adj) =
            accumulate_weight_single(
                current_weights[i],
                target_values[i],
                activations[i],
                plank_constant,
                learning_rate,
                max_weight_adj_scale,
                limit_weight_scale,
            );

        let base = i * 7;
        result[base] = d_count;
        result[base + 1] = d_pos_act;
        result[base + 2] = d_neg_act;
        result[base + 3] = d_cnt_pos;
        result[base + 4] = d_cnt_neg;
        result[base + 5] = d_pos_adj;
        result[base + 6] = d_neg_adj;
    }

    result
}

/// Store one lane's seven deltas at `lane * 7` in the packed result.
#[inline(always)]
fn store_weight_lane(result: &mut [f64], lane: usize, deltas: (f64, f64, f64, f64, f64, f64, f64)) {
    let base = lane * 7;
    result[base] = deltas.0;
    result[base + 1] = deltas.1;
    result[base + 2] = deltas.2;
    result[base + 3] = deltas.3;
    result[base + 4] = deltas.4;
    result[base + 5] = deltas.5;
    result[base + 6] = deltas.6;
}

/// The Issue #930 checked form of [`accumulate_weight_batch_4way`].
///
/// Same maths, but a short slice is a typed [`AccumulateBatchError::ShortSlice`]
/// naming the slice, and a non-finite input or computed weight at a lane is a
/// typed [`AccumulateBatchError::NonFinite`] / [`AccumulateBatchError::NonFiniteComputed`]
/// naming the lane instead of a silent zero contribution.
pub fn accumulate_weight_batch_4way_checked(
    current_weights: &[f64],
    target_values: &[f64],
    activations: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    for (which, len) in [
        ("current_weights", current_weights.len()),
        ("target_values", target_values.len()),
        ("activations", activations.len()),
    ] {
        if len < 4 {
            return Err(AccumulateBatchError::ShortSlice {
                expected: 4,
                found: len,
                which,
            });
        }
    }

    let mut result = vec![0.0_f64; 28];
    for lane in 0..4 {
        let deltas = accumulate_weight_single_checked(
            current_weights[lane],
            target_values[lane],
            activations[lane],
            plank_constant,
            learning_rate,
            max_weight_adj_scale,
            limit_weight_scale,
        )
        .map_err(|field| {
            if field.is_computed() {
                AccumulateBatchError::NonFiniteComputed { lane, field }
            } else {
                AccumulateBatchError::NonFinite { lane, field }
            }
        })?;
        store_weight_lane(&mut result, lane, deltas);
    }
    Ok(result)
}

/// Issue #1518 - Batch weight accumulation for 8 synapses.
///
/// Same as 4-way but processes 8 synapses. Returns 56 f64 values.
///
/// # Malformed input (Issue #658)
/// The three slices are walked with one index, so a caller that passes fewer
/// than 8 values in any of them would index out of range — and a panic on wasm
/// aborts the whole module instance. Such a call returns an empty `Vec` instead,
/// the sentinel a successful call (always 56 values) can never produce.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short slice is answered with an empty `Vec` sentinel and a non-finite value silently contributes nothing. Use `accumulate_weight_batch_8way_checked` for a typed refusal naming the lane or the slice."
)]
pub fn accumulate_weight_batch_8way(
    current_weights: &[f64],
    target_values: &[f64],
    activations: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
) -> Vec<f64> {
    if current_weights.len() < 8 || target_values.len() < 8 || activations.len() < 8 {
        return Vec::new();
    }

    let mut result = vec![0.0_f64; 56];

    for i in 0..8 {
        let (d_count, d_pos_act, d_neg_act, d_cnt_pos, d_cnt_neg, d_pos_adj, d_neg_adj) =
            accumulate_weight_single(
                current_weights[i],
                target_values[i],
                activations[i],
                plank_constant,
                learning_rate,
                max_weight_adj_scale,
                limit_weight_scale,
            );

        let base = i * 7;
        result[base] = d_count;
        result[base + 1] = d_pos_act;
        result[base + 2] = d_neg_act;
        result[base + 3] = d_cnt_pos;
        result[base + 4] = d_cnt_neg;
        result[base + 5] = d_pos_adj;
        result[base + 6] = d_neg_adj;
    }

    result
}

/// The Issue #930 checked form of [`accumulate_weight_batch_8way`].
///
/// Same maths, but a short slice is a typed [`AccumulateBatchError::ShortSlice`]
/// naming the slice, and a non-finite input or computed weight at a lane is a
/// typed [`AccumulateBatchError::NonFinite`] / [`AccumulateBatchError::NonFiniteComputed`]
/// naming the lane instead of a silent zero contribution.
pub fn accumulate_weight_batch_8way_checked(
    current_weights: &[f64],
    target_values: &[f64],
    activations: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    for (which, len) in [
        ("current_weights", current_weights.len()),
        ("target_values", target_values.len()),
        ("activations", activations.len()),
    ] {
        if len < 8 {
            return Err(AccumulateBatchError::ShortSlice {
                expected: 8,
                found: len,
                which,
            });
        }
    }

    let mut result = vec![0.0_f64; 56];
    for lane in 0..8 {
        let deltas = accumulate_weight_single_checked(
            current_weights[lane],
            target_values[lane],
            activations[lane],
            plank_constant,
            learning_rate,
            max_weight_adj_scale,
            limit_weight_scale,
        )
        .map_err(|field| {
            if field.is_computed() {
                AccumulateBatchError::NonFiniteComputed { lane, field }
            } else {
                AccumulateBatchError::NonFinite { lane, field }
            }
        })?;
        store_weight_lane(&mut result, lane, deltas);
    }
    Ok(result)
}

/// Process a single bias accumulation item.
///
/// Returns (count_delta, total_bias_delta, total_adjusted_bias_delta). The
/// legacy pre-Issue #930 shape: a non-finite input or computed bias
/// contributes nothing, silently.
#[inline(always)]
pub(crate) fn accumulate_bias_single(
    target_pre_activation: f64,
    pre_activation: f64,
    current_bias: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
) -> (f64, f64, f64) {
    accumulate_bias_single_checked(
        target_pre_activation,
        pre_activation,
        current_bias,
        plank_constant,
        learning_rate,
        max_bias_adj_scale,
        limit_bias_scale,
    )
    .unwrap_or((0.0, 0.0, 0.0))
}

/// The Issue #930 checked form of [`accumulate_bias_single`].
///
/// Same maths, but a non-finite input or computed bias is a typed
/// [`AccumulateField`] naming which value failed instead of a silent
/// all-zero contribution.
#[inline(always)]
pub(crate) fn accumulate_bias_single_checked(
    target_pre_activation: f64,
    pre_activation: f64,
    current_bias: f64,
    _plank_constant: f64,
    _learning_rate: f64,
    _max_bias_adj_scale: f64,
    _limit_bias_scale: f64,
) -> Result<(f64, f64, f64), AccumulateField> {
    if !target_pre_activation.is_finite() {
        return Err(AccumulateField::TargetPreActivation);
    }
    if !pre_activation.is_finite() {
        return Err(AccumulateField::PreActivation);
    }
    if !current_bias.is_finite() {
        return Err(AccumulateField::CurrentBias);
    }

    let bias_delta = target_pre_activation - pre_activation;
    if !bias_delta.is_finite() {
        return Err(AccumulateField::BiasDelta);
    }

    let target_bias = current_bias + bias_delta;
    if !target_bias.is_finite() {
        return Err(AccumulateField::TargetBias);
    }

    // Issue #1653: Accumulate raw target bias; limit_bias applied in calculate_bias.
    Ok((1.0, target_bias, target_bias))
}

/// Issue #1518 - Batch bias accumulation for 4 neurons.
///
/// Processes 4 neurons in a single WASM call, returning a packed f64 array
/// with 3 values per neuron (12 total). The caller unpacks these into the
/// corresponding NeuronState objects.
///
/// # Arguments
/// * `target_pre_activations` - 4 target pre-activation values
/// * `pre_activations` - 4 current pre-activation values
/// * `current_biases` - 4 current neuron biases
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate for bias adjustment
/// * `max_bias_adj_scale` - Maximum bias adjustment scale
/// * `limit_bias_scale` - Global bias scale limit
///
/// # Returns
/// Float64Array with 12 values (3 per neuron):
///   [count, totalBias, totalAdjustedBias] × 4
///
/// # Malformed input (Issue #658)
/// The three slices are walked with one index, so a caller that passes fewer
/// than 4 values in any of them would index out of range — and a panic on wasm
/// aborts the whole module instance. Such a call returns an empty `Vec` instead,
/// the sentinel a successful call (always 12 values) can never produce.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short slice is answered with an empty `Vec` sentinel and a non-finite value silently contributes nothing. Use `accumulate_bias_batch_4way_checked` for a typed refusal naming the lane or the slice."
)]
pub fn accumulate_bias_batch_4way(
    target_pre_activations: &[f64],
    pre_activations: &[f64],
    current_biases: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
) -> Vec<f64> {
    if target_pre_activations.len() < 4 || pre_activations.len() < 4 || current_biases.len() < 4 {
        return Vec::new();
    }

    let mut result = vec![0.0_f64; 12];

    for i in 0..4 {
        let (d_count, d_total_bias, d_adj_bias) = accumulate_bias_single(
            target_pre_activations[i],
            pre_activations[i],
            current_biases[i],
            plank_constant,
            learning_rate,
            max_bias_adj_scale,
            limit_bias_scale,
        );

        let base = i * 3;
        result[base] = d_count;
        result[base + 1] = d_total_bias;
        result[base + 2] = d_adj_bias;
    }

    result
}

/// Store one lane's three deltas at `lane * 3` in the packed result.
#[inline(always)]
fn store_bias_lane(result: &mut [f64], lane: usize, deltas: (f64, f64, f64)) {
    let base = lane * 3;
    result[base] = deltas.0;
    result[base + 1] = deltas.1;
    result[base + 2] = deltas.2;
}

/// The Issue #930 checked form of [`accumulate_bias_batch_4way`].
///
/// Same maths, but a short slice is a typed [`AccumulateBatchError::ShortSlice`]
/// naming the slice, and a non-finite input or computed bias at a lane is a
/// typed [`AccumulateBatchError::NonFinite`] / [`AccumulateBatchError::NonFiniteComputed`]
/// naming the lane instead of a silent zero contribution.
pub fn accumulate_bias_batch_4way_checked(
    target_pre_activations: &[f64],
    pre_activations: &[f64],
    current_biases: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    for (which, len) in [
        ("target_pre_activations", target_pre_activations.len()),
        ("pre_activations", pre_activations.len()),
        ("current_biases", current_biases.len()),
    ] {
        if len < 4 {
            return Err(AccumulateBatchError::ShortSlice {
                expected: 4,
                found: len,
                which,
            });
        }
    }

    let mut result = vec![0.0_f64; 12];
    for lane in 0..4 {
        let deltas = accumulate_bias_single_checked(
            target_pre_activations[lane],
            pre_activations[lane],
            current_biases[lane],
            plank_constant,
            learning_rate,
            max_bias_adj_scale,
            limit_bias_scale,
        )
        .map_err(|field| {
            if field.is_computed() {
                AccumulateBatchError::NonFiniteComputed { lane, field }
            } else {
                AccumulateBatchError::NonFinite { lane, field }
            }
        })?;
        store_bias_lane(&mut result, lane, deltas);
    }
    Ok(result)
}

/// Issue #1518 - Batch bias accumulation for 8 neurons.
///
/// Same as 4-way but processes 8 neurons. Returns 24 f64 values.
///
/// # Malformed input (Issue #658)
/// The three slices are walked with one index, so a caller that passes fewer
/// than 8 values in any of them would index out of range — and a panic on wasm
/// aborts the whole module instance. Such a call returns an empty `Vec` instead,
/// the sentinel a successful call (always 24 values) can never produce.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short slice is answered with an empty `Vec` sentinel and a non-finite value silently contributes nothing. Use `accumulate_bias_batch_8way_checked` for a typed refusal naming the lane or the slice."
)]
pub fn accumulate_bias_batch_8way(
    target_pre_activations: &[f64],
    pre_activations: &[f64],
    current_biases: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
) -> Vec<f64> {
    if target_pre_activations.len() < 8 || pre_activations.len() < 8 || current_biases.len() < 8 {
        return Vec::new();
    }

    let mut result = vec![0.0_f64; 24];

    for i in 0..8 {
        let (d_count, d_total_bias, d_adj_bias) = accumulate_bias_single(
            target_pre_activations[i],
            pre_activations[i],
            current_biases[i],
            plank_constant,
            learning_rate,
            max_bias_adj_scale,
            limit_bias_scale,
        );

        let base = i * 3;
        result[base] = d_count;
        result[base + 1] = d_total_bias;
        result[base + 2] = d_adj_bias;
    }

    result
}

/// Issue #1518 - Calculate the finalised weight after accumulation.
///
/// Mirrors the TypeScript `calculateWeight()` function. Performs the
/// weighted averaging with positive/negative tracking and generation-based
/// inertia.
///
/// # Arguments
/// * `count` - Total accumulation count
/// * `total_positive_activation` - Sum of positive activations
/// * `total_negative_activation` - Sum of |negative activations|
/// * `count_positive` - Number of positive activations
/// * `count_negative` - Number of negative activations
/// * `total_positive_adjusted_value` - Sum of limited weight × positive activation
/// * `total_negative_adjusted_value` - Sum of limited weight × negative activation
/// * `current_weight` - The synapse's current weight
/// * `generations` - Config generations value
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate
/// * `max_weight_adj_scale` - Maximum weight adjustment scale
/// * `limit_weight_scale` - Global weight scale limit
/// * `l1_weight_decay` - L1 regularisation strength (Issue #1953)
/// * `l2_weight_decay` - L2 regularisation strength (Issue #1953)
///
/// # Returns
/// The calculated average weight
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn calculate_weight(
    count: f64,
    total_positive_activation: f64,
    total_negative_activation: f64,
    count_positive: f64,
    count_negative: f64,
    total_positive_adjusted_value: f64,
    total_negative_adjusted_value: f64,
    current_weight: f64,
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> f64 {
    if count <= 0.0 {
        return current_weight;
    }

    // Ensure there is meaningful data to adjust the weights.
    if total_positive_activation <= plank_constant && total_negative_activation <= plank_constant {
        return current_weight;
    }

    // Compute adjusted weights for positive and negative contributions.
    let positive_weight = if total_positive_activation > plank_constant {
        total_positive_adjusted_value / total_positive_activation
    } else {
        0.0
    };

    let negative_weight = if total_negative_activation > plank_constant {
        total_negative_adjusted_value / (total_negative_activation * -1.0)
    } else {
        0.0
    };

    // Blend these weights based on their relative counts.
    let total_activation_count = count_positive + count_negative;

    if total_activation_count <= 0.0 {
        return current_weight;
    }

    // Incorporate the effect of previous adjustments and generational weight.
    let synapse_average_weight_total =
        positive_weight * count_positive + negative_weight * count_negative;

    // Issue #1436: Cap effective generations
    let raw_generations = generations + count - total_activation_count;
    let capped_generations = raw_generations.min(total_activation_count * 2.0);
    let total_generational_weight = current_weight * capped_generations;

    // Blend adjusted and generational weights.
    let average_weight = (synapse_average_weight_total + total_generational_weight)
        / (total_activation_count + capped_generations);

    limit_weight(
        average_weight,
        current_weight,
        plank_constant,
        learning_rate,
        max_weight_adj_scale,
        limit_weight_scale,
        l1_weight_decay,
        l2_weight_decay,
    )
}

/// Issue #1518 - Calculate the finalised bias after accumulation.
///
/// Mirrors the TypeScript `calculateBias()` function.
///
/// # Arguments
/// * `count` - Total accumulation count
/// * `total_adjusted_bias` - Sum of limited biases
/// * `current_bias` - The neuron's current bias
/// * `no_change` - Whether the neuron has flagged no change
/// * `generations` - Config generations value
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate
/// * `max_bias_adj_scale` - Maximum bias adjustment scale
/// * `limit_bias_scale` - Global bias scale limit
/// * `l1_bias_decay` - L1 regularisation strength (Issue #1953)
/// * `l2_bias_decay` - L2 regularisation strength (Issue #1953)
///
/// # Returns
/// The calculated bias
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn calculate_bias(
    count: f64,
    total_adjusted_bias: f64,
    current_bias: f64,
    no_change: bool,
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> f64 {
    if no_change || count <= 0.0 {
        return current_bias;
    }

    // Issue #1436: Cap effective generations
    let effective_generations = generations.min(count * 2.0);
    let total_bias = total_adjusted_bias + (current_bias * effective_generations);
    let samples = count + effective_generations;

    let adjusted_bias = total_bias / samples;

    limit_bias(
        adjusted_bias,
        current_bias,
        plank_constant,
        learning_rate,
        max_bias_adj_scale,
        limit_bias_scale,
        l1_bias_decay,
        l2_bias_decay,
    )
}

/// Issue #1960 - Batch calculate_weight for 4 synapses in a single WASM call.
///
/// Amortises boundary crossing overhead by processing 4 weight calculations
/// at once. Each synapse provides 8 state values (count through currentWeight)
/// packed into a single Float64Array, plus shared config scalars.
///
/// # Arguments
/// * `packed_state` — 32 f64 values (8 per synapse × 4): for each synapse,
///   `[count, totalPosAct, totalNegAct, countPos, countNeg, totalPosAdj, totalNegAdj, currentWeight]`
/// * `generations` - Config generations value
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate
/// * `max_weight_adj_scale` - Maximum weight adjustment scale
/// * `limit_weight_scale` - Global weight scale limit
/// * `l1_weight_decay` - L1 regularisation strength
/// * `l2_weight_decay` - L2 regularisation strength
///
/// # Returns
/// Float64Array with 4 calculated weights
///
/// # Malformed input (Issue #658)
/// The 8-value stride is walked four times, so a `packed_state` shorter than 32
/// values would index out of range — and a panic on wasm aborts the whole module
/// instance. Such a call returns an empty `Vec` instead, the sentinel a
/// successful call (always 4 weights) can never produce.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short packed_state is answered with an empty `Vec` sentinel. Use `calculate_weight_batch_4way_checked` for a typed refusal naming the short slice."
)]
pub fn calculate_weight_batch_4way(
    packed_state: &[f64],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> Vec<f64> {
    if packed_state.len() < 32 {
        return Vec::new();
    }

    calculate_weight_batch_4way_impl(
        packed_state,
        generations,
        plank_constant,
        learning_rate,
        max_weight_adj_scale,
        limit_weight_scale,
        l1_weight_decay,
        l2_weight_decay,
    )
}

/// The Issue #930 checked form of [`calculate_weight_batch_4way`].
///
/// Same maths, but a `packed_state` shorter than 32 values is a typed
/// [`AccumulateBatchError::ShortSlice`] naming the slice instead of an empty
/// `Vec` sentinel.
pub fn calculate_weight_batch_4way_checked(
    packed_state: &[f64],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    if packed_state.len() < 32 {
        return Err(AccumulateBatchError::ShortSlice {
            expected: 32,
            found: packed_state.len(),
            which: "packed_state",
        });
    }
    Ok(calculate_weight_batch_4way_impl(
        packed_state,
        generations,
        plank_constant,
        learning_rate,
        max_weight_adj_scale,
        limit_weight_scale,
        l1_weight_decay,
        l2_weight_decay,
    ))
}

/// The shared 4-way weight calculation; the length guard above is the
/// callers' own.
fn calculate_weight_batch_4way_impl(
    packed_state: &[f64],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_weight_adj_scale: f64,
    limit_weight_scale: f64,
    l1_weight_decay: f64,
    l2_weight_decay: f64,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; 4];

    for i in 0..4 {
        let base = i * 8;
        result[i] = calculate_weight(
            packed_state[base],     // count
            packed_state[base + 1], // total_positive_activation
            packed_state[base + 2], // total_negative_activation
            packed_state[base + 3], // count_positive
            packed_state[base + 4], // count_negative
            packed_state[base + 5], // total_positive_adjusted_value
            packed_state[base + 6], // total_negative_adjusted_value
            packed_state[base + 7], // current_weight
            generations,
            plank_constant,
            learning_rate,
            max_weight_adj_scale,
            limit_weight_scale,
            l1_weight_decay,
            l2_weight_decay,
        );
    }

    result
}

/// The Issue #930 checked form of [`accumulate_bias_batch_8way`].
///
/// Same maths, but a short slice is a typed [`AccumulateBatchError::ShortSlice`]
/// naming the slice, and a non-finite input or computed bias at a lane is a
/// typed [`AccumulateBatchError::NonFinite`] / [`AccumulateBatchError::NonFiniteComputed`]
/// naming the lane instead of a silent zero contribution.
pub fn accumulate_bias_batch_8way_checked(
    target_pre_activations: &[f64],
    pre_activations: &[f64],
    current_biases: &[f64],
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    for (which, len) in [
        ("target_pre_activations", target_pre_activations.len()),
        ("pre_activations", pre_activations.len()),
        ("current_biases", current_biases.len()),
    ] {
        if len < 8 {
            return Err(AccumulateBatchError::ShortSlice {
                expected: 8,
                found: len,
                which,
            });
        }
    }

    let mut result = vec![0.0_f64; 24];
    for lane in 0..8 {
        let deltas = accumulate_bias_single_checked(
            target_pre_activations[lane],
            pre_activations[lane],
            current_biases[lane],
            plank_constant,
            learning_rate,
            max_bias_adj_scale,
            limit_bias_scale,
        )
        .map_err(|field| {
            if field.is_computed() {
                AccumulateBatchError::NonFiniteComputed { lane, field }
            } else {
                AccumulateBatchError::NonFinite { lane, field }
            }
        })?;
        store_bias_lane(&mut result, lane, deltas);
    }
    Ok(result)
}

/// Issue #1960 - Batch calculate_bias for 4 neurons in a single WASM call.
///
/// Amortises boundary crossing overhead by processing 4 bias calculations
/// at once. Each neuron provides 4 state values packed into a single
/// Float64Array, plus shared config scalars. The noChange flags are passed
/// as a separate Uint8Array (0 = false, nonzero = true).
///
/// # Arguments
/// * `packed_state` - 12 f64 values: 3 per neuron ×4
///   Per neuron: [count, totalAdjustedBias, currentBias]
/// * `no_change_flags` - 4 u8 values: 0 = false, nonzero = true
/// * `generations` - Config generations value
/// * `plank_constant` - Minimum unit threshold
/// * `learning_rate` - Learning rate
/// * `max_bias_adj_scale` - Maximum bias adjustment scale
/// * `limit_bias_scale` - Global bias scale limit
/// * `l1_bias_decay` - L1 regularisation strength
/// * `l2_bias_decay` - L2 regularisation strength
///
/// # Returns
/// Float64Array with 4 calculated biases
///
/// # Malformed input (Issue #658)
/// The 3-value stride is walked four times, so a `packed_state` shorter than 12
/// values would index out of range — and a panic on wasm aborts the whole module
/// instance. Such a call returns an empty `Vec` instead, the sentinel a
/// successful call (always 4 biases) can never produce. `no_change_flags` is
/// already read defensively and a short one keeps defaulting to `false`.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[deprecated(
    since = "0.35.0",
    note = "Issue #930: a short packed_state is answered with an empty `Vec` sentinel. Use `calculate_bias_batch_4way_checked` for a typed refusal naming the short slice."
)]
pub fn calculate_bias_batch_4way(
    packed_state: &[f64],
    no_change_flags: &[u8],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> Vec<f64> {
    if packed_state.len() < 12 {
        return Vec::new();
    }

    calculate_bias_batch_4way_impl(
        packed_state,
        no_change_flags,
        generations,
        plank_constant,
        learning_rate,
        max_bias_adj_scale,
        limit_bias_scale,
        l1_bias_decay,
        l2_bias_decay,
    )
}

/// The Issue #930 checked form of [`calculate_bias_batch_4way`].
///
/// Same maths, but a `packed_state` shorter than 12 values is a typed
/// [`AccumulateBatchError::ShortSlice`] naming the slice instead of an empty
/// `Vec` sentinel. `no_change_flags` is read defensively, as in the legacy
/// entry point.
pub fn calculate_bias_batch_4way_checked(
    packed_state: &[f64],
    no_change_flags: &[u8],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> Result<Vec<f64>, AccumulateBatchError> {
    if packed_state.len() < 12 {
        return Err(AccumulateBatchError::ShortSlice {
            expected: 12,
            found: packed_state.len(),
            which: "packed_state",
        });
    }
    Ok(calculate_bias_batch_4way_impl(
        packed_state,
        no_change_flags,
        generations,
        plank_constant,
        learning_rate,
        max_bias_adj_scale,
        limit_bias_scale,
        l1_bias_decay,
        l2_bias_decay,
    ))
}

/// The shared 4-way bias calculation; the length guard above is the
/// callers' own.
fn calculate_bias_batch_4way_impl(
    packed_state: &[f64],
    no_change_flags: &[u8],
    generations: f64,
    plank_constant: f64,
    learning_rate: f64,
    max_bias_adj_scale: f64,
    limit_bias_scale: f64,
    l1_bias_decay: f64,
    l2_bias_decay: f64,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; 4];

    for i in 0..4 {
        let base = i * 3;
        let no_change = no_change_flags.get(i).copied().unwrap_or(0) != 0;
        result[i] = calculate_bias(
            packed_state[base],     // count
            packed_state[base + 1], // total_adjusted_bias
            packed_state[base + 2], // current_bias
            no_change,
            generations,
            plank_constant,
            learning_rate,
            max_bias_adj_scale,
            limit_bias_scale,
            l1_bias_decay,
            l2_bias_decay,
        );
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_limit_weight_basic() {
        // Weight below plank constant should return 0
        let result = limit_weight(1e-8, 0.0, 1e-7, 1.0, 1.0, 100000.0, 0.0, 0.0);
        assert_eq!(result, 0.0);

        // Small difference should return current weight
        let result = limit_weight(1.0, 1.0 + 1e-8, 1e-7, 1.0, 1.0, 100000.0, 0.0, 0.0);
        assert_eq!(result, 1.0 + 1e-8);
    }

    #[test]
    fn test_limit_weight_clamping() {
        // target 200000, current 0, learning_rate 1.0 ⇒ difference = 200000.
        // |difference| > max_weight_adj_scale (1.0), so the adjustment clamp
        // fires first: current + max_weight_adj_scale = 0.0 + 1.0 = 1.0.
        // That is well inside limit_weight_scale (100000), and both decays are
        // zero, so the exact result is 1.0.
        let result = limit_weight(200000.0, 0.0, 1e-7, 1.0, 1.0, 100000.0, 0.0, 0.0);
        assert_eq!(result, 1.0);

        // The negative direction clamps symmetrically: current − 1.0 = -1.0.
        let result = limit_weight(-200000.0, 0.0, 1e-7, 1.0, 1.0, 100000.0, 0.0, 0.0);
        assert_eq!(result, -1.0);

        // With the adjustment clamp wide open (max_weight_adj_scale above the
        // difference) the *global* scale limit is what bites: 100000.
        let result = limit_weight(200000.0, 0.0, 1e-7, 1.0, 1e9, 100000.0, 0.0, 0.0);
        assert_eq!(result, 100000.0);
    }

    #[test]
    fn test_limit_bias_basic() {
        // Bias below plank constant should return 0
        let result = limit_bias(1e-8, 0.0, 1e-7, 1.0, 1.0, 10000.0, 0.0, 0.0);
        assert_eq!(result, 0.0);
    }

    #[test]
    fn test_weight_l2_regularisation() {
        // Issue #1953: L2 decay should shrink weight proportionally
        let result = limit_weight(5.0, 5.0 + 1e-8, 1e-7, 0.1, 1.0, 100000.0, 0.0, 0.01);
        // L2: result *= (1 - 0.1 * 0.01) = 0.999, so ~4.995
        assert!(result < 5.0);
        assert!(result > 4.99);
    }

    #[test]
    fn test_weight_l1_regularisation() {
        // Issue #1953: L1 decay should apply soft-thresholding
        let result = limit_weight(0.5, 0.5 + 1e-8, 1e-7, 0.1, 1.0, 100000.0, 0.1, 0.0);
        // L1: result -= 0.1 * 0.1 * sign(0.5) = 0.5 - 0.01 = 0.49
        assert!(result < 0.5);
        assert!(result > 0.48);
    }

    #[test]
    fn test_bias_l2_regularisation() {
        // Issue #1953: L2 decay should shrink bias proportionally
        let result = limit_bias(5.0, 5.0 + 1e-8, 1e-7, 0.1, 1.0, 10000.0, 0.0, 0.01);
        assert!(result < 5.0);
        assert!(result > 4.99);
    }

    #[test]
    fn test_bias_l1_regularisation() {
        // Issue #1953: L1 decay should apply soft-thresholding
        let result = limit_bias(0.5, 0.5 + 1e-8, 1e-7, 0.1, 1.0, 10000.0, 0.1, 0.0);
        assert!(result < 0.5);
        assert!(result > 0.48);
    }

    #[test]
    fn test_accumulate_weight_single_positive() {
        let (count, pos_act, neg_act, cnt_pos, cnt_neg, _pos_adj, _neg_adj) =
            accumulate_weight_single(0.5, 2.0, 1.0, 1e-7, 1.0, 1.0, 100000.0);

        assert_eq!(count, 1.0);
        assert_eq!(pos_act, 1.0);
        assert_eq!(neg_act, 0.0);
        assert_eq!(cnt_pos, 1.0);
        assert_eq!(cnt_neg, 0.0);
    }

    #[test]
    fn test_accumulate_weight_single_negative() {
        let (count, pos_act, neg_act, cnt_pos, cnt_neg, _pos_adj, _neg_adj) =
            accumulate_weight_single(0.5, -1.0, -0.5, 1e-7, 1.0, 1.0, 100000.0);

        assert_eq!(count, 1.0);
        assert_eq!(pos_act, 0.0);
        assert_eq!(neg_act, 0.5);
        assert_eq!(cnt_pos, 0.0);
        assert_eq!(cnt_neg, 1.0);
    }

    #[test]
    fn test_accumulate_weight_single_non_finite_skipped() {
        let (count, _, _, _, _, _, _) =
            accumulate_weight_single(f64::NAN, 2.0, 1.0, 1e-7, 1.0, 1.0, 100000.0);
        assert_eq!(count, 0.0);

        let (count, _, _, _, _, _, _) =
            accumulate_weight_single(0.5, f64::INFINITY, 1.0, 1e-7, 1.0, 1.0, 100000.0);
        assert_eq!(count, 0.0);

        let (count, _, _, _, _, _, _) =
            accumulate_weight_single(0.5, 2.0, f64::NEG_INFINITY, 1e-7, 1.0, 1.0, 100000.0);
        assert_eq!(count, 0.0);
    }

    #[test]
    fn test_accumulate_bias_single_basic() {
        // target_pre=2.0, pre=1.0, bias=0.5 => delta=1.0, target_bias=1.5
        let (count, total_bias, _adj_bias) =
            accumulate_bias_single(2.0, 1.0, 0.5, 1e-7, 1.0, 1.0, 10000.0);

        assert_eq!(count, 1.0);
        assert_eq!(total_bias, 1.5);
    }

    #[test]
    fn test_accumulate_bias_single_non_finite_skipped() {
        let (count, _, _) = accumulate_bias_single(f64::NAN, 1.0, 0.5, 1e-7, 1.0, 1.0, 10000.0);
        assert_eq!(count, 0.0);
    }
}
