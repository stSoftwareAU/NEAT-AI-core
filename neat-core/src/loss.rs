//! Loss function implementations for neural network batch scoring.
//!
//! This module provides fused activate + loss calculation functions that process
//! batches of records in a single WASM call. These are optimised for scoring performance
//! by minimising JS/WASM boundary crossings.
//!
//! Issue #118x, #1202, #1209 - Batch scoring optimisations.

use crate::batch_scoring::{
    SCORING_LANES, inline_squash, load_record, neuron_activation_scalar, run_interleaved_forward,
};
use crate::network::CompiledNetwork;
use crate::range::{apply_get_range, apply_limit_range, apply_limit_range_bounds};
use crate::simd::weighted_sum_simd_4records_unchecked;
use crate::squash::SquashType;
use crate::squash_simd::squash_x4;
use crate::training_bin_stream::{for_each_read_chunk_with_mode, training_read_tuning_from_env};
use crate::training_data::find_bin_files;
use std::path::{Path, PathBuf};

#[cfg(target_family = "wasm")]
use wasm_bindgen::prelude::*;

/// How a packed `[inputs…, targets…]` buffer is carved into records.
///
/// Issue #444 — the single home of the packed-record layout rule.
struct PackedLayout {
    /// Stride between successive records: `input_size + num_outputs`.
    values_per_record: usize,
    /// Whole records the buffer holds; a trailing partial record is ignored.
    num_records: usize,
}

/// Carve a packed buffer into records, or `None` when it holds no whole record
/// (a zero-width record, or fewer values than one full record needs).
fn packed_layout(
    records_len: usize,
    input_size: usize,
    num_outputs: usize,
) -> Option<PackedLayout> {
    let values_per_record = input_size + num_outputs;
    if values_per_record == 0 {
        return None;
    }
    let num_records = records_len / values_per_record;
    if num_records == 0 {
        return None;
    }
    Some(PackedLayout {
        values_per_record,
        num_records,
    })
}

/// The packed-record bundle every batch scan is driven by: the buffer, how it
/// carves into records, and whether the network may keep state between them.
///
/// The five values travel together — a scan needs all of them or none — so they
/// are named once here rather than repeated as a positional list at every entry
/// point. The `#[cfg_attr(wasm_bindgen)]` exports keep their flat signatures,
/// which are a JS/WASM calling-convention constraint; each builds one config and
/// hands that to the shared scan.
///
/// Issue #671 — one bundle for the internal plumbing between the batch entry
/// points and [`packed_record_scan`].
#[derive(Clone, Copy)]
struct RecordScanConfig<'a> {
    /// Packed `[inputs…, targets…]` records, laid end to end.
    records: &'a [f32],
    /// Input floats at the head of each record.
    input_size: usize,
    /// Target floats following each record's inputs; also the network's output width.
    num_outputs: usize,
    /// When true the per-record `reset_state()` is skipped, which v4+
    /// forward-only creatures allow.
    forward_only: bool,
}

impl<'a> RecordScanConfig<'a> {
    fn new(records: &'a [f32], input_size: usize, num_outputs: usize, forward_only: bool) -> Self {
        Self {
            records,
            input_size,
            num_outputs,
            forward_only,
        }
    }

    /// Carve this config's buffer into records, or `None` when it holds no
    /// whole record.
    fn layout(&self) -> Option<PackedLayout> {
        packed_layout(self.records.len(), self.input_size, self.num_outputs)
    }
}

/// Drive a packed `[inputs…, targets…]` buffer record by record, returning the
/// sum of `reduce(targets, outputs)` over every whole record. Returns `0.0`
/// when the buffer holds no whole records.
///
/// `reduce` receives the record's target slice and the network's output slice,
/// both `num_outputs` long. Any per-record averaging belongs inside `reduce` —
/// MSLE and hinge deliberately do not average.
///
/// When `forward_only` is false the network's hidden state is cleared before
/// each record, preserving stateless (`feedbackLoop = false`) semantics; when
/// it is true the reset is skipped, which v4+ forward-only creatures allow.
///
/// Four or more forward-only records run the record-interleaved SIMD kernel
/// ([`interleaved_error_sum`]); fewer, or a network that may read stale state,
/// activate one record at a time.
///
/// Issue #444 — the single home of the per-record scan, and of that dispatch, so
/// every loss scores at the same speed.
fn packed_record_scan(
    network: &mut CompiledNetwork,
    config: RecordScanConfig<'_>,
    reduce: impl Fn(&[f32], &[f32]) -> f64,
) -> f64 {
    let Some(layout) = config.layout() else {
        return 0.0;
    };
    let RecordScanConfig {
        records,
        input_size,
        num_outputs,
        forward_only,
    } = config;

    if forward_only && layout.num_records >= 4 {
        return interleaved_error_sum::<MSE_TILE_LANES>(network, config, &layout, reduce);
    }

    // Reuse a small output buffer to avoid per-record allocation.
    let mut outputs: Vec<f32> = vec![0.0; num_outputs];
    let mut sum_error: f64 = 0.0;

    for record_idx in 0..layout.num_records {
        if !forward_only {
            // Ensure stateless behaviour for networks that may read stale activations.
            network.reset_state();
        }

        let base = record_idx * layout.values_per_record;
        let input_end = base + input_size;
        let target_start = input_end;
        // Activate into the reusable output buffer.
        network.activate_into(&records[base..input_end], &mut outputs[..]);

        sum_error += reduce(
            &records[target_start..target_start + num_outputs],
            &outputs[..],
        );
    }

    sum_error
}

/// [`packed_record_scan`] for loss modules outside this file, such as
/// [`crate::weighted_mse`], so every loss shares one per-record scan.
pub(crate) fn scan_packed_records(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
    reduce: impl Fn(&[f32], &[f32]) -> f64,
) -> f64 {
    packed_record_scan(
        network,
        RecordScanConfig::new(records, input_size, num_outputs, forward_only),
        reduce,
    )
}

/// Per-record MSE: the mean over a record's outputs of `(target - output)^2`.
///
/// Accumulates in `f64` from the `f32` inputs, then scales by `1/outputs.len()`
/// — the reduction every scalar MSE path in this module applies, exported so
/// consumers holding activations already (e.g. a backpropagation trace pass
/// that cannot use a fused batch path) reduce them the same way.
///
/// Pairs are taken in order; when the slices differ in length the shorter one
/// ends the pairing, but the divisor is always `outputs.len()`.
///
/// Returns `0.0` when `outputs` is empty — there is nothing to average over.
///
/// Issue #538 — the single home of the per-record squared-error reduction.
pub fn mse_record(targets: &[f32], outputs: &[f32]) -> f64 {
    if outputs.is_empty() {
        return 0.0;
    }
    let inv_outputs = 1.0 / (outputs.len() as f64);
    let mut sq_sum: f64 = 0.0;
    for (t, o) in targets.iter().zip(outputs.iter()) {
        let diff = (*t - *o) as f64;
        sq_sum += diff * diff;
    }
    sq_sum * inv_outputs
}

/// The smallest value the logarithmic and relative losses take a logarithm of,
/// or divide by.
const LOSS_EPSILON: f64 = 1e-15;

/// `value`, or `floor` when it is below it. NaN stays NaN, where `f64::max`
/// would quietly answer `floor` and score a damaged record as a good one.
fn at_least(value: f64, floor: f64) -> f64 {
    if value < floor { floor } else { value }
}

/// Sum of `loss(target, output)` over a record's outputs, in output order.
fn sum_over_outputs(targets: &[f32], outputs: &[f32], loss: impl Fn(f64, f64) -> f64) -> f64 {
    let mut sum: f64 = 0.0;
    for (t, o) in targets.iter().zip(outputs.iter()) {
        sum += loss(f64::from(*t), f64::from(*o));
    }
    sum
}

/// `sum` times one over the number of outputs, and `0.0` when there are none.
fn mean_over_outputs(sum: f64, outputs: &[f32]) -> f64 {
    if outputs.is_empty() {
        return 0.0;
    }
    sum * (1.0 / (outputs.len() as f64))
}

/// Per-record MAE: the mean over a record's outputs of `|target - output|`.
///
/// Pairs and divides as [`mse_record`] does.
pub fn mae_record(targets: &[f32], outputs: &[f32]) -> f64 {
    let mut sum: f64 = 0.0;
    for (t, o) in targets.iter().zip(outputs.iter()) {
        sum += f64::from(*t - *o).abs();
    }
    mean_over_outputs(sum, outputs)
}

/// Per-record MAPE: the mean over a record's outputs of
/// `|(output - target) / max(target, 1e-15)|`.
///
/// Only the divisor is floored, so an output that equals its target costs
/// nothing, a target of zero included.
pub fn mape_record(targets: &[f32], outputs: &[f32]) -> f64 {
    let sum = sum_over_outputs(targets, outputs, |t, o| {
        ((o - t) / at_least(t, LOSS_EPSILON)).abs()
    });
    mean_over_outputs(sum, outputs)
}

/// Per-record MSLE: the sum over a record's outputs of
/// `ln(max(target, 1e-15)) - ln(max(output, 1e-15))`.
///
/// It is neither squared nor averaged over the outputs, and so can be negative:
/// that is the loss NEAT-AI has always given this name.
pub fn msle_record(targets: &[f32], outputs: &[f32]) -> f64 {
    sum_over_outputs(targets, outputs, |t, o| {
        at_least(t, LOSS_EPSILON).ln() - at_least(o, LOSS_EPSILON).ln()
    })
}

/// Per-record hinge loss: the sum over a record's outputs of
/// `max(0, 1 - target * output)`, not averaged.
pub fn hinge_record(targets: &[f32], outputs: &[f32]) -> f64 {
    sum_over_outputs(targets, outputs, |t, o| at_least(1.0 - t * o, 0.0))
}

/// Per-record cross entropy: the mean over a record's outputs of
/// `-(t * ln(o) + (1 - t) * ln(1 - o))`, with `o` kept in
/// `[1e-15, 1 - 1e-15]` so neither logarithm is of zero.
pub fn cross_entropy_record(targets: &[f32], outputs: &[f32]) -> f64 {
    let sum = sum_over_outputs(targets, outputs, |t, o| {
        let o = o.clamp(LOSS_EPSILON, 1.0 - LOSS_EPSILON);
        -(t * o.ln() + (1.0 - t) * (1.0 - o).ln())
    });
    mean_over_outputs(sum, outputs)
}

/// Fused activate + MSE (Mean Squared Error) calculation for batch scoring.
///
/// This is a scoring fast-path designed to minimise JS/WASM boundary crossings:
/// - Each record is laid out as: [inputs..., targets...]
/// - `input_size` must match the number of input floats in each record.
/// - `num_outputs` must match the number of target/output floats in each record.
///
/// Returns the **sum** of per-record MSE values (not averaged over records).
///
/// When `forward_only=true`, we skip clearing `network.activations` between records
/// because v4+ forward-only creatures guarantee there are no recurrent/back edges.
/// When `forward_only=false`, we must call `reset_state()` each record to preserve
/// stateless semantics (`feedbackLoop=false`) and avoid state leakage.
///
/// Issue #118x - Fuse activate + MSE for scoring performance.
/// Issue #1202 - Use 4-record SIMD batching for forward-only networks.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn mse_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    // Issue #538 — the per-record reduction lives in `mse_record`.
    packed_record_scan(network, config, mse_record)
}

/// Record tile width for the fused-loss record-interleaved forward pass
/// (Issue #530).
///
/// The interleaved kernel re-streams the network's entire synapse array once per
/// tile, so per-record synapse traffic is `synapse_bytes / MSE_TILE_LANES`.
/// Widening the tile from the original 8 divides that traffic by
/// `MSE_TILE_LANES / 8`, at the cost of a proportionally larger `mse_inter`
/// scratch buffer: `num_neurons * MSE_TILE_LANES * 4` bytes **per network**,
/// and directory scoring holds one compiled network per worker. On the
/// production creature (~4,127 neurons) that is ~132 KB at 8 lanes and ~528 KB
/// at 32 — budget it against the scorer's worker-count RAM ceiling before
/// raising it further.
///
/// Must be a non-zero multiple of 8 and at most
/// [`crate::simd::MAX_INTERLEAVED_LANES`]; both are checked at compile time by
/// the gather kernel. Every tile width produces **bit-identical** results (see
/// `interleaved_mse_parity`), so this constant is a pure
/// memory-traffic/footprint trade-off.
pub const MSE_TILE_LANES: usize = 32;

/// Transpose `R` records' inputs into the interleaved buffer and reduce their
/// errors after the forward pass — the body shared by every tile tier.
///
/// Walks **input-major**: for each input neuron the `R` lanes are written to
/// consecutive `inter` slots, so the scratch buffer is filled by a single linear
/// sweep whatever `R` is. (Lane-major would revisit the whole `num_inputs * R`
/// region once per lane, which stops fitting in L1 as the tile widens.)
///
/// Takes the caller's **running** `sum_error` and returns it with this tile's
/// per-record errors added in record order — a seed-taking helper, like the SIMD
/// tail helpers in [`crate::simd::scalar`]. Returning a per-tile partial sum
/// instead would re-associate the `f64` reduction and break bit-parity with the
/// scattered path.
#[inline]
fn interleaved_tile_error<const R: usize>(
    network: &mut CompiledNetwork,
    config: RecordScanConfig<'_>,
    layout: &PackedLayout,
    base_idx: usize,
    error: &impl Fn(&[f32], &[f32]) -> f64,
    mut sum_error: f64,
) -> f64 {
    let RecordScanConfig {
        records,
        input_size,
        num_outputs,
        ..
    } = config;
    let values_per_record = layout.values_per_record;
    let num_neurons = network.num_neurons;
    let num_inputs = network.num_inputs;
    let output_start = num_neurons - num_outputs;
    let input_lanes = input_size.min(num_inputs);
    let inter = &mut network.mse_inter[..num_neurons * R];

    for i in 0..input_lanes {
        let row = &mut inter[i * R..i * R + R];
        for (l, slot) in row.iter_mut().enumerate() {
            *slot = records[(base_idx + l) * values_per_record + i];
        }
    }
    // Zero every input slot the records do not cover (stateless scoring).
    for slot in inter[input_lanes * R..num_inputs * R].iter_mut() {
        *slot = 0.0;
    }

    run_interleaved_forward::<R>(
        &network.neurons,
        &network.synapses,
        &network.hot_weights,
        &network.hot_from,
        num_inputs,
        inter,
    );

    // `error` takes a contiguous output slice, so gather each lane's outputs
    // into the output slots of a buffer the remainder tiers overwrite anyway.
    let outputs = &mut network.batch_activations[0][output_start..];
    for l in 0..R {
        for (j, slot) in outputs.iter_mut().enumerate() {
            *slot = inter[(output_start + j) * R + l];
        }
        let target_base = (base_idx + l) * values_per_record + input_size;
        sum_error += error(&records[target_base..target_base + num_outputs], outputs);
    }
    sum_error
}

/// Record-interleaved fused activate + loss (Issue #384; tunable tile width in
/// Issue #530), for every loss: `error` maps one record's targets and outputs to
/// its error. Full `R`-record tiles run the shared interleaved forward pass
/// ([`run_interleaved_forward`]) — the #287 gather that reads each synapse's
/// lanes from contiguous memory. The `< R` remainder steps down a ladder: whole
/// 8-record interleaved tiles, then one 4-record group, then the scalar tail.
///
/// Records are reduced into `sum_error` in strict record order at every tier, and
/// each lane's weighted sum is an independent `bias + Σ w·a` in synapse order, so
/// the result is bit-identical at any tile width.
///
/// Scratch reuse (NEAT-AI-scorer#531): writes into `network.mse_inter` and
/// `network.batch_activations` instead of allocating per call.
fn interleaved_error_sum<const R: usize>(
    network: &mut CompiledNetwork,
    config: RecordScanConfig<'_>,
    layout: &PackedLayout,
    error: impl Fn(&[f32], &[f32]) -> f64,
) -> f64 {
    // Issue #533 - fail loud in debug if the SoA hot view has drifted.
    network.debug_assert_hot_soa();
    let RecordScanConfig {
        records,
        input_size,
        num_outputs,
        ..
    } = config;
    let PackedLayout {
        values_per_record,
        num_records,
    } = *layout;
    let num_neurons = network.num_neurons;
    let num_inputs = network.num_inputs;
    let output_start = num_neurons - num_outputs;
    // Sized for the widest tier used below, so the `< R` 8-lane remainder tiles
    // can take a prefix of the same buffer.
    let needed = num_neurons * R.max(SCORING_LANES);
    if network.mse_inter.len() != needed {
        network.mse_inter.resize(needed, 0.0);
    }
    for act in &mut network.batch_activations {
        if act.len() != num_neurons {
            act.resize(num_neurons, 0.0);
        }
    }

    let mut sum_error: f64 = 0.0;

    // ---- full `R`-record tiles through the interleaved gather ---------------
    let full_tiles = num_records / R;
    for tile in 0..full_tiles {
        sum_error =
            interleaved_tile_error::<R>(network, config, layout, tile * R, &error, sum_error);
    }

    // ---- `< R` remainder: whole 8-record interleaved tiles ------------------
    let mut remainder_start = full_tiles * R;
    while num_records - remainder_start >= SCORING_LANES {
        sum_error = interleaved_tile_error::<SCORING_LANES>(
            network,
            config,
            layout,
            remainder_start,
            &error,
            sum_error,
        );
        remainder_start += SCORING_LANES;
    }

    // ---- `< 8` remainder: 4-record group then scalar tail -------------------
    // Kept on the exact per-lane kernels of the scattered path so the numerics
    // match bit-for-bit.
    // Reuses `batch_activations` (Issue #155 / NEAT-AI-scorer#531).
    let remaining = num_records - remainder_start;

    if remaining >= 4 {
        let base_idx = remainder_start;
        for r in 0..4 {
            let base = (base_idx + r) * values_per_record;
            load_record(
                &mut network.batch_activations[r],
                &records[base..base + input_size],
                num_inputs,
            );
        }

        for (neuron_idx, neuron) in network.neurons.iter().enumerate() {
            let actual_idx = num_inputs + neuron_idx;
            if neuron.is_constant {
                let val = apply_limit_range(SquashType::Identity, neuron.bias);
                for act in &mut network.batch_activations {
                    act[actual_idx] = val;
                }
                continue;
            }
            let squash = SquashType::from(neuron.squash_type);
            let start_synapse = neuron.start_synapse as usize;
            let end_synapse = start_synapse + neuron.num_synapses as usize;
            if squash.is_aggregate() {
                for act in &mut network.batch_activations {
                    act[actual_idx] = neuron_activation_scalar(&network.synapses, act, neuron);
                }
                continue;
            }
            // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
            // `from_index`, and every activation buffer is sized to `num_neurons`.
            let (sum0, sum1, sum2, sum3) = unsafe {
                weighted_sum_simd_4records_unchecked(
                    &network.synapses,
                    &network.batch_activations[0],
                    &network.batch_activations[1],
                    &network.batch_activations[2],
                    &network.batch_activations[3],
                    start_synapse,
                    end_synapse,
                    neuron.bias,
                )
            };
            let sums = [sum0, sum1, sum2, sum3];
            let squashed = match squash_x4(squash, sums) {
                Some(vec) => vec,
                None => sums.map(|sum| inline_squash(neuron.squash_type, squash, sum)),
            };
            let (low, high) = apply_get_range(squash);
            network.batch_activations[0][actual_idx] =
                apply_limit_range_bounds(low, high, squashed[0]);
            network.batch_activations[1][actual_idx] =
                apply_limit_range_bounds(low, high, squashed[1]);
            network.batch_activations[2][actual_idx] =
                apply_limit_range_bounds(low, high, squashed[2]);
            network.batch_activations[3][actual_idx] =
                apply_limit_range_bounds(low, high, squashed[3]);
        }

        for r in 0..4 {
            let target_base = (base_idx + r) * values_per_record + input_size;
            sum_error += error(
                &records[target_base..target_base + num_outputs],
                &network.batch_activations[r][output_start..],
            );
        }
    }

    // Scalar single-record tail (`remaining % 4`), bit-identical to `activate`.
    let final_remainder_start = remainder_start + (remaining / 4) * 4;
    for record_idx in final_remainder_start..num_records {
        let base = record_idx * values_per_record;
        let target_base = base + input_size;
        load_record(
            &mut network.batch_activations[0],
            &records[base..base + input_size],
            num_inputs,
        );
        for activation in network.batch_activations[0]
            .iter_mut()
            .take(num_neurons)
            .skip(num_inputs)
        {
            *activation = 0.0;
        }
        for (neuron_idx, neuron) in network.neurons.iter().enumerate() {
            let value =
                neuron_activation_scalar(&network.synapses, &network.batch_activations[0], neuron);
            network.batch_activations[0][num_inputs + neuron_idx] = value;
        }
        sum_error += error(
            &records[target_base..target_base + num_outputs],
            &network.batch_activations[0][output_start..],
        );
    }

    sum_error
}

/// Fused activate + MAE (Mean Absolute Error) calculation for batch scoring.
///
/// Like `mse_sum_batch_packed`, this processes a batch of `[inputs..., targets...]` records
/// in a single WASM call, returning the sum of per-record MAE errors.
///
/// MAE formula per record ([`mae_record`]): (1/n) * Σ|target - output|
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Sum of per-record MAE errors (divide by record count for mean)
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn mae_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    packed_record_scan(network, config, mae_record)
}

/// Fused activate + Cross Entropy calculation for batch scoring.
///
/// Cross Entropy formula per record ([`cross_entropy_record`]): -(1/n) * Σ(t * log(o) + (1-t) * log(1-o))
/// Output values are clamped to [1e-15, 1-1e-15] to prevent log(0).
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Sum of per-record Cross Entropy errors (divide by record count for mean)
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn cross_entropy_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    packed_record_scan(network, config, cross_entropy_record)
}

/// Fused activate + MAPE (Mean Absolute Percentage Error) calculation for batch scoring.
///
/// MAPE formula per record ([`mape_record`]): (1/n) * Σ|(output - target) / max(target, ε)|
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Sum of per-record MAPE errors (divide by record count for mean)
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn mape_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    packed_record_scan(network, config, mape_record)
}

/// Fused activate + MSLE (Mean Squared Logarithmic Error) calculation for batch scoring.
///
/// MSLE formula per record ([`msle_record`]): Σ(log(max(target, ε)) - log(max(output, ε)))
/// Note: Unlike MSE/MAE, MSLE does NOT divide by number of outputs per record.
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Sum of per-record MSLE errors (divide by record count for mean)
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn msle_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    packed_record_scan(network, config, msle_record)
}

/// Fused activate + Hinge Loss calculation for batch scoring.
///
/// Hinge formula per record ([`hinge_record`]): Σmax(0, 1 - target * output)
/// Note: Unlike MSE/MAE, Hinge does NOT divide by number of outputs per record.
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Sum of per-record Hinge errors (divide by record count for mean)
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn hinge_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    let config = RecordScanConfig::new(records, input_size, num_outputs, forward_only);
    packed_record_scan(network, config, hinge_record)
}

/// Fused activate + Categorical Error (argmax misclassification) for batch scoring.
///
/// Reference TypeScript: `NEAT-AI/src/costs/CategoricalError.ts`. For each
/// record, this compares the index of the largest target value (the true
/// class) with the index of the largest output value (the predicted class).
/// Each record contributes `0` for a correct prediction or `1` for an
/// incorrect one. The returned sum is therefore the **count of
/// misclassified records**; divide by `record_count` to obtain the mean
/// error rate (`1 - accuracy`).
///
/// Ties resolve to the first index (standard argmax convention) on both the
/// target and output sides, matching the TS reference.
///
/// This metric is intentionally **non-differentiable** — it is intended as a
/// scoring / early-stop signal, not a gradient source.
///
/// # Arguments
/// * `network` - The compiled network to activate
/// * `records` - Packed array of `[inputs..., targets...]` records
/// * `input_size` - Number of inputs per record
/// * `num_outputs` - Number of outputs per record
/// * `forward_only` - If true, skip reset_state() (for forward-only networks)
///
/// # Returns
/// Count of misclassified records (divide by record count for mean error
/// rate). Returns `0.0` when the record set is empty or `input_size +
/// num_outputs == 0`.
///
/// Issue stSoftwareAU/NEAT-AI-core#88 — extend native scorer with the last
/// remaining built-in NEAT-AI cost function.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub fn categorical_error_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> f64 {
    // A record with no outputs has no class to predict — guard before the scan,
    // whose closure indexes the first target and output.
    if num_outputs == 0 {
        return 0.0;
    }

    /// Argmax with first-index tie-breaking — matches the TS reference
    /// (`a > b` so equal values keep the earlier index).
    fn argmax(values: &[f32]) -> usize {
        let mut best_idx: usize = 0;
        let mut best: f32 = values[0];
        for (idx, v) in values.iter().enumerate().skip(1) {
            if *v > best {
                best = *v;
                best_idx = idx;
            }
        }
        best_idx
    }

    packed_record_scan(
        network,
        RecordScanConfig::new(records, input_size, num_outputs, forward_only),
        |targets, outputs| {
            if argmax(targets) != argmax(outputs) {
                1.0
            } else {
                0.0
            }
        },
    )
}

/// Non-fused recurrent-path MSE for `forwardOnly: false` networks.
///
/// Activates the network **once per record**, resetting hidden activations
/// between records to preserve stateless semantics (`feedbackLoop = false`),
/// and returns the **mean per-record MSE** — matching the TypeScript
/// `MSE.calculate()` semantics used in NEAT-AI.
///
/// Per record:
/// - Squared error is computed for each output: `(target - output)^2`.
/// - The per-record MSE is `mean(diff^2)` across the record's outputs.
///
/// Across records the per-record MSEs are averaged, giving:
///
/// `(1 / num_records) * Σ_records (1 / num_outputs) * Σ_outputs (t - o)^2`
///
/// This is algebraically `mse_sum_batch_packed(..) / num_records` on any
/// forward-only fixture where the two paths see the same activations.
///
/// # Edge cases
/// Returns `0.0` when either `records` is empty or `input_size + num_outputs`
/// is zero. An empty input set has no error to report, matching the
/// convention used by the existing `*_sum_batch_packed` helpers.
///
/// Issue stSoftwareAU/NEAT-AI-core#15 — unblocks `rust_scorer` compile.
pub fn mse_mean_record(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
) -> f64 {
    // Non-fused recurrent path: `forward_only = false` clears hidden state
    // between records so the previous record's activations cannot leak in.
    let config = RecordScanConfig::new(records, input_size, num_outputs, false);
    let Some(layout) = config.layout() else {
        return 0.0;
    };

    // Issue #538 — the per-record reduction lives in `mse_record`.
    let sum_error = packed_record_scan(network, config, mse_record);

    sum_error / (layout.num_records as f64)
}

/// Append the little-endian `f32` values in `bytes` to `out`.
///
/// A trailing 1..3 bytes cannot form a value and are ignored; callers hand
/// this helper whole records only.
fn append_le_f32(bytes: &[u8], out: &mut Vec<f32>) {
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes),
    );
}

/// Drop every `.bin` file past the one that covers `max_records`, so a capped
/// scan never opens a file it cannot use.
///
/// Fails loud when a listed file cannot be stat-ed — a corpus we cannot size
/// is not a corpus we can cap.
fn truncate_bin_files_to_cap(
    bin_files: &mut Vec<PathBuf>,
    record_bytes: usize,
    max_records: u64,
) -> Result<(), String> {
    let budget_bytes = (max_records as u128) * (record_bytes as u128);
    let mut covered: u128 = 0;
    for (idx, path) in bin_files.iter().enumerate() {
        let len = std::fs::metadata(path)
            .map_err(|e| format!("failed to stat training file '{}': {e}", path.display()))?
            .len();
        covered += len as u128;
        if covered >= budget_bytes {
            bin_files.truncate(idx + 1);
            return Ok(());
        }
    }
    Ok(())
}

/// Streaming mean per-record MSE over a `.bin` training directory.
///
/// Semantics match [`mse_mean_record`] and NEAT-AI's `Costs.MSE`:
///
/// `(1 / N) * Σ_records mse_record(targets, outputs)`
///
/// — the per-record mean over outputs, then averaged over records.
///
/// Records are buffered into packed `[inputs…, targets…]` chunks and scored
/// through [`mse_sum_batch_packed`], so a `forward_only` corpus still takes the
/// fused SIMD path; a record straddling a read-chunk (or file) boundary is
/// carried in a residual buffer and scored with the next chunk. `forward_only
/// = false` keeps stateless semantics — `mse_sum_batch_packed` resets the
/// network before every record on that route.
///
/// `max_records` caps the scan: files past the cap are never opened and the
/// final chunk is truncated, so the cap costs no extra I/O. `Some(0)` reads
/// nothing.
///
/// Returns `(mean_mse, record_count)`, or `(0.0, 0)` when the directory yields
/// no whole records — the caller decides whether an empty corpus is an error.
///
/// # Errors
/// - the path is not an existing directory;
/// - a `.bin` file cannot be listed, stat-ed, opened, or read;
/// - the corpus ends mid-record (trailing bytes that form no whole record).
///
/// This is a native-host convenience and is deliberately **not** part of the
/// `wasm_bindgen` export surface.
///
/// Issue #538 — one streaming directory MSE loop for every consumer.
pub fn mse_mean_streaming(
    network: &mut CompiledNetwork,
    training_data: &Path,
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
    max_records: Option<u64>,
) -> Result<(f64, u64), String> {
    let values_per_record = input_size + num_outputs;
    if values_per_record == 0 || max_records == Some(0) {
        return Ok((0.0, 0));
    }
    if !training_data.is_dir() {
        return Err(format!(
            "training data path '{}' is not an existing directory",
            training_data.display()
        ));
    }

    let record_bytes = values_per_record * std::mem::size_of::<f32>();
    let mut bin_files = find_bin_files(training_data).map_err(|e| {
        format!(
            "failed to list .bin files in '{}': {e}",
            training_data.display()
        )
    })?;
    if bin_files.is_empty() {
        return Ok((0.0, 0));
    }
    if let Some(max) = max_records {
        truncate_bin_files_to_cap(&mut bin_files, record_bytes, max)?;
    }

    let (mode, read_buf_len) = training_read_tuning_from_env(record_bytes);

    let mut sum_error: f64 = 0.0;
    let mut records_done: u64 = 0;
    // Bytes of a record split across a chunk (or file) boundary.
    let mut pending: Vec<u8> = Vec::with_capacity(record_bytes);
    let mut packed: Vec<f32> = Vec::new();
    let mut capped = false;

    for_each_read_chunk_with_mode(&bin_files, read_buf_len, mode, |chunk| {
        if capped {
            return Ok(());
        }

        let mut bytes = chunk;
        packed.clear();

        // Finish the record left straddling the previous chunk first, so the
        // whole chunk still scores through one batched call.
        if !pending.is_empty() {
            let take = (record_bytes - pending.len()).min(bytes.len());
            pending.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if pending.len() < record_bytes {
                return Ok(());
            }
            append_le_f32(&pending, &mut packed);
            pending.clear();
        }

        let whole_bytes = (bytes.len() / record_bytes) * record_bytes;
        append_le_f32(&bytes[..whole_bytes], &mut packed);
        pending.extend_from_slice(&bytes[whole_bytes..]);

        let mut chunk_records = packed.len() / values_per_record;
        if let Some(max) = max_records {
            let remaining = max - records_done;
            if chunk_records as u64 >= remaining {
                chunk_records = remaining as usize;
                packed.truncate(chunk_records * values_per_record);
                capped = true;
            }
        }
        if chunk_records == 0 {
            return Ok(());
        }

        sum_error += mse_sum_batch_packed(network, &packed, input_size, num_outputs, forward_only);
        records_done += chunk_records as u64;
        Ok(())
    })?;

    // A corpus that ends mid-record is malformed — say so rather than
    // silently dropping the tail. A capped scan stops early by design, so its
    // residual is expected.
    if !pending.is_empty() && !capped {
        return Err(format!(
            "training data in '{}' ends with {} trailing bytes that do not form a whole {record_bytes}-byte record",
            training_data.display(),
            pending.len()
        ));
    }

    if records_done == 0 {
        return Ok((0.0, 0));
    }
    Ok((sum_error / records_done as f64, records_done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::{compile_creature, parse_creature_json};

    /// Simple 2-input, 1-output identity creature:
    ///   output = 0.5 * in0 + (-0.3) * in1 + 0.1
    /// Forward-only — the `forward_only=true` batch path is numerically
    /// identical to the recurrent reset-per-record path.
    fn linear_creature_json() -> &'static str {
        r#"{
            "input": 2,
            "output": 1,
            "neurons": [
                {"type": "output", "uuid": "output-0", "bias": 0.1, "squash": "IDENTITY"}
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "output-0", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "output-0", "weight": -0.3}
            ],
            "forwardOnly": true
        }"#
    }

    #[test]
    fn mse_mean_record_matches_hand_rolled_reference() {
        let creature = parse_creature_json(linear_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Three records: [in0, in1, target]
        let records: Vec<f32> = vec![
            1.0, 0.5, 0.4, // output = 0.45, diff = -0.05
            0.0, 0.0, 0.0, // output = 0.1,  diff = -0.1
            -1.0, 2.0, -1.0, // output = 0.5*(-1) + (-0.3)*2 + 0.1 = -1.0, diff = 0.0
        ];

        let actual = mse_mean_record(&mut network, &records, 2, 1);

        // num_outputs = 1 so per-record MSE == diff^2.
        let per_record_mse = [
            0.05f64 * 0.05,
            0.1f64 * 0.1,
            0.0f64, // exact: 0.5*(-1) + (-0.3)*2 + 0.1 = -1.0
        ];
        let expected: f64 = per_record_mse.iter().sum::<f64>() / per_record_mse.len() as f64;

        assert!(
            (actual - expected).abs() < 1e-6,
            "mse_mean_record = {actual}, expected {expected}"
        );
    }

    #[test]
    fn mse_mean_record_agrees_with_sum_divided_by_records_on_forward_only() {
        let creature = parse_creature_json(linear_creature_json()).expect("parse");
        let mut net_mean = compile_creature(&creature).expect("compile");
        let mut net_sum = compile_creature(&creature).expect("compile");

        // Use enough records to exercise both scalar and SIMD paths in
        // `mse_sum_batch_packed` (>= 8 triggers the 8-way batch).
        let records: Vec<f32> = vec![
            1.0, 0.5, 0.4, //
            0.0, 0.0, 0.0, //
            -1.0, 2.0, -1.0, //
            0.25, -0.75, 0.2, //
            2.0, 1.0, 0.8, //
            -0.5, -0.5, 0.0, //
            1.5, 0.5, 0.5, //
            0.1, 0.2, 0.15, //
            0.9, -0.1, 0.6, //
        ];
        let input_size = 2;
        let num_outputs = 1;
        let num_records = records.len() / (input_size + num_outputs);

        let mean = mse_mean_record(&mut net_mean, &records, input_size, num_outputs);
        let sum = mse_sum_batch_packed(&mut net_sum, &records, input_size, num_outputs, true);
        let expected = sum / num_records as f64;

        assert!(
            (mean - expected).abs() < 1e-6,
            "mse_mean_record = {mean}, mse_sum_batch_packed / {num_records} = {expected}"
        );
    }

    #[test]
    fn mse_mean_record_empty_input_returns_zero() {
        let creature = parse_creature_json(linear_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Zero records — no error to report.
        let records: Vec<f32> = Vec::new();
        assert_eq!(mse_mean_record(&mut network, &records, 2, 1), 0.0);

        // Zero input_size + zero num_outputs — degenerate, also 0.0.
        assert_eq!(mse_mean_record(&mut network, &records, 0, 0), 0.0);
    }

    // ----- categorical_error_sum_batch_packed (issue #88) -----
    //
    // 2-input / 3-output linear creature used to test argmax classification.
    // All outputs use IDENTITY so we can hand-roll exact activations:
    //   output-0 = 1.0 * in0 + 0.0 * in1
    //   output-1 = 0.0 * in0 + 1.0 * in1
    //   output-2 = 0.5 * in0 + 0.5 * in1
    //
    // Sample activations:
    //   (1, 0) -> [1.0, 0.0, 0.5]   argmax = 0
    //   (0, 1) -> [0.0, 1.0, 0.5]   argmax = 1
    //   (2, 1) -> [2.0, 1.0, 1.5]   argmax = 0
    //   (1, 1) -> [1.0, 1.0, 1.0]   argmax = 0 (3-way tie, first wins)
    fn three_class_creature_json() -> &'static str {
        r#"{
            "input": 2,
            "output": 3,
            "neurons": [
                {"type": "output", "uuid": "output-0", "bias": 0.0, "squash": "IDENTITY"},
                {"type": "output", "uuid": "output-1", "bias": 0.0, "squash": "IDENTITY"},
                {"type": "output", "uuid": "output-2", "bias": 0.0, "squash": "IDENTITY"}
            ],
            "synapses": [
                {"fromUUID": "input-0", "toUUID": "output-0", "weight": 1.0},
                {"fromUUID": "input-1", "toUUID": "output-0", "weight": 0.0},
                {"fromUUID": "input-0", "toUUID": "output-1", "weight": 0.0},
                {"fromUUID": "input-1", "toUUID": "output-1", "weight": 1.0},
                {"fromUUID": "input-0", "toUUID": "output-2", "weight": 0.5},
                {"fromUUID": "input-1", "toUUID": "output-2", "weight": 0.5}
            ],
            "forwardOnly": true
        }"#
    }

    #[test]
    fn categorical_error_perfect_prediction_returns_zero() {
        let creature = parse_creature_json(three_class_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Each record's target argmax matches the output argmax above.
        #[rustfmt::skip]
        let records: Vec<f32> = vec![
            1.0, 0.0, /* target */ 1.0, 0.0, 0.0, // out argmax 0, tgt argmax 0
            0.0, 1.0, /* target */ 0.0, 1.0, 0.0, // out argmax 1, tgt argmax 1
            2.0, 1.0, /* target */ 1.0, 0.0, 0.0, // out argmax 0, tgt argmax 0
        ];

        let err = categorical_error_sum_batch_packed(&mut network, &records, 2, 3, true);
        assert_eq!(err, 0.0);
    }

    #[test]
    fn categorical_error_all_wrong_returns_record_count() {
        let creature = parse_creature_json(three_class_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Every record's target argmax disagrees with the output argmax.
        #[rustfmt::skip]
        let records: Vec<f32> = vec![
            1.0, 0.0, /* target */ 0.0, 1.0, 0.0, // out argmax 0, tgt argmax 1
            0.0, 1.0, /* target */ 1.0, 0.0, 0.0, // out argmax 1, tgt argmax 0
            2.0, 1.0, /* target */ 0.0, 0.0, 1.0, // out argmax 0, tgt argmax 2
        ];

        let err = categorical_error_sum_batch_packed(&mut network, &records, 2, 3, true);
        assert_eq!(err, 3.0);
    }

    #[test]
    fn categorical_error_empty_input_returns_zero() {
        let creature = parse_creature_json(three_class_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Empty record set.
        let empty: Vec<f32> = Vec::new();
        assert_eq!(
            categorical_error_sum_batch_packed(&mut network, &empty, 2, 3, true),
            0.0
        );

        // Degenerate input_size + num_outputs == 0.
        assert_eq!(
            categorical_error_sum_batch_packed(&mut network, &empty, 0, 0, true),
            0.0
        );

        // Degenerate num_outputs == 0 with non-empty input_size.
        assert_eq!(
            categorical_error_sum_batch_packed(&mut network, &empty, 2, 0, true),
            0.0
        );
    }

    #[test]
    fn categorical_error_ties_resolve_to_first_index() {
        let creature = parse_creature_json(three_class_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Input (1, 1) -> outputs [1.0, 1.0, 1.0]: 3-way tie, argmax = 0.
        // Record 1: target [0.5, 0.5, 0.4] -> tgt argmax = 0 (first wins) -> correct.
        // Record 2: target [0.4, 0.5, 0.5] -> tgt argmax = 1 (first of tied
        //           1 and 2) -> mismatch with output argmax 0 -> 1 error.
        // Record 3: target [0.5, 0.4, 0.5] -> tgt argmax = 0 (first of tied
        //           0 and 2) -> correct.
        #[rustfmt::skip]
        let records: Vec<f32> = vec![
            1.0, 1.0, /* target */ 0.5, 0.5, 0.4,
            1.0, 1.0, /* target */ 0.4, 0.5, 0.5,
            1.0, 1.0, /* target */ 0.5, 0.4, 0.5,
        ];

        let err = categorical_error_sum_batch_packed(&mut network, &records, 2, 3, true);
        assert_eq!(err, 1.0);
    }

    #[test]
    fn categorical_error_mixed_batch_matches_reference() {
        let creature = parse_creature_json(three_class_creature_json()).expect("parse");
        let mut network = compile_creature(&creature).expect("compile");

        // Hand-crafted mixed batch — annotate each row with the expected
        // output argmax (from the linear creature above) and target argmax,
        // then the per-record contribution (0 correct, 1 wrong).
        #[rustfmt::skip]
        let records: Vec<f32> = vec![
            // in0, in1, t0, t1, t2 | out argmax | tgt argmax | err
            1.0, 0.0,  1.0, 0.0, 0.0, //     0          0         0
            0.0, 1.0,  1.0, 0.0, 0.0, //     1          0         1
            2.0, 1.0,  0.0, 0.0, 1.0, //     0          2         1
            0.0, 2.0,  0.0, 1.0, 0.0, //     1          1         0
            1.0, 1.0,  0.5, 0.4, 0.4, //     0 (tie)    0 (tie)   0
            1.0, 0.0,  0.0, 1.0, 0.0, //     0          1         1
        ];
        // Total errors expected = 3.

        let err = categorical_error_sum_batch_packed(&mut network, &records, 2, 3, true);
        assert_eq!(err, 3.0);

        // The forward_only=false path takes the same record loop with an
        // additional reset_state() — for this stateless feed-forward
        // creature it must produce the same count.
        let mut net_recurrent = compile_creature(&creature).expect("compile");
        let err_recurrent =
            categorical_error_sum_batch_packed(&mut net_recurrent, &records, 2, 3, false);
        assert_eq!(err_recurrent, 3.0);
    }
}

#[cfg(test)]
mod interleaved_mse_parity {
    //! Issue #384 - bit-identity guard for running the fused batch losses on the
    //! #287 record-interleaved gather.
    //!
    //! Every loss scores forward-only records through [`interleaved_error_sum`].
    //! These "what" tests assert its result is **bit-identical**
    //! (`f64::to_bits`) to a scattered per-lane scan across the record counts
    //! that straddle the 8-record group boundary, so a lane-transpose bug, a
    //! changed `f64` accumulation order, or a wrong remainder split would break
    //! the assertion.

    use super::*;
    use crate::network::{NeuronData, SynapseData};
    use crate::simd::weighted_sum_simd_8records_unchecked;
    use crate::squash_simd::squash_x8;
    use crate::synapse_type::SynapseType;

    /// Build a forward-only network: `num_inputs` inputs fully connected into
    /// two hidden neurons and one output neuron, every non-input neuron using
    /// `squash`. Mirrors the topology of the existing MSE/interleaved parity
    /// tests so the fixtures stay comparable.
    fn build_network(num_inputs: usize, squash: SquashType) -> CompiledNetwork {
        let mut synapses = Vec::new();
        let mut neurons = Vec::new();

        for h in 0..2 {
            let start = synapses.len() as u32;
            for i in 0..num_inputs {
                synapses.push(SynapseData {
                    weight: 0.31 - 0.13 * (i as f32) + 0.09 * (h as f32),
                    from_index: i as u16,
                    // Every role, so an `If` neuron takes both branches.
                    synapse_type: (i % 4) as u8,
                });
            }
            neurons.push(NeuronData {
                bias: 0.04 * (h as f32) - 0.03,
                start_synapse: start,
                num_synapses: num_inputs as u16,
                squash_type: squash as u8,
                is_constant: false,
            });
        }

        let start = synapses.len() as u32;
        let hidden0 = num_inputs as u16;
        let hidden1 = num_inputs as u16 + 1;
        // (weight, source, role): an `If` output needs a condition and both
        // branches, or it returns its bias whatever the hidden neurons hold.
        let output_synapses = [
            (0.55, hidden0, SynapseType::Positive),
            (-0.42, hidden1, SynapseType::Negative),
            (0.9, hidden0, SynapseType::Condition),
        ];
        for (weight, from_index, role) in output_synapses {
            synapses.push(SynapseData {
                weight,
                from_index,
                synapse_type: role as u8,
            });
        }
        neurons.push(NeuronData {
            bias: 0.02,
            start_synapse: start,
            num_synapses: 3,
            squash_type: squash as u8,
            is_constant: false,
        });

        CompiledNetwork::from_parts(num_inputs, neurons, synapses)
            .expect("fixture must satisfy the load-time index invariant")
    }

    /// Packed `[inputs..., targets...]` records with distinct per-record values so
    /// a lane mix-up in the transpose or the loss reduction cannot hide.
    fn build_records(num_records: usize, input_size: usize, num_outputs: usize) -> Vec<f32> {
        let values_per_record = input_size + num_outputs;
        let mut records = vec![0.0f32; num_records * values_per_record];
        for r in 0..num_records {
            let base = r * values_per_record;
            for i in 0..input_size {
                records[base + i] = -1.3 + 0.29 * (r as f32) - 0.17 * (i as f32);
            }
            for j in 0..num_outputs {
                records[base + input_size + j] = 0.2 + 0.031 * (r as f32) + 0.23 * (j as f32);
            }
        }
        records
    }

    /// Scattered per-lane scan: eight separate activation buffers, records
    /// grouped 8 → 4 → 1. This was the shipped kernel for every loss before the
    /// interleaved one, and stays as the oracle because it shares neither the
    /// memory layout nor the gather.
    fn scattered_error_sum(
        network: &CompiledNetwork,
        records: &[f32],
        input_size: usize,
        num_outputs: usize,
        error: impl Fn(&[f32], &[f32]) -> f64,
    ) -> f64 {
        let values_per_record = input_size + num_outputs;
        let num_records = records.len() / values_per_record;

        let num_neurons = network.num_neurons;
        let num_inputs = network.num_inputs;
        let mut act0: Vec<f32> = vec![0.0; num_neurons];
        let mut act1: Vec<f32> = vec![0.0; num_neurons];
        let mut act2: Vec<f32> = vec![0.0; num_neurons];
        let mut act3: Vec<f32> = vec![0.0; num_neurons];
        let mut act4: Vec<f32> = vec![0.0; num_neurons];
        let mut act5: Vec<f32> = vec![0.0; num_neurons];
        let mut act6: Vec<f32> = vec![0.0; num_neurons];
        let mut act7: Vec<f32> = vec![0.0; num_neurons];

        let mut sum_error: f64 = 0.0;
        let output_start = num_neurons - num_outputs;

        // Process in batches of 8
        let full_batches = num_records / 8;
        for batch in 0..full_batches {
            let base_idx = batch * 8;

            // Load inputs for all 8 records
            for r in 0..8 {
                let record_idx = base_idx + r;
                let base = record_idx * values_per_record;
                let inputs = &records[base..base + input_size];
                let act = match r {
                    0 => &mut act0,
                    1 => &mut act1,
                    2 => &mut act2,
                    3 => &mut act3,
                    4 => &mut act4,
                    5 => &mut act5,
                    6 => &mut act6,
                    _ => &mut act7,
                };
                load_record(act, inputs, num_inputs);
            }

            // Process each neuron for all 8 records
            for (neuron_idx, neuron) in network.neurons.iter().enumerate() {
                let actual_idx = num_inputs + neuron_idx;

                if neuron.is_constant {
                    let val = apply_limit_range(SquashType::Identity, neuron.bias);
                    act0[actual_idx] = val;
                    act1[actual_idx] = val;
                    act2[actual_idx] = val;
                    act3[actual_idx] = val;
                    act4[actual_idx] = val;
                    act5[actual_idx] = val;
                    act6[actual_idx] = val;
                    act7[actual_idx] = val;
                } else {
                    let squash = SquashType::from(neuron.squash_type);
                    let start_synapse = neuron.start_synapse as usize;
                    let end_synapse = start_synapse + neuron.num_synapses as usize;

                    match squash {
                        // Aggregate squashes stay on the exact single-record path.
                        s if s.is_aggregate() => {
                            for act in [
                                &mut act0, &mut act1, &mut act2, &mut act3, &mut act4, &mut act5,
                                &mut act6, &mut act7,
                            ] {
                                let value =
                                    neuron_activation_scalar(&network.synapses, act, neuron);
                                act[actual_idx] = value;
                            }
                        }
                        _ => {
                            let (sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7) =
                                // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                                // `from_index`, and every activation buffer is sized to `num_neurons`.
                                unsafe { weighted_sum_simd_8records_unchecked(
                                    &network.synapses,
                                    &act0,
                                    &act1,
                                    &act2,
                                    &act3,
                                    &act4,
                                    &act5,
                                    &act6,
                                    &act7,
                                    start_synapse,
                                    end_synapse,
                                    neuron.bias,
                                ) };

                            // Hot transcendental squashes evaluate all 8 batch
                            // lanes at once via the vectorised approximation
                            // (Issue #180); other types keep the scalar inline
                            // squash so their numerics are unchanged.
                            let sums = [sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7];
                            let squashed = match squash_x8(squash, sums) {
                                Some(vec) => vec,
                                None => {
                                    sums.map(|sum| inline_squash(neuron.squash_type, squash, sum))
                                }
                            };

                            // Issue #245: resolve the output range once per
                            // neuron and clamp all 8 lanes through the bounds.
                            let (low, high) = apply_get_range(squash);
                            act0[actual_idx] = apply_limit_range_bounds(low, high, squashed[0]);
                            act1[actual_idx] = apply_limit_range_bounds(low, high, squashed[1]);
                            act2[actual_idx] = apply_limit_range_bounds(low, high, squashed[2]);
                            act3[actual_idx] = apply_limit_range_bounds(low, high, squashed[3]);
                            act4[actual_idx] = apply_limit_range_bounds(low, high, squashed[4]);
                            act5[actual_idx] = apply_limit_range_bounds(low, high, squashed[5]);
                            act6[actual_idx] = apply_limit_range_bounds(low, high, squashed[6]);
                            act7[actual_idx] = apply_limit_range_bounds(low, high, squashed[7]);
                        }
                    }
                }
            }

            // Calculate error for all 8 records
            for r in 0..8 {
                let record_idx = base_idx + r;
                let target_base = record_idx * values_per_record + input_size;
                let act = match r {
                    0 => &act0,
                    1 => &act1,
                    2 => &act2,
                    3 => &act3,
                    4 => &act4,
                    5 => &act5,
                    6 => &act6,
                    _ => &act7,
                };
                sum_error += error(
                    &records[target_base..target_base + num_outputs],
                    &act[output_start..output_start + num_outputs],
                );
            }
        }

        // Handle remainder: use 4-way for 4-7 remaining records
        let remainder_start = full_batches * 8;
        let remaining = num_records - remainder_start;

        if remaining >= 4 {
            let four_way_batches = remaining / 4;
            for batch in 0..four_way_batches {
                let base_idx = remainder_start + batch * 4;

                for r in 0..4 {
                    let record_idx = base_idx + r;
                    let base = record_idx * values_per_record;
                    let inputs = &records[base..base + input_size];
                    let act = match r {
                        0 => &mut act0,
                        1 => &mut act1,
                        2 => &mut act2,
                        _ => &mut act3,
                    };
                    load_record(act, inputs, num_inputs);
                }

                for (neuron_idx, neuron) in network.neurons.iter().enumerate() {
                    let actual_idx = num_inputs + neuron_idx;

                    if neuron.is_constant {
                        let val = apply_limit_range(SquashType::Identity, neuron.bias);
                        act0[actual_idx] = val;
                        act1[actual_idx] = val;
                        act2[actual_idx] = val;
                        act3[actual_idx] = val;
                    } else {
                        let squash = SquashType::from(neuron.squash_type);
                        let start_synapse = neuron.start_synapse as usize;
                        let end_synapse = start_synapse + neuron.num_synapses as usize;

                        match squash {
                            // Aggregate squashes stay on the exact single-record path.
                            s if s.is_aggregate() => {
                                for act in [&mut act0, &mut act1, &mut act2, &mut act3] {
                                    let value =
                                        neuron_activation_scalar(&network.synapses, act, neuron);
                                    act[actual_idx] = value;
                                }
                            }
                            _ => {
                                // SAFETY: loaded `CompiledNetwork` — `new` rejected every out-of-range
                                // `from_index`, and every activation buffer is sized to `num_neurons`.
                                let (sum0, sum1, sum2, sum3) = unsafe {
                                    weighted_sum_simd_4records_unchecked(
                                        &network.synapses,
                                        &act0,
                                        &act1,
                                        &act2,
                                        &act3,
                                        start_synapse,
                                        end_synapse,
                                        neuron.bias,
                                    )
                                };

                                // Vectorised squash for the hot transcendental
                                // types (Issue #180); scalar fallback otherwise.
                                let sums = [sum0, sum1, sum2, sum3];
                                let squashed = match squash_x4(squash, sums) {
                                    Some(vec) => vec,
                                    None => sums
                                        .map(|sum| inline_squash(neuron.squash_type, squash, sum)),
                                };

                                // Issue #245: resolve the range once per neuron.
                                let (low, high) = apply_get_range(squash);
                                act0[actual_idx] = apply_limit_range_bounds(low, high, squashed[0]);
                                act1[actual_idx] = apply_limit_range_bounds(low, high, squashed[1]);
                                act2[actual_idx] = apply_limit_range_bounds(low, high, squashed[2]);
                                act3[actual_idx] = apply_limit_range_bounds(low, high, squashed[3]);
                            }
                        }
                    }
                }

                for r in 0..4 {
                    let record_idx = base_idx + r;
                    let target_base = record_idx * values_per_record + input_size;
                    let act = match r {
                        0 => &act0,
                        1 => &act1,
                        2 => &act2,
                        _ => &act3,
                    };
                    sum_error += error(
                        &records[target_base..target_base + num_outputs],
                        &act[output_start..output_start + num_outputs],
                    );
                }
            }
        }

        // Handle final remainder with single-record processing
        let final_remainder_start = remainder_start + (remaining / 4) * 4;
        for record_idx in final_remainder_start..num_records {
            let base = record_idx * values_per_record;
            let inputs = &records[base..base + input_size];
            let target_base = base + input_size;

            load_record(&mut act0, inputs, num_inputs);

            for i in num_inputs..num_neurons {
                act0[i] = 0.0;
            }

            for (neuron_idx, neuron) in network.neurons.iter().enumerate() {
                let value = neuron_activation_scalar(&network.synapses, &act0, neuron);
                act0[num_inputs + neuron_idx] = value;
            }

            sum_error += error(
                &records[target_base..target_base + num_outputs],
                &act0[output_start..output_start + num_outputs],
            );
        }

        sum_error
    }

    /// A loss that depends on output order and on which record it is given, so
    /// swapped outputs or lanes change the sum.
    fn position_sensitive_error(targets: &[f32], outputs: &[f32]) -> f64 {
        targets
            .iter()
            .zip(outputs)
            .enumerate()
            .map(|(j, (t, o))| (j as f64 + 1.0) * f64::from(t - o).abs())
            .sum()
    }

    /// Assert the tile-`R` interleaved kernel is bit-identical to the scattered
    /// oracle, for one output and for several. The oracle reaches the same value
    /// by a genuinely independent route, so a lane-transpose slip, a wrong
    /// remainder split, or a changed `f64` reduction order in the tiled path
    /// moves only one side.
    fn assert_bit_identical<const R: usize>(squash: SquashType, num_records: usize) {
        let input_size = 6;
        let mut net = build_network(input_size, squash);
        for num_outputs in [1, 3] {
            let records = build_records(num_records, input_size, num_outputs);
            let config = RecordScanConfig::new(&records, input_size, num_outputs, true);
            let layout = config.layout().expect("fixture holds whole records");
            for (name, error) in [
                ("MSE", mse_record as fn(&[f32], &[f32]) -> f64),
                ("position-sensitive", position_sensitive_error),
            ] {
                let interleaved = interleaved_error_sum::<R>(&mut net, config, &layout, error);
                let scattered = scattered_error_sum(&net, &records, input_size, num_outputs, error);
                assert_eq!(
                    interleaved.to_bits(),
                    scattered.to_bits(),
                    "{squash:?} {name} R={R} n={num_records} outputs={num_outputs}: interleaved {interleaved} not bit-identical to scattered {scattered}"
                );
            }
        }
    }

    /// Every public loss gives the batched kernel its own per-record error: the
    /// sum over a forward-only buffer equals the records scored one at a time.
    #[test]
    fn every_loss_matches_its_records_scored_one_at_a_time() {
        type Loss = fn(&mut CompiledNetwork, &[f32], usize, usize, bool) -> f64;
        let losses: [(&str, Loss); 7] = [
            ("MSE", mse_sum_batch_packed),
            ("MAE", mae_sum_batch_packed),
            ("cross entropy", cross_entropy_sum_batch_packed),
            ("MAPE", mape_sum_batch_packed),
            ("MSLE", msle_sum_batch_packed),
            ("hinge", hinge_sum_batch_packed),
            ("categorical", categorical_error_sum_batch_packed),
        ];
        let input_size = 6;
        // Logistic keeps outputs inside (0, 1), where the log losses are defined.
        let mut net = build_network(input_size, SquashType::Logistic);
        for num_outputs in [1, 3] {
            for n in (1..=9).chain([12, 13, 15, 31, 32, 33, 45, 71]) {
                let records = build_records(n, input_size, num_outputs);
                for (name, loss) in losses {
                    let batched = loss(&mut net, &records, input_size, num_outputs, true);
                    let singly: f64 = records
                        .chunks(input_size + num_outputs)
                        .map(|record| loss(&mut net, record, input_size, num_outputs, true))
                        .sum();
                    assert!(
                        (batched - singly).abs() <= 1e-5 * singly.abs().max(1.0),
                        "{name} n={n} outputs={num_outputs}: batched {batched}, one at a time {singly}"
                    );
                }
            }
        }
    }

    /// Record counts straddling every tier boundary of the 8-lane ladder:
    /// 4/5/7 = a 4-way group with no full group before it; 8 = one full group; 9 = group + scalar tail; 12 = group + 4-way
    /// remainder; 13/15 = group + 4-way + scalar tail; 16 = two full groups;
    /// 4096 = the production steady state (all full groups). At the wider tiles
    /// these also cover "no full tile at all" (n < R) and "full tile + 8-record
    /// remainder tiles", which is the ladder Issue #530 adds.
    const BOUNDARY_COUNTS: [usize; 18] = [
        4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 24, 31, 32, 33, 40, 64, 71, 4096,
    ];

    /// The last three are the aggregates: they reduce in the interleaved layout
    /// too, and must match the scattered path's one-record-at-a-time kernel.
    const PARITY_SQUASHES: [SquashType; 10] = [
        SquashType::Tanh,
        SquashType::Logistic,
        SquashType::Gelu,
        SquashType::Mish,
        SquashType::Relu,
        SquashType::Identity,
        SquashType::Sine,
        SquashType::Minimum,
        SquashType::Maximum,
        SquashType::If,
    ];

    #[test]
    fn interleaved_mse_bit_identical_to_scattered_across_boundaries() {
        for squash in PARITY_SQUASHES {
            for &n in &BOUNDARY_COUNTS {
                assert_bit_identical::<{ SCORING_LANES }>(squash, n);
            }
        }
    }

    /// Issue #530 — widening the record tile must not move a single bit. Each
    /// lane accumulates its own `bias + Σ w·a` in synapse order and every tier
    /// reduces in record order, so tiles of 16/32/64 must agree with the
    /// scattered oracle exactly as the 8-lane tile does. This is the guard that
    /// makes `MSE_TILE_LANES` a free memory-traffic knob.
    #[test]
    fn every_tile_width_is_bit_identical_to_scattered() {
        for squash in PARITY_SQUASHES {
            for &n in &BOUNDARY_COUNTS {
                assert_bit_identical::<16>(squash, n);
                assert_bit_identical::<32>(squash, n);
                assert_bit_identical::<64>(squash, n);
            }
        }
    }

    /// The shipped tile width must itself be one of the widths proven above and
    /// stay inside the kernel's compile-time bounds — a stray value would fail
    /// the build, but this states the contract where a reader looks for it.
    #[test]
    fn shipped_tile_width_is_a_supported_multiple_of_eight() {
        assert!(
            MSE_TILE_LANES.is_multiple_of(SCORING_LANES)
                && MSE_TILE_LANES >= SCORING_LANES
                && MSE_TILE_LANES <= crate::simd::MAX_INTERLEAVED_LANES,
            "MSE_TILE_LANES = {MSE_TILE_LANES} is not a supported tile width"
        );
        for squash in PARITY_SQUASHES {
            for &n in &BOUNDARY_COUNTS {
                assert_bit_identical::<MSE_TILE_LANES>(squash, n);
            }
        }
    }

    /// Fail-loud guard (debug builds): a hot view that has drifted from
    /// `synapses` must panic rather than score silently-wrong numbers.
    ///
    /// Issue #625 moved this test in-crate. It used to live in
    /// `tests/hot_synapse_soa.rs` and drift the view by writing the then-public
    /// `synapses` field from outside the crate — the write that issue closed.
    /// Drift is now only expressible inside `neat-core`, which is exactly where
    /// `debug_assert_hot_soa` still has to catch it.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Issue #533")]
    fn a_drifted_hot_view_fails_loud_instead_of_scoring_wrong_numbers() {
        let input_size = 6;
        let mut net = build_network(input_size, SquashType::Tanh);

        // The redundancy hazard: a weight is changed and the hot view is not
        // rebuilt from it.
        net.synapses[0].weight = 12.5;

        // Same entry point the test drove before Issue #625 moved it in-crate, so
        // `mse_sum_batch_packed`'s own guard call stays pinned rather than only
        // the interleaved kernel's.
        let records = build_records(8, input_size, 1);
        let _ = mse_sum_batch_packed(&mut net, &records, input_size, 1, true);
    }
}
