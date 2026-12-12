//! CostFX: the FX forecasting cost GRQ trains its currency creatures with
//! (NEAT-AI #4241).
//!
//! This is a Rust port of GRQ's `src/fx/CostFX.ts` (GRQ issues #598, #1099,
//! #1171, #4363), so the native trainer can measure FX creatures with the cost
//! they are scored by. `tests/cost_fx_parity.rs` pins it to values the
//! TypeScript returned.
//!
//! A creature has one output per forecast horizon (30, 90, 180, 270 and 365
//! days), and each target is `tanh(futureRate / currentRate − 1)`. Per record
//! the cost is:
//!
//! - the mean squared error in ratio-change space (`atanh` of the clamped
//!   target and output), so large moves are not compressed by `tanh`;
//! - plus horizon-weighted outlier penalties on the error, growing as the
//!   prediction passes the historical 95th, 99th and 99.9th percentiles, and an
//!   exponential wall beyond the 99.9th;
//! - plus a `tanh`-space penalty for outputs nearing ±1;
//! - plus a shape penalty when the five horizons form a more jagged curve than
//!   the target's (residuals of a quadratic fit);
//! - plus the quadratic output-range penalty.
//!
//! Every penalty except the output-range one scales with how far the
//! prediction exceeds the target itself, so matching a real extreme target is
//! not punished.

use crate::network::CompiledNetwork;
use std::fmt;

/// Outputs (and targets) a CostFX creature has: one per forecast horizon.
pub const COST_FX_OUTPUTS: usize = 5;

/// The forecast horizons, in days, in output order.
const HORIZON_DAYS: [f64; COST_FX_OUTPUTS] = [30.0, 90.0, 180.0, 270.0, 365.0];

/// Penalty strength per horizon: short horizons are punished most, because
/// large moves are least plausible over short periods.
const HORIZON_STRENGTH: [f64; COST_FX_OUTPUTS] = [40.0, 25.0, 15.0, 10.0, 7.0];

/// Historical absolute ratio-change percentiles per horizon, from major USD
/// pairs (GRQ `CostFXThresholds.ts`).
struct RatioThresholds {
    p95: f64,
    p99: f64,
    p999: f64,
    max: f64,
}

const RATIO_THRESHOLDS: [RatioThresholds; COST_FX_OUTPUTS] = [
    RatioThresholds {
        p95: 0.05743239869037482,
        p99: 0.08621964752908143,
        p999: 0.2362918744794965,
        max: 0.7341293970011773,
    },
    RatioThresholds {
        p95: 0.096796025505045,
        p99: 0.14920894263430515,
        p999: 0.3368083253619232,
        max: 0.7741956350181765,
    },
    RatioThresholds {
        p95: 0.13686846390356827,
        p99: 0.23719440019413987,
        p999: 0.39307259447003823,
        max: 0.7526892842366568,
    },
    RatioThresholds {
        p95: 0.17421167056624523,
        p99: 0.2818312646666144,
        p999: 0.4301870475820353,
        max: 0.7494857497703662,
    },
    RatioThresholds {
        p95: 0.20378567702511363,
        p99: 0.2969553732795771,
        p999: 0.40844721630015773,
        max: 0.6989912710990365,
    },
];

/// Historical percentiles of the quadratic-fit residual sum of squares of a
/// five-horizon target curve (GRQ `CostFXShapeThresholds.ts`).
const SHAPE_P95: f64 = 0.005173761020520234;
const SHAPE_P99: f64 = 0.011131755382501416;
const SHAPE_P999: f64 = 0.07497513918927515;

/// Shape penalty strength: significant but not dominant.
const SHAPE_STRENGTH: f64 = 50.0;

/// Output-range penalty (GRQ `FXOutputRanges.ts`): each output should stay
/// between `tanh(−1)` and `tanh(1.5 × the horizon's historical maximum)`.
const OUTPUT_MIN_RATIO_CHANGE: f64 = -1.0;
const OUTPUT_SAFETY_MARGIN: f64 = 1.5;
const OUTPUT_PENALTY_WEIGHT: f64 = 10.0;

/// Keeps `atanh` finite: `±1` maps to `±(1 − EPS)`.
const TANH_EPS: f64 = 1e-6;

/// A creature's output width does not match CostFX's five horizons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostFxShapeError {
    /// The creature's output count.
    pub outputs: usize,
}

impl fmt::Display for CostFxShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CostFX expects {COST_FX_OUTPUTS} outputs (one per horizon: 30, 90, 180, 270 and 365 days), got {}",
            self.outputs
        )
    }
}

impl std::error::Error for CostFxShapeError {}

fn clamp_tanh(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    x.clamp(-1.0 + TANH_EPS, 1.0 - TANH_EPS)
}

/// Residual sum of squares of the least-squares fit `y = a + b·x + c·x²`,
/// with `x` in years for numerical stability. Lower means a smoother curve.
fn quadratic_fit_rss(ys: &[f64; COST_FX_OUTPUTS]) -> f64 {
    let sum_of_squares = || ys.iter().map(|y| y * y).sum::<f64>();
    let xs = HORIZON_DAYS.map(|d| d / 365.0);
    let (mut s0, mut s1, mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sy, mut sxy, mut sx2y) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x3 * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x3;
        s4 += x4;
        sy += y;
        sxy += x * y;
        sx2y += x2 * y;
    }
    let det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2);
    if det.abs() < 1e-15 {
        return sum_of_squares();
    }
    let a = (sy * (s2 * s4 - s3 * s3) - s1 * (sxy * s4 - s3 * sx2y) + s2 * (sxy * s3 - s2 * sx2y))
        / det;
    let b = (s0 * (sxy * s4 - s3 * sx2y) - sy * (s1 * s4 - s3 * s2) + s2 * (s1 * sx2y - sxy * s2))
        / det;
    let c = (s0 * (s2 * sx2y - s3 * sxy) - s1 * (s1 * sx2y - sxy * s2) + sy * (s1 * s3 - s2 * s2))
        / det;
    xs.iter()
        .zip(ys)
        .map(|(&x, &y)| {
            let residual = y - (a + b * x + c * x * x);
            residual * residual
        })
        .sum()
}

/// Penalty for outputs outside each horizon's plausible range, independent of
/// the target.
fn output_range_penalty(outputs: &[f32]) -> f64 {
    let min = OUTPUT_MIN_RATIO_CHANGE.tanh();
    outputs
        .iter()
        .zip(&RATIO_THRESHOLDS)
        .map(|(&value, t)| {
            let value = f64::from(value);
            let max = (t.max * OUTPUT_SAFETY_MARGIN).tanh();
            let excess = if value < min {
                min - value
            } else if value > max {
                value - max
            } else {
                return 0.0;
            };
            let span = max - min;
            let normalised = if span > 0.0 { excess / span } else { excess };
            OUTPUT_PENALTY_WEIGHT * normalised * normalised
        })
        .sum()
}

/// CostFX for one record: `targets` and `outputs` are the five horizons'
/// `tanh`-space values.
///
/// # Panics
/// When either slice is not [`COST_FX_OUTPUTS`] long. The batch entry point
/// [`cost_fx_sum_batch_packed`] checks the width and returns
/// [`CostFxShapeError`] instead.
pub fn cost_fx_record(targets: &[f32], outputs: &[f32]) -> f64 {
    assert_eq!(targets.len(), COST_FX_OUTPUTS, "CostFX target width");
    assert_eq!(outputs.len(), COST_FX_OUTPUTS, "CostFX output width");
    let r_target: [f64; COST_FX_OUTPUTS] =
        std::array::from_fn(|i| clamp_tanh(f64::from(targets[i])).atanh());
    let r_pred: [f64; COST_FX_OUTPUTS] =
        std::array::from_fn(|i| clamp_tanh(f64::from(outputs[i])).atanh());

    // Base loss: MSE in ratio-change space.
    let mse = r_target
        .iter()
        .zip(&r_pred)
        .map(|(t, p)| (t - p) * (t - p))
        .sum::<f64>()
        / COST_FX_OUTPUTS as f64;

    let mut penalty = 0.0;

    // Outlier penalties, weighted by the error so an accurate prediction of a
    // real outlier is not punished.
    for i in 0..COST_FX_OUTPUTS {
        let t = &RATIO_THRESHOLDS[i];
        let s = HORIZON_STRENGTH[i];
        let abs_error = (r_target[i] - r_pred[i]).abs();
        let abs_pred = r_pred[i].abs();
        let abs_target = r_target[i].abs();
        let e95 = (abs_pred - t.p95.max(abs_target)).max(0.0);
        let e99 = (abs_pred - t.p99.max(abs_target)).max(0.0);
        let e999 = (abs_pred - t.p999.max(abs_target)).max(0.0);
        let w95 = if e95 > 0.0 {
            (e95 / t.p95).powi(2)
        } else {
            0.0
        };
        let w99 = if e99 > 0.0 {
            (e99 / t.p99).powi(4)
        } else {
            0.0
        };
        let w999 = if e999 > 0.0 {
            (e999 / t.p999).powi(6)
        } else {
            0.0
        };
        let extra_weight = s * (w95 + 10.0 * w99 + 50.0 * w999);
        penalty += extra_weight * (abs_error * abs_error);
    }

    // Exponential wall beyond the 99.9th percentile.
    for i in 0..COST_FX_OUTPUTS {
        let t = &RATIO_THRESHOLDS[i];
        let s = HORIZON_STRENGTH[i];
        let abs_error = (r_target[i] - r_pred[i]).abs();
        let excess = (r_pred[i].abs() - t.p999.max(r_target[i].abs())).max(0.0);
        if excess > 0.0 {
            let exp_penalty = (3.0 * (excess / t.p999)).exp() - 1.0;
            penalty += s * 5.0 * exp_penalty * (abs_error * abs_error);
        }
    }

    // Tanh-space magnitude penalty for outputs nearing ±1.
    for i in 0..COST_FX_OUTPUTS {
        let t = &RATIO_THRESHOLDS[i];
        let s = HORIZON_STRENGTH[i];
        let abs_output = f64::from(outputs[i]).abs();
        let abs_target = f64::from(targets[i]).abs();
        let excess99 = (abs_output - t.p99.tanh().max(abs_target)).max(0.0);
        let excess999 = (abs_output - t.p999.tanh().max(abs_target)).max(0.0);
        penalty += s * (2.0 * excess99 * excess99 + 25.0 * excess999 * excess999);
    }

    // Shape penalty for a curve more jagged than the target's.
    let rss_target = quadratic_fit_rss(&r_target);
    let excess_roughness = (quadratic_fit_rss(&r_pred) - rss_target).max(0.0);
    if excess_roughness > 0.0 {
        let scale = 1.0 + rss_target;
        let base95 = SHAPE_P95 * scale;
        let base99 = SHAPE_P99 * scale;
        let base999 = SHAPE_P999 * scale;
        let e95 = (excess_roughness - base95).max(0.0);
        let e99 = (excess_roughness - base99).max(0.0);
        let e999 = (excess_roughness - base999).max(0.0);
        let w95 = if e95 > 0.0 {
            (e95 / base95).powi(2)
        } else {
            0.0
        };
        let w99 = if e99 > 0.0 {
            (e99 / base99).powi(4)
        } else {
            0.0
        };
        let w999 = if e999 > 0.0 {
            (e999 / base999).powi(6)
        } else {
            0.0
        };
        let shape_weight = SHAPE_STRENGTH * (1.0 + w95 + 10.0 * w99 + 100.0 * w999);
        penalty += shape_weight * excess_roughness * (mse + 1e-12).sqrt();
    }

    penalty += output_range_penalty(outputs);

    mse + penalty
}

/// Fused activate + CostFX over packed `[inputs…, targets…]` records,
/// returning the sum of the per-record costs (divide by the record count for
/// the mean).
///
/// # Errors
/// [`CostFxShapeError`] when `num_outputs` is not [`COST_FX_OUTPUTS`].
pub fn cost_fx_sum_batch_packed(
    network: &mut CompiledNetwork,
    records: &[f32],
    input_size: usize,
    num_outputs: usize,
    forward_only: bool,
) -> Result<f64, CostFxShapeError> {
    if num_outputs != COST_FX_OUTPUTS {
        return Err(CostFxShapeError {
            outputs: num_outputs,
        });
    }
    Ok(crate::loss::scan_packed_records(
        network,
        records,
        input_size,
        num_outputs,
        forward_only,
        cost_fx_record,
    ))
}
