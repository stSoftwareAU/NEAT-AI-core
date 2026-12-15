//! Folding a hidden neuron whose squash is flat on the scored corpus (Issue #900).
//!
//! A caller measures ranges ([`ObservedRange`]) on the corpus it scores. Core
//! proves that a hidden neuron's preactivation lies on a flat part of its squash
//! for every record, then folds the constant through the Issue #899 corpus fold.
//! The result is corpus-specific: a candidate the caller must accept only on a
//! strictly higher paired authoritative score. Core scans no corpus and scores
//! nothing.
//!
//! Saturated smooth tails (SELU, ELU, logistic, Gaussian) are declined: the
//! scorer's batched path uses the vectorised approximations in `squash_simd.rs`,
//! and their `f32` flatness is not proven here.

use std::collections::HashMap;
use std::fmt;

use crate::compact_constant_fold::{ConstantFold, fold_observed, untyped};
use crate::compact_observed_range::{
    ObservedRange, ObservedRangeError, activation_bound, listed_positions, validate_observed_ranges,
};
use crate::creature::{CreatureExport, compile_creature, parse_squash_name};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::squash::{SquashType, apply_squash};

/// Why a flat-squash fold was refused.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FlatSquashError {
    /// A range names an unknown neuron, is non-finite or reversed, or repeats a uuid.
    InvalidRange(ObservedRangeError),
    /// The creature does not compile.
    InvalidCreature(String),
    /// The fold would break the frozen-topology rule against the input.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for FlatSquashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange(error) => write!(f, "invalid range: {error}"),
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::FrozenTopology(error) => {
                write!(f, "fold would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for FlatSquashError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRange(error) => Some(error),
            Self::FrozenTopology(error) => Some(error),
            Self::InvalidCreature(_) => None,
        }
    }
}

/// The squash types that have a provably flat part, as a closed set.
fn is_flat_capable(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::Relu
            | SquashType::Relu6
            | SquashType::HardTanh
            | SquashType::Step
            | SquashType::Bipolar
    )
}

/// Whether `[low, high]` lies wholly on a flat side of `squash`.
fn on_flat_side(squash: SquashType, low: f64, high: f64) -> bool {
    match squash {
        SquashType::Relu => high <= 0.0,
        SquashType::Relu6 => high <= 0.0 || low >= 6.0,
        SquashType::HardTanh => high <= -1.0 || low >= 1.0,
        SquashType::Step | SquashType::Bipolar => high <= 0.0 || low > 0.0,
        _ => false,
    }
}

/// The constant value of `uuid` when its preactivation provably lies on a flat
/// side of its squash, computed from the input creature alone.
fn prove_flat(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    positions: &HashMap<&str, usize>,
    index: usize,
) -> Option<f64> {
    let neuron = &creature.neurons[index];
    if neuron.neuron_type != "hidden" || neuron.frozen == Some(true) {
        return None;
    }
    let squash = parse_squash_name(neuron.squash.as_deref()?).ok()?;
    if !is_flat_capable(squash) {
        return None;
    }
    let inward: Vec<_> = creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == neuron.uuid)
        .collect();
    // No inward edge is Issue #899's zero-inward territory; a typed edge is not a
    // plain weighted term.
    if inward.is_empty() || inward.iter().any(|s| !untyped(s)) {
        return None;
    }
    // The kernel computes in f32.
    let bias = f64::from(neuron.bias as f32);
    if !bias.is_finite() {
        return None;
    }
    let (mut low, mut high, mut scale) = (bias, bias, bias.abs());
    for synapse in &inward {
        let weight = f64::from(synapse.weight as f32);
        if !weight.is_finite() {
            return None;
        }
        let backward = positions
            .get(synapse.from_uuid.as_str())
            .is_some_and(|&from| from >= index);
        // An unmeasured source is not assumed bounded.
        let (lo, hi) = activation_bound(creature, ranges, &synapse.from_uuid, backward)?;
        let (lo, hi) = (f64::from(lo), f64::from(hi));
        // The product of two f32 values is exact in f64.
        let (a, b) = (weight * lo, weight * hi);
        low += a.min(b);
        high += a.max(b);
        scale += weight.abs() * lo.abs().max(hi.abs());
    }
    // Rounding margin. An f32 sum of n inward terms plus the bias, in any
    // association order and with or without FMA, differs from the exact sum by at
    // most gamma_{n+1} * scale with gamma_k = k * u / (1 - k * u) and u = 2^-24.
    // `(n + 2) * 2^-23 * scale` is at least 2 * gamma_{n+1} * scale, which also
    // absorbs the rounding of the f64 interval arithmetic above.
    //
    // That relative bound assumes no underflow or overflow, so two more things
    // are covered. Each product that lands in the f32 subnormal range loses up
    // to 2^-150 absolutely (sums of subnormals are exact), so the margin adds
    // `(n + 2) * 2^-148`, which is above `n * 2^-150` with room for propagation.
    // And a candidate whose magnitude sum could overflow f32 is declined: any
    // product or partial sum is at most `scale * (1 + gamma)`, so `2 * scale`
    // within f32 range means no product or intermediate reduction becomes
    // infinite, and the scorer's NaN-and-limiter path is never reached.
    if scale.is_nan() || 2.0 * scale > f64::from(f32::MAX) {
        return None;
    }
    let terms = inward.len() as f64 + 2.0;
    let margin = terms * 2f64.powi(-23) * scale + terms * 2f64.powi(-148);
    let (wide_low, wide_high) = (low - margin, high + margin);
    if !wide_low.is_finite() || !wide_high.is_finite() {
        return None;
    }
    if !on_flat_side(squash, wide_low, wide_high) {
        return None;
    }
    // The scorer's own value at both widened ends; they must agree bit for bit.
    let at_low = apply_squash(squash, wide_low as f32);
    let at_high = apply_squash(squash, wide_high as f32);
    if at_low.to_bits() != at_high.to_bits() || !at_low.is_finite() {
        return None;
    }
    Some(f64::from(at_low))
}

/// Fold each hidden neuron whose squash is flat on the whole scored corpus into
/// its consumers (Issue #900).
///
/// A neuron is proven flat from the caller's `ranges` alone, each proof
/// independent and bounded from the creature as given. Its preactivation
/// interval is the bias plus the extreme products of each inward weight with its
/// source's range (a hidden source is also bounded by its squash range; a
/// backward read also sees the initial 0), widened by a floating-point rounding
/// margin that also covers `f32` subnormal rounding. A neuron with an unmeasured
/// source, a typed inward edge, no inward edge, or a magnitude sum that could
/// overflow `f32` is never proven. Only these flat sides count:
///
/// - ReLU: the interval is at or below 0 (value 0).
/// - ReLU6: at or below 0 (value 0), or at or above 6 (value 6).
/// - HARD_TANH: at or below -1 (value -1), or at or above 1 (value 1).
/// - STEP: at or below 0 (value 0), or strictly above 0 (value 1).
/// - BIPOLAR: at or below 0 (value -1), or strictly above 0 (value 1).
///
/// Any other squash, and any frozen neuron, is left alone.
///
/// The proven value is folded through the Issue #899 corpus fold: each plain
/// consumer's bias gains `weight * value` and the edge goes; a zero product is
/// simply dropped. The #899 rules are unchanged. Aggregate targets keep the
/// edge; a non-constant consumer that reaches an `IF` condition or a
/// discontinuous squash keeps the edge; a zero term into an `IF` drops while
/// the `IF` keeps a condition, a positive, a negative and three inward edges; a
/// consumer keeps one inward edge only when it is an output or is read through a
/// back edge; and no zero-weight edge is ever created. The flat neuron's feeders
/// left with no outward edge are removed through the canonical orphan cascade.
/// A back edge from a flat neuron is not folded, since it reads the previous
/// tick.
///
/// With no flat neuron the creature is returned unchanged and no other corpus
/// rewrite runs. The result is a candidate for the caller to score.
///
/// # Errors
/// [`FlatSquashError::InvalidRange`] for a range that names an unknown neuron, is
/// non-finite or reversed, or repeats a uuid; [`FlatSquashError::InvalidCreature`]
/// when the creature does not compile; and [`FlatSquashError::FrozenTopology`]
/// when the fold would break the frozen-topology rule against the input.
pub fn fold_flat_squashes(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<ConstantFold, FlatSquashError> {
    validate_observed_ranges(creature, ranges).map_err(FlatSquashError::InvalidRange)?;
    compile_creature(creature)
        .map_err(|error| FlatSquashError::InvalidCreature(error.to_string()))?;

    let positions = listed_positions(creature);
    let flat: HashMap<String, f64> = (0..creature.neurons.len())
        .filter_map(|index| {
            prove_flat(creature, ranges, &positions, index)
                .map(|value| (creature.neurons[index].uuid.clone(), value))
        })
        .collect();
    if flat.is_empty() {
        return Ok(ConstantFold {
            creature: creature.clone(),
            removed_neurons: 0,
            removed_synapses: 0,
        });
    }
    let fold = fold_observed(creature, &HashMap::new(), &flat, &[]);
    check_frozen_topology(creature, &fold.creature).map_err(FlatSquashError::FrozenTopology)?;
    Ok(fold)
}
