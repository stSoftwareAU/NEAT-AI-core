//! Bypassing a hidden squash proven affine on caller-supplied ranges (Issue #906).
//!
//! A hidden squash whose preactivation is proven to lie in one linear region
//! computes `k * preactivation`. The proof reads the caller's [`ObservedRange`]s
//! through `preactivation_bounds` (the Issue #900 machinery: scorer `f32` width,
//! with room for the sum), so the interval is widened by the rounding margin. The
//! regions and `k` come from the canonical squash constants
//! (`crate::squash::{SELU_LAMBDA, LEAKY_RELU_ALPHA}`):
//!
//! - ABSOLUTE: widened low > 0 gives `k = 1`; widened high < 0 gives `k = -1`.
//! - RELU: widened low > 0 gives `k = 1`.
//! - SELU: widened low > 0 and widened high <= `SELU_PREACTIVATION_CAP` (709)
//!   gives `k = SELU_LAMBDA` (the scorer computes `f32(lambda * x)` on that
//!   side, on both the scalar and the lane path, but caps `x` at 709 first, so
//!   a range reaching past the cap is not linear and is declined).
//! - LEAKY_RELU: widened high < 0 gives `k = LEAKY_RELU_ALPHA` (`f32(alpha * x)`).
//! - HARD_TANH: widened low >= -1 and high <= 1 gives `k = 1`.
//!
//! `k * low` and `k * high` (in `f64`) must also lie within the squash's
//! `apply_get_range`, so the limit clamp never acts.
//!
//! The bypass composes `k` into each consumer edge through the Issue #905
//! [`compose_affine`], rewires the consumer to the neuron's sources (merging into
//! an existing untyped edge; an exact zero drops the edge, Issue #908), and
//! removes the neuron through the canonical orphan cascade.
//!
//! Core scores nothing: every changed result rounds differently and depends on
//! the corpus, so the caller keeps it only on a strictly higher paired
//! authoritative score, one batched score for the whole result. This is not part
//! of `compact_creature`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::compact_aggregate_bypass::{Lookup, compose_affine, squash_of};
use crate::compact_constant_fold::untyped;
use crate::compact_flat_squash::preactivation_bounds;
use crate::compact_observed_range::{ObservedRange, ObservedRangeError, validate_observed_ranges};
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::creature::{
    CreatureExport, SynapseExport, canonical_input_index, compile_creature, parse_squash_name,
};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::if_graft::sort_synapses_canonically;
use crate::range::apply_get_range;
use crate::squash::{LEAKY_RELU_ALPHA, SELU_LAMBDA, SELU_PREACTIVATION_CAP, SquashType};

/// One bypassed neuron.
#[derive(Debug, Clone, PartialEq)]
pub struct BypassedAffineSquash {
    /// UUID of the removed neuron.
    pub uuid: String,
    /// The squash that was proven linear.
    pub squash: SquashType,
    /// The linear scale `k` the squash applied.
    pub scale: f32,
}

/// Result of [`bypass_affine_squashes`].
#[derive(Debug, Clone, PartialEq)]
pub struct AffineSquashBypass {
    /// The creature after the bypasses. Equal to the input when nothing changed.
    pub creature: CreatureExport,
    /// The bypassed neurons, in the order applied.
    pub bypassed: Vec<BypassedAffineSquash>,
    /// Input neuron count minus output neuron count.
    pub removed_neurons: usize,
    /// Input synapse count minus output synapse count.
    pub removed_synapses: usize,
}

impl AffineSquashBypass {
    /// `true` when at least one neuron was bypassed.
    #[must_use]
    pub fn changed(&self) -> bool {
        !self.bypassed.is_empty()
    }
}

/// Why an affine-squash bypass was refused.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AffineSquashError {
    /// A range names an unknown neuron, is non-finite or reversed, or repeats a uuid.
    InvalidRange(ObservedRangeError),
    /// The creature does not compile.
    InvalidCreature(String),
    /// The bypass would break the frozen-topology rule against the input.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for AffineSquashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange(error) => write!(f, "invalid range: {error}"),
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::FrozenTopology(error) => {
                write!(f, "bypass would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for AffineSquashError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRange(error) => Some(error),
            Self::FrozenTopology(error) => Some(error),
            Self::InvalidCreature(_) => None,
        }
    }
}

/// The squash types with a linear region this module can prove.
fn is_affine_capable(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::Absolute
            | SquashType::Relu
            | SquashType::Selu
            | SquashType::LeakyRelu
            | SquashType::HardTanh
    )
}

/// The scale `k` when the widened `[low, high]` lies in one linear region of `squash` and the limit clamp never acts.
fn linear_scale(squash: SquashType, low: f64, high: f64) -> Option<f32> {
    let k: f32 = match squash {
        SquashType::Absolute if low > 0.0 => 1.0,
        SquashType::Absolute if high < 0.0 => -1.0,
        SquashType::Relu if low > 0.0 => 1.0,
        SquashType::Selu if low > 0.0 && high <= f64::from(SELU_PREACTIVATION_CAP) => SELU_LAMBDA,
        SquashType::LeakyRelu if high < 0.0 => LEAKY_RELU_ALPHA,
        SquashType::HardTanh if low >= -1.0 && high <= 1.0 => 1.0,
        _ => return None,
    };
    let (range_low, range_high) = apply_get_range(squash);
    let (range_low, range_high) = (f64::from(range_low), f64::from(range_high));
    let scale = f64::from(k);
    let inside = |x: f64| (range_low..=range_high).contains(&x);
    (inside(scale * low) && inside(scale * high)).then_some(k)
}

/// The terms one consumer gains.
struct ConsumerTerms {
    /// UUID of the consumer.
    uuid: String,
    /// Amount added to the consumer's bias.
    bias_delta: f64,
    /// `(source uuid, composed weight)` per inward synapse of the neuron.
    terms: Vec<(String, f64)>,
}

/// A bypass chosen for one neuron.
struct Plan {
    /// Listing index of the neuron.
    neuron: usize,
    /// Indices of its outward synapses.
    outward: Vec<usize>,
    /// What each consumer gains.
    consumers: Vec<ConsumerTerms>,
    /// The proven squash.
    squash: SquashType,
    /// The proven scale.
    scale: f32,
}

/// The bypass available for the neuron at `index`, if any.
fn plan_for(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
    lookup: &Lookup<'_>,
    index: usize,
) -> Option<Plan> {
    let n = &creature.neurons[index];
    if n.neuron_type != "hidden" || n.frozen == Some(true) {
        return None;
    }
    let squash = parse_squash_name(n.squash.as_deref()?).ok()?;
    if !is_affine_capable(squash) {
        return None;
    }
    let inward_ids = lookup.inward_of(&n.uuid);
    if inward_ids.is_empty() {
        return None;
    }
    let mut seen_sources: HashSet<&str> = HashSet::new();
    for &i in inward_ids {
        let synapse = &creature.synapses[i];
        if !untyped(synapse)
            || synapse.frozen == Some(true)
            || synapse.from_uuid == n.uuid
            || !seen_sources.insert(synapse.from_uuid.as_str())
        {
            return None;
        }
        if canonical_input_index(&synapse.from_uuid).is_none() {
            let &from = lookup.positions.get(synapse.from_uuid.as_str())?;
            if from >= index || creature.neurons[from].frozen == Some(true) {
                return None;
            }
        }
    }
    let outward = lookup.outward_of(&n.uuid).to_vec();
    if outward.is_empty() {
        return None;
    }
    let mut consumer_positions = Vec::with_capacity(outward.len());
    for &o in &outward {
        let synapse = &creature.synapses[o];
        let &c = lookup.positions.get(synapse.to_uuid.as_str())?;
        let consumer = &creature.neurons[c];
        let consumer_squash = squash_of(creature, c)?;
        if !untyped(synapse)
            || synapse.frozen == Some(true)
            || c <= index
            || consumer.frozen == Some(true)
            || !matches!(consumer.neuron_type.as_str(), "hidden" | "output")
            || consumer_squash.is_aggregate()
            || consumer_squash.is_discontinuous()
            || consumer_positions.contains(&c)
        {
            return None;
        }
        consumer_positions.push(c);
    }

    let inward_refs: Vec<&SynapseExport> =
        inward_ids.iter().map(|&i| &creature.synapses[i]).collect();
    let (low, high) = preactivation_bounds(creature, ranges, index, &inward_refs, |uuid| {
        lookup.positions.get(uuid).copied()
    })?;
    let scale = linear_scale(squash, low, high)?;

    let mut consumers = Vec::with_capacity(outward.len());
    let mut added = 0usize;
    for (&o, &c) in outward.iter().zip(&consumer_positions) {
        let consumer = &creature.neurons[c];
        let out_k = f64::from(creature.synapses[o].weight as f32) * f64::from(scale);
        let mut terms = Vec::with_capacity(inward_refs.len());
        let mut bias_delta = 0.0;
        let (mut added_here, mut cancelled) = (0usize, 0usize);
        for synapse in &inward_refs {
            let composition = compose_affine(out_k, synapse.weight, n.bias)?;
            bias_delta = composition.bias_delta;
            let existing = lookup
                .inward_of(&consumer.uuid)
                .iter()
                .map(|&i| &creature.synapses[i])
                .find(|other| other.from_uuid == synapse.from_uuid);
            match existing {
                Some(other) => {
                    if !untyped(other) || other.frozen == Some(true) {
                        return None;
                    }
                    let merged = (f64::from(other.weight as f32) + composition.weight) as f32;
                    if !merged.is_finite() {
                        return None;
                    }
                    if merged == 0.0 {
                        cancelled += 1;
                    }
                }
                None => added_here += 1,
            }
            terms.push((synapse.from_uuid.clone(), composition.weight));
        }
        if !(f64::from(consumer.bias as f32) + bias_delta).is_finite()
            || !((consumer.bias + bias_delta) as f32).is_finite()
        {
            return None;
        }
        let remaining = lookup.inward_of(&consumer.uuid).len() - 1 + added_here - cancelled;
        if remaining == 0 && consumer.neuron_type == "hidden" {
            return None;
        }
        added += added_here;
        consumers.push(ConsumerTerms {
            uuid: consumer.uuid.clone(),
            bias_delta,
            terms,
        });
    }
    // The synapse count never grows; the neuron goes.
    if added > inward_refs.len() + outward.len() {
        return None;
    }
    Some(Plan {
        neuron: index,
        outward,
        consumers,
        squash,
        scale,
    })
}

/// Apply `plan` to `creature`.
fn apply(creature: &mut CreatureExport, plan: &Plan) {
    let uuid = creature.neurons[plan.neuron].uuid.clone();
    let mut dropped = vec![false; creature.synapses.len()];
    for &o in &plan.outward {
        dropped[o] = true;
    }
    let mut by_pair: HashMap<(String, String), usize> = HashMap::new();
    for (i, synapse) in creature.synapses.iter().enumerate() {
        if !dropped[i] && untyped(synapse) {
            by_pair
                .entry((synapse.to_uuid.clone(), synapse.from_uuid.clone()))
                .or_insert(i);
        }
    }
    for consumer in &plan.consumers {
        for (source, weight) in &consumer.terms {
            let key = (consumer.uuid.clone(), source.clone());
            if let Some(&e) = by_pair.get(&key) {
                let merged = (f64::from(creature.synapses[e].weight as f32) + weight) as f32;
                creature.synapses[e].weight = f64::from(merged);
                // Exact cancellation: no zero-weight synapse (Issue #908).
                dropped[e] = merged == 0.0;
            } else {
                creature.synapses.push(SynapseExport {
                    from_uuid: source.clone(),
                    to_uuid: consumer.uuid.clone(),
                    weight: *weight,
                    synapse_type: None,
                    frozen: None,
                });
                dropped.push(false);
                by_pair.insert(key, creature.synapses.len() - 1);
            }
        }
        if consumer.bias_delta != 0.0
            && let Some(target) = creature
                .neurons
                .iter_mut()
                .find(|n| n.uuid == consumer.uuid)
        {
            target.bias += consumer.bias_delta;
        }
    }
    let mut index = 0;
    creature.synapses.retain(|_| {
        index += 1;
        !dropped[index - 1]
    });
    remove_with_orphan_cascade(creature, &uuid);
}

/// Bypass each hidden neuron whose squash is proven linear on the caller's `ranges` (Issue #906), in listing order.
///
/// Regions (on the preactivation interval widened by the `f32` rounding margin):
/// ABSOLUTE with low > 0 (`k = 1`) or high < 0 (`k = -1`); RELU with low > 0; SELU
/// with low > 0 and high at or below `SELU_PREACTIVATION_CAP` (709, where the scorer
/// holds the input; `k = SELU_LAMBDA`); LEAKY_RELU with high < 0 (`k = LEAKY_RELU_ALPHA`);
/// HARD_TANH within `[-1, 1]`. `k` times both ends must stay inside the squash's
/// output range so the limit clamp never acts.
///
/// Guards: the neuron is hidden, not frozen, with untyped unfrozen inward edges
/// from observations or earlier unfrozen neurons, and untyped unfrozen outward
/// edges to later, unfrozen, hidden or output consumers that are neither aggregate
/// nor discontinuous, one edge per consumer. Every source must be measured, a
/// weight finite, and the magnitude sum within `f32`. A composition that is zero or
/// non-finite, a consumer bias that would overflow, a hidden consumer left with no
/// inward edge, or more added synapses than removed declines the bypass. An
/// existing untyped edge is merged into; an exact zero drops it (Issue #908).
///
/// The result is a candidate: core scores nothing, and the caller keeps it only on a
/// strictly higher paired authoritative score.
///
/// # Errors
/// [`AffineSquashError::InvalidRange`] for an invalid range;
/// [`AffineSquashError::InvalidCreature`] when the creature does not compile;
/// [`AffineSquashError::FrozenTopology`] when the result would break the
/// frozen-topology rule against the input.
pub fn bypass_affine_squashes(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<AffineSquashBypass, AffineSquashError> {
    validate_observed_ranges(creature, ranges).map_err(AffineSquashError::InvalidRange)?;
    compile_creature(creature)
        .map_err(|error| AffineSquashError::InvalidCreature(error.to_string()))?;
    let mut result = creature.clone();
    let candidates: Vec<String> = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .filter(|n| {
            n.squash
                .as_deref()
                .and_then(|name| parse_squash_name(name).ok())
                .is_some_and(is_affine_capable)
        })
        .map(|n| n.uuid.clone())
        .collect();
    let mut bypassed = Vec::new();
    let mut next = 0;
    while next < candidates.len() {
        // One lookup serves every candidate until a bypass changes the creature.
        let found = {
            let lookup = Lookup::new(&result);
            (next..candidates.len()).find_map(|at| {
                let &index = lookup.positions.get(candidates[at].as_str())?;
                plan_for(&result, ranges, &lookup, index).map(|plan| (at, plan))
            })
        };
        let Some((at, plan)) = found else {
            break;
        };
        bypassed.push(BypassedAffineSquash {
            uuid: candidates[at].clone(),
            squash: plan.squash,
            scale: plan.scale,
        });
        apply(&mut result, &plan);
        next = at + 1;
    }
    if !bypassed.is_empty() {
        sort_synapses_canonically(&mut result);
        result.prune_memetic();
        check_frozen_topology(creature, &result).map_err(AffineSquashError::FrozenTopology)?;
    }
    Ok(AffineSquashBypass {
        removed_neurons: creature.neurons.len() - result.neurons.len(),
        removed_synapses: creature.synapses.len() - result.synapses.len(),
        creature: result,
        bypassed,
    })
}
