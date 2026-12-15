//! Bypass a single-input MINIMUM / MAXIMUM neuron (Issue #905).
//!
//! A MINIMUM or MAXIMUM neuron with exactly one inward synapse has nothing to
//! take an extremum of: it computes the affine `w * x + b` of its one source
//! (`limit(f32(x) * f32(w) + f32(b))`, and the limit range is `+/-f32::MAX`, so a
//! finite value passes through). Such a neuron is a relay, and it is bypassed
//! into each consumer.
//!
//! **Exact rule.** With `w == 1`, `b == 0` (either sign) the relay's value is
//! `x * 1 + b`. With `b == -0` that is bit for bit `x` (`-0 + y = y` for every
//! `y`). With `b == +0` an `x` of `-0` becomes `+0`, which changes a consumer's
//! sum only when the accumulator holding the term is `-0`, i.e. when the term is
//! the consumer's sole one and the consumer's bias is `-0`. A relay edge that is
//! its consumer's only inward synapse also means no downstream term is
//! re-ordered and no edge collides, so rewiring it to the source in place
//! (slot, weight and role unchanged) leaves the consumer's sum with the same
//! bits. An exact bypass therefore admits any non-aggregate consumer, STEP and
//! BIPOLAR included. The domain is finite observations, as for
//! `compact_identity_chain`.
//!
//! **Candidate rule** ([`AggregateBypassScope::Candidates`]). Any other bypass
//! into an untyped sum consumer rounds differently: the edge takes weight
//! `f32(out * in)`, the consumer's bias gains `f32(out * b)` (see
//! [`compose_affine`]), an existing untyped edge from the same source is merged
//! into one (a merged weight of exactly zero drops the edge, never leaving a
//! zero-weight synapse, Issue #908; a hidden consumer that the cancellation
//! would leave with no inward synapse declines the bypass), and feeders left with no outward synapse go
//! through the canonical orphan cascade. Consumers whose output an ulp can flip
//! are left alone: IF, MINIMUM, MAXIMUM and every discontinuous squash. A back
//! edge (a consumer not listed after the neuron, or a source not listed before
//! it) is declined, and frozen structure is never touched.
//!
//! The result's synapses are re-sorted into canonical `(from, to, type)` order,
//! because retargeting an edge to an earlier source breaks the sorted list.
//!
//! Core scores nothing. A `Candidates` result that is not [`exact`] is kept by
//! the caller only on a strictly higher paired authoritative score, one paired
//! score for the whole batch.
//!
//! [`exact`]: AggregateBypass::exact

use std::collections::HashMap;
use std::fmt;

use crate::compact_constant_fold::{listing_positions, untyped};
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::creature::{CreatureExport, canonical_input_index, compile_creature, parse_squash_name};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::if_graft::sort_synapses_canonically;
use crate::squash::SquashType;

/// `weight` and `bias_delta` of an affine producer `scale * x + offset` composed into a consumer edge of weight `out_weight`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineComposition {
    /// The composed edge weight, `f32(out_weight * scale)`.
    pub weight: f64,
    /// The amount added to the consumer's bias, `f32(out_weight * offset)`.
    pub bias_delta: f64,
}

/// The one affine composition helper (Issue #905; Issue #906 reuses it).
///
/// Each factor is read as the scorer reads it (`f32`), the product is formed
/// exactly in `f64` and rounded once to `f32`. `None` when any input is
/// non-finite as `f32`, the composed weight is zero (a zero-weight synapse is
/// never created, Issue #908) or non-finite, or the bias delta is non-finite.
#[must_use]
pub fn compose_affine(out_weight: f64, scale: f64, offset: f64) -> Option<AffineComposition> {
    let (out, scale, offset) = (out_weight as f32, scale as f32, offset as f32);
    if !(out.is_finite() && scale.is_finite() && offset.is_finite()) {
        return None;
    }
    let weight = (f64::from(out) * f64::from(scale)) as f32;
    let bias_delta = (f64::from(out) * f64::from(offset)) as f32;
    if weight == 0.0 || !weight.is_finite() || !bias_delta.is_finite() {
        return None;
    }
    Some(AffineComposition {
        weight: f64::from(weight),
        bias_delta: f64::from(bias_delta),
    })
}

/// How much of the bypass family a call may apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AggregateBypassScope {
    /// Only bypasses proven bit-exact (safe contract).
    Exact,
    /// Also rounding-changing affine/identity bypasses into sum consumers; the caller keeps the result only on a strictly higher paired authoritative score.
    Candidates,
}

/// One bypassed neuron.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BypassedAggregate {
    /// UUID of the removed MINIMUM / MAXIMUM neuron.
    pub uuid: String,
    /// Whether this bypass is proven bit-exact.
    pub exact: bool,
}

/// Result of [`bypass_single_input_aggregates`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateBypass {
    /// The creature after the bypasses. Equal to the input when nothing changed.
    pub creature: CreatureExport,
    /// The bypassed neurons, in the order applied.
    pub bypassed: Vec<BypassedAggregate>,
    /// Input neuron count minus output neuron count.
    pub removed_neurons: usize,
    /// Input synapse count minus output synapse count.
    pub removed_synapses: usize,
}

impl AggregateBypass {
    /// `true` when at least one neuron was bypassed.
    #[must_use]
    pub fn changed(&self) -> bool {
        !self.bypassed.is_empty()
    }

    /// `true` when every bypass is bit-exact (also when there are none).
    #[must_use]
    pub fn exact(&self) -> bool {
        self.bypassed.iter().all(|entry| entry.exact)
    }
}

/// Why a bypass was refused.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AggregateBypassError {
    /// The creature does not compile.
    InvalidCreature(String),
    /// The bypass would break the frozen-topology rule against the input.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for AggregateBypassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::FrozenTopology(error) => {
                write!(f, "bypass would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for AggregateBypassError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(error) => Some(error),
            Self::InvalidCreature(_) => None,
        }
    }
}

/// A bypass chosen for one neuron.
struct Plan {
    /// Index of the neuron in the listing.
    neuron: usize,
    /// Indices of its outward synapses.
    outward: Vec<usize>,
    /// The source of its one inward synapse.
    source: String,
    /// `Some` for a candidate: the composition per outward synapse.
    composed: Option<Vec<AffineComposition>>,
}

pub(crate) fn squash_of(creature: &CreatureExport, index: usize) -> Option<SquashType> {
    match creature.neurons[index].squash.as_deref() {
        None => Some(SquashType::Identity),
        Some(name) => parse_squash_name(name).ok(),
    }
}

/// Per-pass indices over one creature, so `plan_for` never scans all synapses.
pub(crate) struct Lookup<'a> {
    /// Listing position by neuron UUID.
    pub(crate) positions: HashMap<String, usize>,
    /// Synapse indices by `to_uuid`, in synapse order.
    inward: HashMap<&'a str, Vec<usize>>,
    /// Synapse indices by `from_uuid`, in synapse order.
    outward: HashMap<&'a str, Vec<usize>>,
}

impl<'a> Lookup<'a> {
    pub(crate) fn new(creature: &'a CreatureExport) -> Self {
        let mut inward: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut outward: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, synapse) in creature.synapses.iter().enumerate() {
            inward.entry(synapse.to_uuid.as_str()).or_default().push(i);
            outward
                .entry(synapse.from_uuid.as_str())
                .or_default()
                .push(i);
        }
        Self {
            positions: listing_positions(creature),
            inward,
            outward,
        }
    }

    pub(crate) fn inward_of(&self, uuid: &str) -> &[usize] {
        self.inward.get(uuid).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn outward_of(&self, uuid: &str) -> &[usize] {
        self.outward.get(uuid).map_or(&[], Vec::as_slice)
    }
}

/// The bypass available for the neuron at `index`, if any, under `scope`.
fn plan_for(
    creature: &CreatureExport,
    lookup: &Lookup<'_>,
    index: usize,
    scope: AggregateBypassScope,
) -> Option<Plan> {
    let a = &creature.neurons[index];
    if a.neuron_type != "hidden" || a.frozen == Some(true) {
        return None;
    }
    if !matches!(
        parse_squash_name(a.squash.as_deref()?).ok()?,
        SquashType::Minimum | SquashType::Maximum
    ) {
        return None;
    }
    let positions = &lookup.positions;
    let [inward] = *lookup.inward_of(&a.uuid) else {
        return None;
    };
    let input = &creature.synapses[inward];
    if input.frozen == Some(true) || input.from_uuid == a.uuid {
        return None;
    }
    let source = &input.from_uuid;
    if canonical_input_index(source).is_none() {
        let &from = positions.get(source.as_str())?;
        if from >= index || creature.neurons[from].frozen == Some(true) {
            return None;
        }
    }
    let outward: Vec<usize> = lookup.outward_of(&a.uuid).to_vec();
    if outward.is_empty() {
        return None;
    }
    let mut consumers = Vec::with_capacity(outward.len());
    for &o in &outward {
        let synapse = &creature.synapses[o];
        let &c = positions.get(synapse.to_uuid.as_str())?;
        let consumer = &creature.neurons[c];
        if synapse.frozen == Some(true)
            || c <= index
            || consumer.frozen == Some(true)
            || !matches!(consumer.neuron_type.as_str(), "hidden" | "output")
            || squash_of(creature, c)?.is_aggregate()
        {
            return None;
        }
        consumers.push(c);
    }
    let weight = input.weight as f32;
    let bias = a.bias as f32;
    if !weight.is_finite() || !bias.is_finite() {
        return None;
    }

    let exact = weight == 1.0
        && bias == 0.0
        && outward.iter().zip(&consumers).all(|(_, &c)| {
            let consumer = &creature.neurons[c];
            lookup.inward_of(&consumer.uuid).len() == 1
                && (bias.to_bits() == (-0.0f32).to_bits()
                    || (consumer.bias as f32).to_bits() != (-0.0f32).to_bits())
        });
    if exact {
        return Some(Plan {
            neuron: index,
            outward,
            source: source.clone(),
            composed: None,
        });
    }
    if scope != AggregateBypassScope::Candidates {
        return None;
    }

    let mut composed = Vec::with_capacity(outward.len());
    for (position, (&o, &c)) in outward.iter().zip(&consumers).enumerate() {
        let synapse = &creature.synapses[o];
        let consumer = &creature.neurons[c];
        // One edge per consumer keeps each merge independent.
        if consumers[..position].contains(&c)
            || !untyped(synapse)
            || squash_of(creature, c)?.is_discontinuous()
        {
            return None;
        }
        let composition = compose_affine(synapse.weight, input.weight, a.bias)?;
        if !(f64::from(consumer.bias as f32) + composition.bias_delta).is_finite()
            || !((consumer.bias + composition.bias_delta) as f32).is_finite()
        {
            return None;
        }
        for &i in lookup.inward_of(&consumer.uuid) {
            let other = &creature.synapses[i];
            if i == o || other.from_uuid != *source {
                continue;
            }
            if !untyped(other) {
                return None;
            }
            let merged = (f64::from(other.weight as f32) + composition.weight) as f32;
            if !merged.is_finite() {
                return None;
            }
            // An exact cancellation drops both edges into the consumer. A hidden
            // consumer with no other inward edge would be left with none, which is
            // not a valid hidden neuron, so the bypass is declined.
            if merged == 0.0
                && consumer.neuron_type == "hidden"
                && lookup.inward_of(&consumer.uuid).len() == 2
            {
                return None;
            }
        }
        composed.push(composition);
    }
    Some(Plan {
        neuron: index,
        outward,
        source: source.clone(),
        composed: Some(composed),
    })
}

/// Apply `plan` to `creature`.
fn apply(creature: &mut CreatureExport, plan: &Plan) {
    let uuid = creature.neurons[plan.neuron].uuid.clone();
    let mut dropped = vec![false; creature.synapses.len()];
    match &plan.composed {
        None => {
            for &o in &plan.outward {
                creature.synapses[o].from_uuid.clone_from(&plan.source);
            }
        }
        Some(composed) => {
            for (&o, composition) in plan.outward.iter().zip(composed) {
                let consumer = creature.synapses[o].to_uuid.clone();
                let existing = (0..creature.synapses.len()).find(|&i| {
                    i != o
                        && !dropped[i]
                        && creature.synapses[i].to_uuid == consumer
                        && creature.synapses[i].from_uuid == plan.source
                });
                if let Some(e) = existing {
                    let merged =
                        (f64::from(creature.synapses[e].weight as f32) + composition.weight) as f32;
                    creature.synapses[e].weight = f64::from(merged);
                    // Exact cancellation: no zero-weight synapse (Issue #908).
                    dropped[e] = merged == 0.0;
                    dropped[o] = true;
                } else {
                    creature.synapses[o].from_uuid.clone_from(&plan.source);
                    creature.synapses[o].weight = composition.weight;
                }
                if composition.bias_delta != 0.0
                    && let Some(target) = creature.neurons.iter_mut().find(|n| n.uuid == consumer)
                {
                    target.bias += composition.bias_delta;
                }
            }
        }
    }
    let mut index = 0;
    creature.synapses.retain(|_| {
        index += 1;
        !dropped[index - 1]
    });
    remove_with_orphan_cascade(creature, &uuid);
}

/// Bypass every single-input MINIMUM / MAXIMUM hidden neuron that `scope`
/// admits (Issue #905), first eligible neuron in listing order each pass, until
/// none is left.
///
/// With nothing eligible the creature is returned unchanged. The result of a
/// `Candidates` scope that is not [`AggregateBypass::exact`] is a candidate for
/// the caller to score.
///
/// # Errors
/// [`AggregateBypassError::InvalidCreature`] when the creature does not compile;
/// [`AggregateBypassError::FrozenTopology`] when the result would break the
/// frozen-topology rule against the input.
pub fn bypass_single_input_aggregates(
    creature: &CreatureExport,
    scope: AggregateBypassScope,
) -> Result<AggregateBypass, AggregateBypassError> {
    compile_creature(creature)
        .map_err(|error| AggregateBypassError::InvalidCreature(error.to_string()))?;
    let mut result = creature.clone();
    let mut bypassed = Vec::new();
    // Each pass is O(N + S); the number of passes is the number of bypasses plus one.
    loop {
        let plan = {
            let lookup = Lookup::new(&result);
            (0..result.neurons.len()).find_map(|i| plan_for(&result, &lookup, i, scope))
        };
        let Some(plan) = plan else {
            break;
        };
        bypassed.push(BypassedAggregate {
            uuid: result.neurons[plan.neuron].uuid.clone(),
            exact: plan.composed.is_none(),
        });
        apply(&mut result, &plan);
    }
    if !bypassed.is_empty() {
        // Retargeting an edge to an earlier source can leave the list out of
        // `(from, to, type)` order, which `creature_validate` rule 25 rejects.
        sort_synapses_canonically(&mut result);
        result.prune_memetic();
        check_frozen_topology(creature, &result).map_err(AggregateBypassError::FrozenTopology)?;
    }
    Ok(AggregateBypass {
        removed_neurons: creature.neurons.len() - result.neurons.len(),
        removed_synapses: creature.synapses.len() - result.synapses.len(),
        creature: result,
        bypassed,
    })
}
