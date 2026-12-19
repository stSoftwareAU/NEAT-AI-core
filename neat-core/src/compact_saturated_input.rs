//! Dropping an input that cannot change a saturated squash (Issue #904).
//!
//! A STEP, BIPOLAR, hard tanh, ReLU or ReLU6 neuron whose preactivation lies on
//! one flat side of its squash for every record gives one constant. An inward
//! synapse can be removed when the preactivation without it still lies on a flat
//! side and gives the same constant. The proof is the Issue #900 machinery,
//! `flat_constant` (in `compact_flat_squash.rs`), run on the full inward set and
//! again on each trial subset, so the dropped neuron's activation is the same
//! `f32` constant bit for bit before and after: the rewrite is exact wherever
//! the evidence holds.
//!
//! A drop whose proof used a caller [`ObservedRange`] is corpus-dependent: the
//! caller keeps it only on a strictly higher paired authoritative score. A drop
//! proven from squash and constant bounds alone is globally exact. Core scans no
//! corpus and scores nothing, and this is not part of the Safe compaction
//! pipeline.

use std::fmt;

use crate::compact_constant_fold::untyped;
use crate::compact_creature::{frozen_neuron_set, pinned_by_frozen};
use crate::compact_flat_squash::flat_constant;
use crate::compact_observed_range::{
    ObservedRange, ObservedRangeError, listed_positions, validate_observed_ranges,
};
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::compact_tags::CompactionTags;
use crate::creature::{CreatureExport, SynapseExport, compile_creature, parse_squash_name};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::squash::SquashType;

/// One inward synapse removed from a saturated neuron.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedSaturatedInput {
    /// The source of the removed synapse.
    pub from_uuid: String,
    /// The saturated neuron it fed.
    pub to_uuid: String,
    /// Whether the proof read a caller [`ObservedRange`] for any of the neuron's inputs.
    pub corpus_dependent: bool,
}

/// The result of [`drop_saturated_inputs`].
#[derive(Debug, Clone, PartialEq)]
pub struct SaturatedInputDrop {
    /// The rewritten creature; a clone of the input when nothing was dropped.
    pub creature: CreatureExport,
    /// The removed synapses, in creature synapse order.
    pub dropped: Vec<DroppedSaturatedInput>,
    /// Neurons removed by the orphan cascade.
    pub removed_neurons: usize,
}

impl SaturatedInputDrop {
    /// Whether any synapse was dropped.
    pub fn changed(&self) -> bool {
        !self.dropped.is_empty()
    }

    /// Whether any drop relied on a caller range.
    pub fn corpus_dependent(&self) -> bool {
        self.dropped.iter().any(|d| d.corpus_dependent)
    }

    /// Whether the caller must score the candidate before keeping it.
    pub fn requires_scoring(&self) -> bool {
        self.changed() && self.corpus_dependent()
    }
}

/// Why an input drop was refused.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SaturatedInputError {
    /// A range names an unknown neuron, is non-finite or reversed, or repeats a uuid.
    InvalidRange(ObservedRangeError),
    /// The creature does not compile.
    InvalidCreature(String),
    /// The drop would break the frozen-topology rule against the input.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for SaturatedInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange(error) => write!(f, "invalid range: {error}"),
            Self::InvalidCreature(message) => write!(f, "invalid creature: {message}"),
            Self::FrozenTopology(error) => {
                write!(f, "input drop would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for SaturatedInputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRange(error) => Some(error),
            Self::FrozenTopology(error) => Some(error),
            Self::InvalidCreature(_) => None,
        }
    }
}

/// The synapses whose index is not in `drops`, in order.
///
/// One monotonic pass: synapse indices ascend and `drops` is sorted, so each
/// drop is met in order (Issue #1031). A repeated index is consumed whole, so a
/// repeat can never stall the cursor and retain a later drop. Through
/// `drop_saturated_inputs` indices are distinct, because `compile_creature`
/// refuses two listed neurons sharing a uuid (Issue #1038); the repeat case is
/// kept covered by testing this helper directly.
pub(crate) fn retain_undropped(
    synapses: &[SynapseExport],
    drops: impl IntoIterator<Item = usize>,
) -> Vec<SynapseExport> {
    let mut pending = drops.into_iter().peekable();
    synapses
        .iter()
        .enumerate()
        .filter(|&(i, _)| {
            let mut dropped = false;
            while pending.next_if_eq(&i).is_some() {
                dropped = true;
            }
            !dropped
        })
        .map(|(_, s)| s.clone())
        .collect()
}

/// The squash types whose flat sides allow a drop, as a closed set.
fn is_piecewise_flat(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::Relu
            | SquashType::Relu6
            | SquashType::HardTanh
            | SquashType::Step
            | SquashType::Bipolar
    )
}

/// Drop inward synapses that cannot change a saturated STEP, BIPOLAR, hard tanh,
/// ReLU or ReLU6 neuron (Issue #904).
///
/// For each hidden or output neuron with an eligible squash, two or more untyped
/// inward synapses and no frozen mark, the full inward set must be proven flat
/// by the Issue #900 proof: ReLU at or below 0, ReLU6 at or below 0 or at or
/// above 6, HARD_TANH at or below -1 or at or above 1, STEP and BIPOLAR at or
/// below 0 or strictly above 0, each with the `f32` rounding margin and a
/// finite, agreeing constant on every scorer path. Then, in synapse order, each
/// synapse is dropped when the remaining inward set still proves flat with the
/// same constant bit for bit. At least one inward synapse is always kept. A
/// synapse that is frozen, or touches a frozen neuron, is never dropped.
///
/// A hidden or constant source left with no outward synapse by the drops is
/// removed with its orphaned feeders through the canonical cascade, and the
/// memetic record is cleared. With nothing to drop the creature is returned
/// unchanged. The result is a candidate: see [`SaturatedInputDrop::requires_scoring`].
///
/// # Errors
/// [`SaturatedInputError::InvalidRange`] for a range that names an unknown
/// neuron, is non-finite or reversed, or repeats a uuid;
/// [`SaturatedInputError::InvalidCreature`] when the creature does not compile;
/// and [`SaturatedInputError::FrozenTopology`] when the result would break the
/// frozen-topology rule against the input (a cascade reaching frozen structure).
pub fn drop_saturated_inputs(
    creature: &CreatureExport,
    ranges: &[ObservedRange],
) -> Result<SaturatedInputDrop, SaturatedInputError> {
    validate_observed_ranges(creature, ranges).map_err(SaturatedInputError::InvalidRange)?;
    compile_creature(creature)
        .map_err(|error| SaturatedInputError::InvalidCreature(error.to_string()))?;

    let positions = listed_positions(creature);
    let tags = CompactionTags::default();
    let frozen = frozen_neuron_set(creature, &tags);

    // (synapse index, corpus dependent), in the order found.
    let mut drops: Vec<(usize, bool)> = Vec::new();
    for (index, neuron) in creature.neurons.iter().enumerate() {
        if (neuron.neuron_type != "hidden" && neuron.neuron_type != "output")
            || frozen.contains(neuron.uuid.as_str())
        {
            continue;
        }
        let Some(squash) = neuron
            .squash
            .as_deref()
            .and_then(|name| parse_squash_name(name).ok())
            .filter(|&squash| is_piecewise_flat(squash))
        else {
            continue;
        };
        let inward: Vec<(usize, &SynapseExport)> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.to_uuid == neuron.uuid)
            .collect();
        if inward.len() < 2 || inward.iter().any(|(_, s)| !untyped(s)) {
            continue;
        }
        let all: Vec<&SynapseExport> = inward.iter().map(|&(_, s)| s).collect();
        let Some(value) = flat_constant(creature, ranges, &positions, index, squash, &all) else {
            continue;
        };
        let corpus_dependent = inward
            .iter()
            .any(|(_, s)| ranges.iter().any(|r| r.uuid == s.from_uuid));
        let mut kept = inward.clone();
        for &(synapse_index, candidate) in &inward {
            if kept.len() < 2 {
                break;
            }
            if pinned_by_frozen(&tags, &frozen, candidate) {
                continue;
            }
            let trial: Vec<&SynapseExport> = kept
                .iter()
                .filter(|&&(i, _)| i != synapse_index)
                .map(|&(_, s)| s)
                .collect();
            let same = flat_constant(creature, ranges, &positions, index, squash, &trial)
                .is_some_and(|v| v.to_bits() == value.to_bits());
            if same {
                kept.retain(|&(i, _)| i != synapse_index);
                drops.push((synapse_index, corpus_dependent));
            }
        }
    }

    if drops.is_empty() {
        return Ok(SaturatedInputDrop {
            creature: creature.clone(),
            dropped: Vec::new(),
            removed_neurons: 0,
        });
    }
    drops.sort_by_key(|&(i, _)| i);

    let dropped: Vec<DroppedSaturatedInput> = drops
        .iter()
        .map(|&(i, corpus_dependent)| DroppedSaturatedInput {
            from_uuid: creature.synapses[i].from_uuid.clone(),
            to_uuid: creature.synapses[i].to_uuid.clone(),
            corpus_dependent,
        })
        .collect();

    let mut candidate = creature.clone();
    candidate.synapses = retain_undropped(&creature.synapses, drops.iter().map(|&(d, _)| d));

    let before = candidate.neurons.len();
    let mut seen: Vec<&str> = Vec::new();
    for entry in &dropped {
        let uuid = entry.from_uuid.as_str();
        if seen.contains(&uuid) {
            continue;
        }
        seen.push(uuid);
        let removable = candidate
            .neurons
            .iter()
            .any(|n| n.uuid == uuid && (n.neuron_type == "hidden" || n.neuron_type == "constant"));
        let has_outward = candidate.synapses.iter().any(|s| s.from_uuid == uuid);
        if removable && !has_outward {
            remove_with_orphan_cascade(&mut candidate, uuid);
        }
    }
    let removed_neurons = before - candidate.neurons.len();
    // Removals invalidate the memetic record.
    candidate.memetic = None;

    check_frozen_topology(creature, &candidate).map_err(SaturatedInputError::FrozenTopology)?;
    Ok(SaturatedInputDrop {
        creature: candidate,
        dropped,
        removed_neurons,
    })
}
