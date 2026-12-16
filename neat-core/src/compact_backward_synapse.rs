//! Backward-synapse removal for a creature outside a feedback loop (Issue #779).
//!
//! Ports NEAT-AI `removeBackwardSynapses`
//! (`src/compact/RemoveBackwardSynapses.ts`, pinned revision
//! `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`, TypeScript step 7 of
//! `buildSafeCompact`). A synapse is **backward** when both ends are listed
//! neurons and the source is listed strictly after the target. The comparison is
//! strict, so a self loop is not backward and is kept, and an observation input
//! (not listed) is never a backward source.
//!
//! # Why the removal is exact
//!
//! The caller declares `feedback_loop: false`, that is stateless activation:
//! each record starts from a reset network, as `loss.rs` packed scoring does.
//! A backward edge reads its source's slot before the source has been computed
//! in that pass, which on a reset network is `0`. Removing a `w * 0` term from a
//! summed pre-activation changes nothing.
//!
//! # Guards
//!
//! Three deliberate departures from TypeScript keep an edge the removal argument
//! does not cover:
//!
//! 1. **Aggregate or unknown target.** MAXIMUM, MINIMUM and IF read
//!    each input on its own, so a removed `0` input still changes the result
//!    (`MAXIMUM(-1, 0)` is `0`, `MAXIMUM(-1)` is `-1`). A target whose squash is
//!    missing or unparsable is kept for the same reason: nothing proves it sums.
//! 2. **Non-finite weight.** `inf * 0` is `NaN`, so the term is not a zero
//!    contribution and removing it would hide a defect rather than preserve it.
//! 3. **Last inbound of an output.** An output neuron keeps a structural
//!    inbound, the same rule [`crate::compact_zero_weight::prune_zero_weight_synapses`]
//!    applies (TypeScript `Creature.fix()` expects one). When every inbound of
//!    an output is a removable back edge, the first in listing order is kept.
//!
//! The memetic record is trimmed with [`CreatureExport::prune_memetic`].

use std::collections::{HashMap, HashSet};

use crate::compact_constant_fold::listing_positions;
use crate::creature::{CreatureExport, parse_squash_name};

/// Result of [`remove_backward_synapses`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackwardSynapseRemoval {
    /// The creature after the pass. Equal to the input when nothing was removed.
    pub creature: CreatureExport,
    /// Backward synapses removed.
    pub removed_synapses: usize,
}

impl BackwardSynapseRemoval {
    /// `true` when at least one synapse was removed.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.removed_synapses > 0
    }
}

/// Remove the backward synapses the stateless-activation argument covers. See
/// the module docs for the rule and the three guards.
///
/// The order of the surviving synapses is unchanged. On a no-op the returned
/// creature is a clone of the input.
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, remove_backward_synapses};
///
/// let neuron = |kind: &str, uuid: &str| NeuronExport {
///     id: None,
///     neuron_type: kind.to_string(),
///     uuid: uuid.to_string(),
///     bias: 0.0,
///     squash: Some("IDENTITY".to_string()),
///     tags: None,
///     frozen: None,
/// };
/// let edge = |from: &str, to: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: to.to_string(),
///     weight,
///     synapse_type: None,
///     frozen: None,
/// };
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![neuron("hidden", "h0"), neuron("hidden", "h1"), neuron("output", "output-0")],
///     synapses: vec![
///         edge("input-0", "h0", 1.0),
///         edge("h0", "h1", 0.5),
///         edge("h1", "h0", 0.25), // h1 is listed after h0: backward
///         edge("h1", "output-0", 1.0),
///     ],
///     semantic_version: None,
///     forward_only: false,
///     memetic: None,
/// };
/// let result = remove_backward_synapses(&creature);
/// assert_eq!(result.removed_synapses, 1);
/// assert_eq!(result.creature.synapses.len(), 3);
/// ```
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// rewrite that would break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
#[must_use]
pub fn remove_backward_synapses(creature: &CreatureExport) -> BackwardSynapseRemoval {
    crate::compact_creature::frozen_direct_infallible(creature, None, |_| {
        remove_backward_synapses_unchecked(creature)
    })
}

/// [`remove_backward_synapses`] without the direct-call frozen check, for
/// compaction, which narrows under its own gate (Issue #964).
pub(crate) fn remove_backward_synapses_unchecked(
    creature: &CreatureExport,
) -> BackwardSynapseRemoval {
    let position = listing_positions(creature);
    let squash_sums: HashMap<&str, bool> = creature
        .neurons
        .iter()
        .map(|neuron| {
            let sums = neuron
                .squash
                .as_deref()
                .and_then(|name| parse_squash_name(name).ok())
                .is_some_and(|squash| !squash.is_aggregate());
            (neuron.uuid.as_str(), sums)
        })
        .collect();
    let outputs: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "output")
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    let mut remove: Vec<bool> = creature
        .synapses
        .iter()
        .map(|synapse| {
            let (Some(from), Some(to)) = (
                position.get(synapse.from_uuid.as_str()),
                position.get(synapse.to_uuid.as_str()),
            ) else {
                return false;
            };
            from > to
                && synapse.weight.is_finite()
                && squash_sums
                    .get(synapse.to_uuid.as_str())
                    .copied()
                    .unwrap_or(false)
        })
        .collect();

    // Keep the first removable inbound of an output that would be left with none.
    for output in &outputs {
        let inbound: Vec<usize> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, synapse)| synapse.to_uuid == *output)
            .map(|(index, _)| index)
            .collect();
        if !inbound.is_empty() && inbound.iter().all(|&index| remove[index]) {
            remove[inbound[0]] = false;
        }
    }

    let removed_synapses = remove.iter().filter(|&&flag| flag).count();
    if removed_synapses == 0 {
        return BackwardSynapseRemoval {
            creature: creature.clone(),
            removed_synapses,
        };
    }

    let mut pruned = creature.clone();
    pruned.synapses = creature
        .synapses
        .iter()
        .zip(&remove)
        .filter(|(_, flag)| !**flag)
        .map(|(synapse, _)| synapse.clone())
        .collect();
    pruned.prune_memetic();
    BackwardSynapseRemoval {
        creature: pruned,
        removed_synapses,
    }
}

impl crate::compact_creature::DirectRewrite for BackwardSynapseRemoval {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            removed_synapses: 0,
        }
    }
}
