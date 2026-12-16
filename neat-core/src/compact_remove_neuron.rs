//! Bias-fold removal of one hidden neuron, from `compactUnused` (Issue #778).
//!
//! Ports the bias-fold branch of NEAT-AI `removeNeuron`
//! (`src/compact/CompactUnused.ts`) together with the `removeHiddenNeuron`
//! surgery it ends with (`src/compact/OrphanedNeuronCleanup.ts`). The caller
//! nominates a hidden (or constant) neuron and the activation to fold in — in
//! TypeScript, the mean of the neuron's traced activations. Every outward
//! synapse `s` then moves `s.weight * activation` into its target's bias, the
//! neuron and all its synapses go, and any hidden or constant feeder left with
//! no outward synapse is removed in cascade.
//!
//! The rewrite is **approximate**: it is exact only while the removed neuron's
//! activation equals the folded constant, which a trace mean does not promise.
//! That holds for every target the function accepts, because every squash
//! whose result is not `squash(sum + bias)` is refused (see below).
//!
//! The TypeScript guards are kept, except one deliberate post-migration
//! change (Issue #908):
//!
//! - every new bias is computed first and, if any is non-finite, nothing is
//!   applied and the creature is left unchanged (`Ok(None)`, TypeScript's
//!   `false`);
//! - TypeScript reconnected a target left with fewer than two inbound
//!   synapses from a random input at **weight 0.0**. That manufactured
//!   zero-weight synapses, so it is gone: a *hidden* target left with no
//!   inbound edge reads `squash(bias)` on every record — a constant wearing a
//!   hidden's clothes — and is converted to one at its exact `f32` value,
//!   moved into the constants section; an output target needs no inbound edge
//!   and is left alone. No draw is taken, and no zero edge is made;
//! - the memetic record is cleared on removal, as `removeHiddenNeuron` does.
//!
//! What stays with the caller, or is refused here:
//!
//! - collecting the trace statistics, the shuffle and the newborn-grace tag are
//!   caller policy. The choice of neuron is ported as
//!   [`crate::compact_unused_choice::choose_unused_neuron`]; this function only
//!   rewrites;
//! - the **constant branch**: when any outward target is an `IF`, `MINIMUM`
//!   or `MAXIMUM` neuron (the aggregates whose names core still parses;
//!   `HYPOT` and `HYPOTv2` are unknown names since Issue #830, and `MEAN`
//!   since Issue #977, and take the bias fold like any other unknown squash),
//!   TypeScript rewires through a
//!   reusable constant neuron keyed on the
//!   `compact-unity-slot` neuron tag.
//!   [`crate::creature::NeuronExport`] carries no tags, so this function still
//!   refuses that branch with [`RemoveNeuronError::ConstantBranchNotPorted`]
//!   rather than approximating it. The branch is ported in
//!   [`crate::compact_unity_constant::remove_neuron`], which takes the caller's
//!   slot tags and calls this function for every other case.

use std::collections::{HashMap, HashSet};

use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, parse_squash_name, validate_creature_width,
};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology, has_frozen};
use crate::if_graft::sort_synapses_canonically;
use crate::prune_cleanup::zero_inward_activation;
use crate::squash::SquashType;

/// Why [`remove_neuron_by_bias_fold`] refused its arguments.
#[derive(Debug, Clone, PartialEq)]
pub enum RemoveNeuronError {
    /// The creature fails [`validate_creature_width`]; with no inputs the
    /// fold has no input to re-source an outward synapse from.
    InvalidWidth {
        /// The width rule's message.
        reason: String,
    },
    /// No neuron in `creature.neurons` has this UUID.
    UnknownNeuron {
        /// The UUID asked for.
        uuid: String,
    },
    /// The neuron is not hidden or constant, so it cannot be removed.
    NotRemovable {
        /// The neuron's UUID.
        uuid: String,
        /// Its type.
        neuron_type: String,
    },
    /// An outward target needs TypeScript's constant-neuron branch. This
    /// function refuses it, because that branch is keyed on neuron tags core
    /// does not carry; [`crate::compact_unity_constant::remove_neuron`] runs it
    /// with the caller's slot tags.
    ConstantBranchNotPorted {
        /// The target whose squash needs that branch.
        target: String,
    },
    /// An outward synapse names a target that is not in `creature.neurons`.
    DanglingTarget {
        /// The missing target UUID.
        target: String,
    },
    /// The removal would break the frozen-topology rule against the input
    /// (Issue #964): a frozen neuron removed or changed, or a synapse touching
    /// it, or a frozen synapse, removed.
    FrozenTopology(FrozenTopologyError),
}

impl std::fmt::Display for RemoveNeuronError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RemoveNeuronError::InvalidWidth { reason } => write!(f, "{reason}"),
            RemoveNeuronError::UnknownNeuron { uuid } => {
                write!(f, "No neuron with UUID {uuid}")
            }
            RemoveNeuronError::NotRemovable { uuid, neuron_type } => write!(
                f,
                "Neuron {uuid} is of type {neuron_type}; only hidden or constant neurons are removed"
            ),
            RemoveNeuronError::ConstantBranchNotPorted { target } => write!(
                f,
                "Target {target} needs the constant-neuron branch of removeNeuron, which remove_neuron_by_bias_fold does not take; use remove_neuron"
            ),
            RemoveNeuronError::DanglingTarget { target } => {
                write!(f, "Outward synapse targets unknown neuron {target}")
            }
            RemoveNeuronError::FrozenTopology(error) => {
                write!(f, "Removal would break the frozen topology: {error}")
            }
        }
    }
}

impl std::error::Error for RemoveNeuronError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RemoveNeuronError::FrozenTopology(error) => Some(error),
            _ => None,
        }
    }
}

/// Refuse `result` when it breaks the frozen-topology rule against `input`
/// (Issue #964); an input with nothing frozen is admitted without a check.
fn admit_frozen(input: &CreatureExport, result: &CreatureExport) -> Result<(), RemoveNeuronError> {
    if !has_frozen(input) {
        return Ok(());
    }
    check_frozen_topology(input, result).map_err(RemoveNeuronError::FrozenTopology)
}

/// Whether `removeNeuron` sends a target with this squash down the constant
/// branch: it does for every squash whose TypeScript activation defines
/// `propagate`. Those are exactly the aggregates, so the set is read from
/// [`SquashType::is_aggregate`], the single home of that rule (Issue #446),
/// rather than restated here: a fifth aggregate is refused without an edit.
/// `neat-core/tests/golden/compact_legacy_metadata.json` records TypeScript
/// taking that branch for each of the six at the frozen revision, and
/// `neat-core/tests/compact_remove_neuron.rs` sweeps every aggregate core can
/// still parse. A name core cannot parse is not an aggregate.
fn needs_constant_branch(squash: Option<&str>) -> bool {
    squash
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(SquashType::is_aggregate)
}

/// Remove `uuid`, folding `activation` into the biases of its targets.
///
/// Issue #908: the TypeScript zero-weight reconnect is gone. A *hidden*
/// target left with no inbound edge is converted to a constant carrying the
/// exact `f32` activation the runtime already read for it
/// (`zero_inward_activation`, which mirrors `CompiledNetwork::activate`
/// for a neuron with no synapses), so the rewrite stays bit-exact for every
/// squash; an output target needs no inbound edge and is left alone. When a
/// target's squash does not parse or its folded value is non-finite, nothing
/// is applied and `Ok(None)` keeps the valid original.
///
/// Returns `Ok(Some(creature))` after a removal and `Ok(None)` when a folded
/// bias would be non-finite or a stranded target has no exact constant
/// representation, in which case nothing changed. The input is never
/// modified.
///
/// # Errors
///
/// [`RemoveNeuronError::InvalidWidth`] when [`validate_creature_width`]
/// refuses the creature, [`RemoveNeuronError::UnknownNeuron`],
/// [`RemoveNeuronError::NotRemovable`]
/// for an input or output, [`RemoveNeuronError::DanglingTarget`] for an
/// outward synapse into no listed neuron, and
/// [`RemoveNeuronError::ConstantBranchNotPorted`] for an
/// `IF`/`MINIMUM`/`MAXIMUM` target (a `HYPOT`/`HYPOTv2` name is unknown
/// since Issue #830, and `MEAN` since Issue #977, so it takes the bias fold
/// instead).
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, remove_neuron_by_bias_fold};
///
/// let neuron = |kind: &str, uuid: &str, bias: f64| NeuronExport {
///     id: None,
///     neuron_type: kind.to_string(),
///     uuid: uuid.to_string(),
///     bias,
///     squash: Some("IDENTITY".to_string()),
///     tags: None,
///     frozen: None,
/// };
/// let synapse = |from: &str, to: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: to.to_string(),
///     weight,
///     synapse_type: None,
///     frozen: None,
/// };
/// let creature = CreatureExport {
///     input: 2,
///     output: 1,
///     neurons: vec![neuron("hidden", "hidden-0", 0.1), neuron("output", "output-0", 0.5)],
///     synapses: vec![
///         synapse("input-0", "hidden-0", 1.0),
///         synapse("hidden-0", "output-0", 0.3),
///     ],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
///
/// let removed = remove_neuron_by_bias_fold(&creature, "hidden-0", 0.5)
///     .unwrap()
///     .unwrap();
/// // 0.5 + 0.3 * 0.5; output-0 needs no inbound edge, and no zero-weight
/// // edge is manufactured (Issue #908).
/// assert_eq!(removed.neurons.len(), 1);
/// assert_eq!(removed.neurons[0].bias, 0.5 + 0.3 * 0.5);
/// assert!(removed.synapses.is_empty());
/// ```
pub fn remove_neuron_by_bias_fold(
    creature: &CreatureExport,
    uuid: &str,
    activation: f64,
) -> Result<Option<CreatureExport>, RemoveNeuronError> {
    let result = remove_neuron_by_bias_fold_unchecked(creature, uuid, activation)?;
    if let Some(folded) = &result {
        admit_frozen(creature, folded)?;
    }
    Ok(result)
}

/// [`remove_neuron_by_bias_fold`] without the frozen-topology check
/// (Issue #964), for the unity-constant removal, which runs it as a step and
/// is admitted by its own caller.
pub(crate) fn remove_neuron_by_bias_fold_unchecked(
    creature: &CreatureExport,
    uuid: &str,
    activation: f64,
) -> Result<Option<CreatureExport>, RemoveNeuronError> {
    validate_removal_request(creature, uuid)?;

    let position: HashMap<&str, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(position, neuron)| (neuron.uuid.as_str(), position))
        .collect();

    // TypeScript walks `outwardConnections`, which the runtime keeps sorted by
    // target index; inputs never receive synapses, so neuron order is enough.
    let mut outward: Vec<(usize, &SynapseExport)> = Vec::new();
    for synapse in creature.synapses.iter().filter(|s| s.from_uuid == uuid) {
        let Some(&target) = position.get(synapse.to_uuid.as_str()) else {
            return Err(RemoveNeuronError::DanglingTarget {
                target: synapse.to_uuid.clone(),
            });
        };
        outward.push((target, synapse));
    }
    outward.sort_by_key(|&(target, _)| target);

    if let Some(&(_, synapse)) = outward
        .iter()
        .find(|&&(target, _)| needs_constant_branch(creature.neurons[target].squash.as_deref()))
    {
        return Err(RemoveNeuronError::ConstantBranchNotPorted {
            target: synapse.to_uuid.clone(),
        });
    }

    let mut adjustments = Vec::with_capacity(outward.len());
    for &(target, synapse) in &outward {
        let new_bias = creature.neurons[target].bias + synapse.weight * activation;
        if !new_bias.is_finite() {
            return Ok(None);
        }
        adjustments.push((target, new_bias));
    }

    let mut result = creature.clone();
    for (target, new_bias) in adjustments {
        result.neurons[target].bias = new_bias;
    }

    // Issue #908: no zero-weight reconnect. A hidden target left with no
    // inbound edge reads `squash(bias)` on every record — a constant wearing
    // a hidden's clothes — so convert it to one at the exact f32 value the
    // runtime already read, moved into the constants section to keep rule 11.
    // Outputs need no inbound edge and are left alone. A target whose squash
    // does not parse or whose folded value is non-finite has no exact
    // constant representation: decline the whole removal and keep the valid
    // original.
    let mut conversions: Vec<(usize, f64)> = Vec::new();
    for &(target, synapse) in &outward {
        let inbound = result
            .synapses
            .iter()
            .filter(|existing| existing.to_uuid == synapse.to_uuid && existing.from_uuid != uuid)
            .count();
        if inbound > 0 {
            continue;
        }
        let neuron = &result.neurons[target];
        if neuron.neuron_type != "hidden" {
            continue;
        }
        let Some(squash) = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY")).ok()
        else {
            return Ok(None);
        };
        let value = f64::from(zero_inward_activation(squash, neuron.bias));
        if !value.is_finite() {
            return Ok(None);
        }
        conversions.push((target, value));
    }
    if !conversions.is_empty() {
        for (target, value) in &conversions {
            let neuron = &mut result.neurons[*target];
            neuron.neuron_type = "constant".to_string();
            neuron.squash = None;
            neuron.bias = *value;
        }
        // Constants precede hiddens (rule 11); the converted neuron moves to
        // the constants section and the synapse list re-sorts into the new
        // index order.
        let mut ordered: Vec<NeuronExport> = Vec::with_capacity(result.neurons.len());
        for wanted in ["constant", "hidden", "output"] {
            for neuron in &result.neurons {
                if neuron.neuron_type == wanted {
                    ordered.push(neuron.clone());
                }
            }
        }
        result.neurons = ordered;
        sort_synapses_canonically(&mut result);
    }

    remove_with_orphan_cascade(&mut result, uuid);
    result.memetic = None;
    Ok(Some(result))
}

/// `removeHiddenNeuron`: drop the neuron and every synapse touching it, then
/// remove, recursively, each hidden or constant feeder left with no outward
/// synapse.
pub(crate) fn remove_with_orphan_cascade(creature: &mut CreatureExport, uuid: &str) {
    let removable: HashSet<String> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "hidden" || neuron.neuron_type == "constant")
        .map(|neuron| neuron.uuid.clone())
        .collect();
    let mut feeders: Vec<String> = Vec::new();
    for synapse in &creature.synapses {
        if synapse.to_uuid == uuid
            && synapse.from_uuid != uuid
            && removable.contains(&synapse.from_uuid)
            && !feeders.contains(&synapse.from_uuid)
        {
            feeders.push(synapse.from_uuid.clone());
        }
    }

    creature.neurons.retain(|neuron| neuron.uuid != uuid);
    creature
        .synapses
        .retain(|synapse| synapse.from_uuid != uuid && synapse.to_uuid != uuid);

    for feeder in feeders {
        let still_present = creature.neurons.iter().any(|neuron| neuron.uuid == feeder);
        let has_outward = creature
            .synapses
            .iter()
            .any(|synapse| synapse.from_uuid == feeder);
        if still_present && !has_outward {
            remove_with_orphan_cascade(creature, &feeder);
        }
    }
}

/// Remove one nominated hidden/constant neuron and only its newly dead feeders.
/// No activation or bias compensation is applied, and unrelated orphans remain.
///
/// # Errors
/// Returns an error if the width is invalid or UUID is absent/not removable,
/// or [`RemoveNeuronError::FrozenTopology`] when the removal (or its cascade)
/// would break the frozen-topology rule (Issue #964).
pub fn remove_hidden_neuron(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<CreatureExport, RemoveNeuronError> {
    validate_removal_request(creature, uuid)?;
    let mut result = creature.clone();
    remove_with_orphan_cascade(&mut result, uuid);
    result.memetic = None;
    admit_frozen(creature, &result)?;
    Ok(result)
}

fn validate_removal_request(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<(), RemoveNeuronError> {
    validate_creature_width(creature).map_err(|error| RemoveNeuronError::InvalidWidth {
        reason: error.to_string(),
    })?;
    let neuron = creature
        .neurons
        .iter()
        .find(|neuron| neuron.uuid == uuid)
        .ok_or_else(|| RemoveNeuronError::UnknownNeuron {
            uuid: uuid.to_string(),
        })?;
    if neuron.neuron_type != "hidden" && neuron.neuron_type != "constant" {
        return Err(RemoveNeuronError::NotRemovable {
            uuid: uuid.to_string(),
            neuron_type: neuron.neuron_type.clone(),
        });
    }
    Ok(())
}
