//! Exact redundant-constant merging (Issue #779).
//!
//! Ports NEAT-AI `mergeRedundantConstants` (`src/compact/ConstantMerge.ts`,
//! pinned revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`). IF-squash tree
//! generation leaves one `constant` producer per generated branch, each with its
//! own bias. This pass re-points those producers at at most three canonical
//! bias-1 constants, `constant-0`, `constant-1` and `constant-2`.
//!
//! # Contribution guard (not in TypeScript)
//!
//! The forward pass decides an `IF` branch from the sign of its condition
//! selector, `> 0` for the positive arm and anything else for the negative one,
//! and it sums every group in `f32`. Two constant edges can sum to exactly `0` in
//! `f32` while their `f64` sum is a tiny non-zero number, such as
//! `3.0 * 0.1 - 1.0 * 0.3 = 5.55e-17`. Merging them into one edge would turn a
//! zero term into a non-zero one. For an `IF` `condition` group that flips the
//! branch directly. For any other group, such as an `IF` arm or an additive
//! consumer's same-role edges, it flips the branch of an `IF` that the consumer
//! feeds, one hop downstream. So every group is re-pointed only when its `f32`
//! contribution agrees with the merged edge's (the same branch for a condition
//! group; the same zero-ness and sign for any other group), and otherwise it is
//! left alone and does not use up a slot.
//!
//! The guard compares the group's own `f32` contribution with the merged edge's,
//! so a one-ulp rounding difference that keeps the sign is not refused. It does
//! not compare the whole selector, so it cannot see an `f32` reordering against
//! other condition sources. That residual is the same sign boundary the forward
//! pass itself has. TypeScript instead discards such a result through
//! `verifyExactBehaviour`, which is not ported.
//!
//! A constant contributes `bias * weight` to its consumer, so the bias moves onto
//! the outgoing weight: `bias b * weight w` becomes `bias 1 * weight (w * b)`. The
//! rewrite is exact. A constant that nothing reads any more is removed.
//!
//! # Grouping
//!
//! A consumer takes one canonical constant only for edges that can be summed into
//! one edge. Groups form per consumer, over its constant-sourced inbound synapses,
//! in synapse order:
//!
//! - An `IF` consumer sums per role (`condition`, `positive`, `negative`). An
//!   untyped edge is read as `positive`, as `IF` reads it, so the rewired edge
//!   carries that role.
//! - An additive consumer sums the synapses that share a role. An untyped edge
//!   forms its own group, keyed `""`.
//! - An aggregate consumer reads each inbound value separately, so each synapse is
//!   its own group. The aggregate set is [`SquashType::is_aggregate`], which
//!   includes `MEAN` (see the departures below).
//!
//! Each consumer has three canonical slots. A slot already feeding the consumer
//! from an existing canonical constant is not free. Each group takes the first
//! free slot. Once none is left, the surplus groups keep their original
//! constants, so a partial merge is still exact. A group whose combined weight is
//! not finite, or whose `f32` contribution would change (see the contribution
//! guard above), is skipped and does not use up a slot.
//!
//! # Departures from the TypeScript (stricter only)
//!
//! 1. TypeScript's aggregate list lacks `MEAN`. A `MEAN` consumer averages
//!    `(Σ weight · value) / n`, so summing two constant edges into one would
//!    change `n` and the average. Here a `MEAN` consumer is per-synapse, which
//!    keeps the average exact. `compact_parallel_bridge.rs` makes the same
//!    departure for the same reason.
//! 2. A consumer whose squash name core cannot parse is treated as per-synapse,
//!    because the pass cannot prove it sums its inputs. A missing squash is
//!    additive, as `IDENTITY` is.
//! 3. A group is merged only when its `f32` contribution survives: the same
//!    branch for an `IF` `condition` group, the same zero-ness and sign for any
//!    other group. See `contribution_preserved`. TypeScript has no such guard. It
//!    is a deliberate, tested improvement, because a sum that rounds to zero in
//!    `f32` can be rewired onto a merged edge of the same `f64` sum that reads
//!    non-zero, and flip an `IF` branch at or downstream of the group.
//!
//! No capture exercises departures 1 or 2. Both only split a group that would
//! otherwise merge. Departure 3 is pinned by `compact_constant_merge.rs`.
//!
//! # What this pass does not own
//!
//! - **Frozen state and tags.** [`CreatureExport`] has no `frozen` field and no
//!   tags, so the frozen rules for constants, consumers and synapses have nothing
//!   to act on, and `mergeTagsByNameValue` stays on the TypeScript wire adapter.
//! - **Neuron ids and order.** TypeScript renumbers and normalises the export
//!   around the merge. This crate addresses neurons by UUID. A new canonical
//!   constant is inserted at the head of `neurons`, as TypeScript's `unshift`
//!   does, which keeps the constants ahead of the hidden neurons.
//! - **Existing canonical constants.** A canonical constant already in the
//!   creature is reused as found, bias included. The rewrite assumes bias 1 for
//!   it, as TypeScript does.
//! - **Memetic data.** A rewrite drops the memetic record, as TypeScript's
//!   `delete memetic` does. A creature that is unchanged comes back as it went
//!   in, memetic record included.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, parse_squash_name, parse_synapse_type,
};
use crate::prune_cleanup::branch_of_selector;
use crate::range::apply_limit_range;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// The canonical constant UUIDs, one per slot. Fixed fleet-wide, like `input-N`
/// and `output-N`, so a constant merged on one machine lines up with the same
/// constant merged on another when creatures breed.
///
/// Three slots, because one consumer may take a different constant on each of an
/// `IF` neuron's roles (`condition`, `positive`, `negative`), and a (from, to)
/// pair may hold only one synapse.
pub const CANONICAL_CONSTANT_UUIDS: [&str; 3] = ["constant-0", "constant-1", "constant-2"];

/// Every canonical constant emits exactly 1; the bias moves onto the weight.
pub const CANONICAL_CONSTANT_BIAS: f64 = 1.0;

/// Result of merging redundant constants.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantMerge {
    /// The creature after the merge. Equal to the input when nothing was rewritten.
    pub creature: CreatureExport,
    /// Constant producers removed because nothing reads them any more.
    pub removed_neurons: usize,
    /// Net synapse reduction: synapses before the merge, less those after it.
    pub removed_synapses: usize,
    /// Rewired synapses added, one per group re-pointed at a canonical constant.
    pub rewired_synapses: usize,
}

impl ConstantMerge {
    /// Whether any group was re-pointed at a canonical constant.
    pub fn changed(&self) -> bool {
        self.rewired_synapses > 0
    }
}

/// Re-point redundant constant producers at the canonical bias-1 constants.
///
/// Candidates are the `constant` neurons with a finite bias that are not
/// canonical. Each consumer is merged on its own. A creature with no rewrite is
/// returned unchanged, memetic record included.
pub fn merge_redundant_constants(creature: &CreatureExport) -> ConstantMerge {
    let candidates: HashMap<&str, f64> = creature
        .neurons
        .iter()
        .filter(|neuron| is_candidate(neuron))
        .map(|neuron| (neuron.uuid.as_str(), neuron.bias))
        .collect();
    if candidates.is_empty() {
        return unchanged(creature);
    }

    // Inbound synapse indices by consumer, consumers in order of first appearance.
    let mut inbound: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut consumers: Vec<&str> = Vec::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        let to = synapse.to_uuid.as_str();
        if !inbound.contains_key(to) {
            consumers.push(to);
        }
        inbound.entry(to).or_default().push(index);
    }

    let mut present: HashSet<usize> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "constant")
        .filter_map(|neuron| slot_of_uuid(&neuron.uuid))
        .collect();
    let mut created: Vec<usize> = Vec::new();
    let mut retired: HashSet<usize> = HashSet::new();
    let mut added: Vec<SynapseExport> = Vec::new();

    for consumer_uuid in consumers {
        // A consumer that is not a listed neuron is skipped, as in TypeScript.
        let Some(consumer) = creature.neurons.iter().find(|n| n.uuid == consumer_uuid) else {
            continue;
        };
        let slots = &inbound[consumer_uuid];
        let mut used: HashSet<usize> = slots
            .iter()
            .filter_map(|&index| slot_of_uuid(&creature.synapses[index].from_uuid))
            .collect();

        for group in merge_groups(creature, slots, &candidates, consumer) {
            let Some(slot) = (0..CANONICAL_CONSTANT_UUIDS.len()).find(|slot| !used.contains(slot))
            else {
                break;
            };
            let Some(weight) = combined_weight(creature, &group.members, &candidates) else {
                continue;
            };
            if !contribution_preserved(creature, &group, &candidates, consumer, weight) {
                continue;
            }

            used.insert(slot);
            if present.insert(slot) {
                created.push(slot);
            }
            retired.extend(group.members.iter().copied());
            added.push(SynapseExport {
                from_uuid: CANONICAL_CONSTANT_UUIDS[slot].to_string(),
                to_uuid: consumer_uuid.to_string(),
                weight,
                synapse_type: group.role,
            });
        }
    }

    let rewired_synapses = added.len();
    if rewired_synapses == 0 {
        return unchanged(creature);
    }

    let mut next = creature.clone();
    let before_synapses = creature.synapses.len();
    let mut synapses: Vec<SynapseExport> = creature
        .synapses
        .iter()
        .enumerate()
        .filter(|(index, _)| !retired.contains(index))
        .map(|(_, synapse)| synapse.clone())
        .collect();
    synapses.extend(added);

    // Canonical constants go to the head of the neuron list, as `unshift` does.
    for slot in created {
        next.neurons.insert(0, canonical_neuron(slot));
    }

    // Drop candidates that no synapse reads any more, and the synapses into them.
    let doomed: HashSet<String> = {
        let feeding: HashSet<&str> = synapses.iter().map(|s| s.from_uuid.as_str()).collect();
        candidates
            .keys()
            .copied()
            .filter(|uuid| !feeding.contains(uuid))
            .map(str::to_string)
            .collect()
    };
    let neurons_before = next.neurons.len();
    next.neurons.retain(|n| !doomed.contains(n.uuid.as_str()));
    let removed_neurons = neurons_before - next.neurons.len();
    synapses.retain(|s| !doomed.contains(s.to_uuid.as_str()));

    next.synapses = synapses;
    next.memetic = None;
    let removed_synapses = before_synapses.saturating_sub(next.synapses.len());

    ConstantMerge {
        creature: next,
        removed_neurons,
        removed_synapses,
        rewired_synapses,
    }
}

/// A constant that may be merged away: a `constant` neuron with a finite bias
/// that is not one of the canonical UUIDs.
fn is_candidate(neuron: &NeuronExport) -> bool {
    neuron.neuron_type == "constant"
        && slot_of_uuid(&neuron.uuid).is_none()
        && neuron.bias.is_finite()
}

/// The canonical slot a UUID names, if it is one of the canonical constants.
fn slot_of_uuid(uuid: &str) -> Option<usize> {
    CANONICAL_CONSTANT_UUIDS
        .iter()
        .position(|canonical| *canonical == uuid)
}

fn canonical_neuron(slot: usize) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: "constant".to_string(),
        uuid: CANONICAL_CONSTANT_UUIDS[slot].to_string(),
        bias: CANONICAL_CONSTANT_BIAS,
        squash: None,
    }
}

fn unchanged(creature: &CreatureExport) -> ConstantMerge {
    ConstantMerge {
        creature: creature.clone(),
        removed_neurons: 0,
        removed_synapses: 0,
        rewired_synapses: 0,
    }
}

/// A set of constant-sourced inbound synapses that one canonical constant replaces.
struct MergeGroup {
    /// Role carried by the rewired synapse. `None` is a plain additive edge.
    role: Option<String>,
    /// Indices into `creature.synapses`, in synapse order.
    members: Vec<usize>,
}

/// How inbound synapses are bucketed into groups.
#[derive(Hash, PartialEq, Eq)]
enum GroupKey<'a> {
    /// One synapse, for an aggregate consumer.
    Synapse(usize),
    /// Every synapse with this role. `""` is an untyped edge.
    Role(&'a str),
}

/// Partition a consumer's constant-sourced inbound synapses into groups, each of
/// which one canonical constant can replace.
fn merge_groups(
    creature: &CreatureExport,
    inbound: &[usize],
    candidates: &HashMap<&str, f64>,
    consumer: &NeuronExport,
) -> Vec<MergeGroup> {
    let squash = consumer.squash.as_deref().map(parse_squash_name);
    let is_if = matches!(&squash, Some(Ok(SquashType::If)));
    let per_synapse = !is_if
        && match &squash {
            None => false,
            Some(Ok(squash)) => squash.is_aggregate(),
            Some(Err(_)) => true,
        };

    let mut index_of: HashMap<GroupKey, usize> = HashMap::new();
    let mut groups: Vec<MergeGroup> = Vec::new();
    for &index in inbound {
        let synapse = &creature.synapses[index];
        if !candidates.contains_key(synapse.from_uuid.as_str()) {
            continue;
        }
        let raw = synapse.synapse_type.as_deref();
        let role: Option<&str> = if is_if {
            Some(raw.unwrap_or("positive"))
        } else {
            raw
        };
        let key = if per_synapse {
            GroupKey::Synapse(index)
        } else {
            GroupKey::Role(role.unwrap_or(""))
        };
        match index_of.entry(key) {
            Entry::Occupied(entry) => groups[*entry.get()].members.push(index),
            Entry::Vacant(entry) => {
                entry.insert(groups.len());
                groups.push(MergeGroup {
                    role: role.map(str::to_owned),
                    members: vec![index],
                });
            }
        }
    }
    groups
}

/// Whether a merged edge contributes what the group it replaces contributes,
/// judged in `f32` as the forward pass computes it.
///
/// This is a guard, not a port: TypeScript merges without it, and discards a
/// result that moves a role-typed `IF` creature's output through
/// `verifyExactBehaviour`, a probe that is not ported here. The forward pass
/// takes the original `Σ activation_i · weight_i` in `f32`, where each
/// activation is `apply_limit_range(IDENTITY, bias)`, the value a constant neuron
/// emits. The merged edge contributes `activation(canonical) · (combined as f32)`.
/// Every group is checked, for any role and consumer, and is merged only when
/// neither sum is `NaN` and:
///
/// - for an `IF` `condition` group, both sums are finite and `branch_of_selector`
///   picks the same branch for each, so a sum that rounds to `0` in `f32` (negative branch) can never
///   be rewired onto a value that reads positive;
/// - for every other group, the two sums agree in zero-ness and sign. The
///   consumer's own sum may feed an `IF` condition downstream, and a term that is
///   exactly `0` in `f32` but `5.55e-17` after the merge flips that branch one
///   hop away.
///
/// The test is the sign, not the bit pattern. A one-ulp rounding difference
/// that keeps the sign changes no branch, and refusing it would block the
/// ordinary case of constant edges that merge correctly.
fn contribution_preserved(
    creature: &CreatureExport,
    group: &MergeGroup,
    candidates: &HashMap<&str, f64>,
    consumer: &NeuronExport,
    combined: f64,
) -> bool {
    let is_if = matches!(
        consumer.squash.as_deref().map(parse_squash_name),
        Some(Ok(SquashType::If))
    );
    let is_condition = is_if && parse_synapse_type(group.role.as_deref()) == SynapseType::Condition;

    let activation = |bias: f64| apply_limit_range(SquashType::Identity, bias as f32);
    let mut original = 0.0_f32;
    for &index in &group.members {
        let synapse = &creature.synapses[index];
        original += activation(candidates[synapse.from_uuid.as_str()]) * synapse.weight as f32;
    }
    let merged = activation(CANONICAL_CONSTANT_BIAS) * combined as f32;
    if original.is_nan() || merged.is_nan() {
        return false;
    }
    if is_condition {
        original.is_finite()
            && merged.is_finite()
            && branch_of_selector(original) == branch_of_selector(merged)
    } else {
        // An infinite contribution keeps its sign, so it is not refused here:
        // only the zero-ness and sign can move a branch.
        (original == 0.0) == (merged == 0.0) && (original > 0.0) == (merged > 0.0)
    }
}

/// The combined weight `Σ weight_i · bias_i` of a group, in synapse order, or
/// `None` when it is not finite.
fn combined_weight(
    creature: &CreatureExport,
    members: &[usize],
    candidates: &HashMap<&str, f64>,
) -> Option<f64> {
    let mut weight = 0.0_f64;
    for &index in members {
        let synapse = &creature.synapses[index];
        weight += synapse.weight * candidates[synapse.from_uuid.as_str()];
    }
    weight.is_finite().then_some(weight)
}
