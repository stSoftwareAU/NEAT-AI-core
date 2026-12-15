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
//! and it sums every term in `f32`. Two constant edges can sum to exactly `0` in
//! `f32` while their `f64` sum is a tiny non-zero number, such as
//! `3.0 * 0.1 - 1.0 * 0.3 = 5.55e-17`. Merging them into one edge would turn a
//! zero term into a non-zero one. For an `IF` `condition` that flips the branch
//! directly. For any other value, such as an `IF` arm or an additive consumer's
//! sum, it flips the branch of an `IF` that the consumer feeds, one hop
//! downstream.
//!
//! So the guard judges the value the forward pass forms **at the consumer**, in
//! `f32`, from its constant-sourced terms and its own bias, and not the merged
//! group alone. For an `IF` that is three values: the condition (no bias) and
//! each arm (plus the `IF`'s bias), each summed from `0` in synapse order. For any
//! other non-aggregate consumer it is one value: the sum **starts at the bias**
//! and adds every role group's terms in compiled order, as
//! `simd::scalar::weighted_sum` does, because `(bias + a) + b` is not
//! `(a + b) + bias` in `f32`. Terms from existing canonical constants count. A
//! group is re-pointed only when, with it merged (and the groups already merged),
//! every value is finite and:
//!
//! - the condition selects the same branch as before;
//! - each arm, or the additive sum, has the same zero-ness and sign as before.
//!
//! Otherwise the group is left alone and does not use up a slot. An aggregate
//! consumer reads each edge on its own, so there the group's own term is judged
//! the same way. The reason for judging the consumer rather than the group: a
//! merged term can differ from the original by one ulp while keeping its sign,
//! yet when the original sum cancels the consumer's bias exactly (`0`), that one
//! ulp is a non-zero value and an `IF` downstream flips on every record that
//! takes the arm.
//!
//! A consumer with [`SINGLE_RECORD_SIMD_MIN`] or more inbound synapses (counted
//! before and after the merge) is summed by a vector kernel whose lane order and
//! fused multiply-add differ by target, so no one `f32` order is the value. There
//! the merge is accepted only when the sign is the same under **every** summation
//! order: the exact sum must lie outside the `f32` error bound of the terms. An
//! exact cancellation, or a sum near it, is refused.
//!
//! A value that is not finite in `f32`, on either side, refuses the merge: the
//! forward pass clamps an overflow to a finite limit that the merged term, whose
//! `f64` sum may still be finite, would not reach.
//!
//! The guard reads only constant-sourced terms. A term from a record-dependent
//! source varies per record, so no merge can be proved against it, and the guard
//! cannot see an `f32` reordering against such a term, nor where it sits in the
//! consumer's synapse order. That residual is the sign boundary the forward pass
//! itself has, at record-dependent points only.
//!
//! The guard judges **one consumer**. It does not follow the value further
//! downstream: a sum that this pass keeps the zero-ness and sign of can still
//! reach an `IF` condition two hops away through other constant-sourced terms,
//! where a one-ulp difference moves the branch. So
//! `merge_redundant_constants` on its own is exact to that one hop only.
//! `compact_creature` closes the rest: TypeScript discards such a result
//! through `verifyExactBehaviour`, and the port of that probe (Issue #814) runs
//! after each safe pass and discards a pass that moves a role-typed `IF`
//! creature's outputs, keeping the last accepted pass.
//!
//! A constant contributes `bias * weight` to its consumer, so the bias moves onto
//! the outgoing weight: `bias b * weight w` becomes `bias 1 * weight (w * b)`. The
//! rewrite is exact to `f32` rounding, within the one-consumer reach above. A
//! constant that nothing reads any more is removed.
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
//!    departure for the same reason. Core rejects the `MEAN` name since Issue
//!    #977, so a `MEAN` consumer now takes departure 2 instead.
//! 2. A consumer whose squash name core cannot parse is treated as per-synapse,
//!    because the pass cannot prove it sums its inputs. A missing squash is
//!    additive, as `IDENTITY` is.
//! 3. A group is merged only when the consumer's `f32` value survives it: the
//!    same branch for an `IF` condition, the same zero-ness and sign for an arm
//!    or an additive sum (bias first), all finite, and for a vector-kernel
//!    consumer a sign that holds under every summation order. See `ConsumerView::preserved`. TypeScript
//!    has no such guard. It is a deliberate, tested improvement, because a sum
//!    that rounds to zero in `f32` can be rewired onto a merged edge of the same
//!    `f64` sum that reads non-zero, and flip an `IF` branch at or downstream of
//!    the group.
//!
//! No capture exercises departures 1 or 2. Both only split a group that would
//! otherwise merge. Departure 3 is pinned by `compact_constant_merge.rs`.
//!
//! # What this pass does not own
//!
//! - **Metadata.** [`merge_redundant_constants_with_tags`] carries frozen
//!   eligibility separately from [`CreatureExport`], leaving frozen constants,
//!   consumers and edges alone, and merges each replaced group's tags onto its
//!   canonical edge.
//! - **Neuron ids and order.** TypeScript renumbers and normalises the export
//!   around the merge. This crate addresses neurons by UUID. A new canonical
//!   constant is inserted at the head of `neurons`, as TypeScript's `unshift`
//!   does, which keeps the constants ahead of the hidden neurons.
//! - **Existing canonical constants.** A canonical constant already in the
//!   creature is reused only when it is a `constant` whose bias is exactly 1,
//!   because the rewrite moves the bias onto the weight and so assumes the
//!   target emits 1. TypeScript assumes bias 1 without checking. A slot held by
//!   a neuron with any other bias (or a non-finite one, or a non-constant) is
//!   treated as taken: the group uses the next free slot, or keeps its
//!   constants. The existing edges from it still count in the guard, at their
//!   real bias.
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
use crate::simd::scalar::SINGLE_RECORD_SIMD_MIN;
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
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// frozen candidate is skipped, and a rewrite that would still break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
pub fn merge_redundant_constants(creature: &CreatureExport) -> ConstantMerge {
    crate::compact_creature::frozen_direct_infallible(creature, None, |tags| {
        merge_redundant_constants_impl(creature, tags)
    })
}

/// The same canonical rewrite, preserving tag metadata at each rewritten edge.
///
/// Honours the frozen-topology rule like [`merge_redundant_constants`], over
/// the tags' frozen sets as well as the struct marks.
pub fn merge_redundant_constants_with_tags(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> ConstantMerge {
    crate::compact_creature::frozen_direct_infallible(creature, Some(tags), |tags| {
        merge_redundant_constants_impl(creature, tags)
    })
}

/// [`merge_redundant_constants_with_tags`] without the direct-call frozen
/// check, for compaction, which narrows under its own gate (Issue #964).
pub(crate) fn merge_redundant_constants_with_tags_unchecked(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> ConstantMerge {
    merge_redundant_constants_impl(creature, Some(tags))
}

fn merge_redundant_constants_impl(
    creature: &CreatureExport,
    mut tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> ConstantMerge {
    let candidates: HashMap<&str, f64> = creature
        .neurons
        .iter()
        .filter(|neuron| is_candidate(neuron))
        .filter(|neuron| {
            !tags
                .as_ref()
                .is_some_and(|t| t.frozen_neurons.contains(&neuron.uuid))
        })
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
    // A canonical slot whose neuron is not a constant emitting exactly 1 cannot
    // take a rewired weight, which assumes the constant emits 1. It is unavailable
    // to every consumer, and nothing new is created under its UUID.
    let unusable: HashSet<usize> = creature
        .neurons
        .iter()
        .filter(|neuron| !emits_canonical_bias(neuron))
        .filter_map(|neuron| slot_of_uuid(&neuron.uuid))
        .collect();
    let mut created: Vec<usize> = Vec::new();
    let mut retired: HashSet<usize> = HashSet::new();
    let mut added: Vec<SynapseExport> = Vec::new();

    // The `f32` value of every constant a synapse can read: the finite-bias
    // `constant` neurons, canonical or not.
    let constant_bias: HashMap<&str, f64> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "constant" && neuron.bias.is_finite())
        .map(|neuron| (neuron.uuid.as_str(), neuron.bias))
        .collect();

    for consumer_uuid in consumers {
        // A consumer that is not a listed neuron is skipped, as in TypeScript.
        let Some(consumer) = creature.neurons.iter().find(|n| n.uuid == consumer_uuid) else {
            continue;
        };
        if tags
            .as_ref()
            .is_some_and(|t| t.frozen_neurons.contains(&consumer.uuid))
        {
            continue;
        }
        let slots = &inbound[consumer_uuid];
        let mut used: HashSet<usize> = slots
            .iter()
            .filter_map(|&index| slot_of_uuid(&creature.synapses[index].from_uuid))
            .chain(unusable.iter().copied())
            .collect();
        let view = ConsumerView {
            creature,
            consumer,
            inbound: slots,
            constant_bias: &constant_bias,
        };
        let per_synapse = view.is_per_synapse();
        let original = if per_synapse {
            Some([0.0; LANES])
        } else {
            view.values(&[], &[])
        };
        let mut gone: Vec<usize> = Vec::new();
        let mut taken: Vec<SynapseExport> = Vec::new();

        let eligible_slots: Option<Vec<usize>> = tags
            .as_ref()
            .filter(|t| !t.frozen_synapses.is_empty())
            .map(|t| {
                slots
                    .iter()
                    .copied()
                    .filter(|&i| !t.synapse_frozen(&creature.synapses[i]))
                    .collect()
            });
        for group in merge_groups(
            creature,
            eligible_slots.as_deref().unwrap_or(slots),
            &candidates,
            consumer,
        ) {
            let Some(weight) = combined_weight(creature, &group.members, &candidates) else {
                continue;
            };
            // Issue #908: a combined weight that cancels to exactly zero must
            // not be manufactured as a zero-weight edge, and a zero-valued
            // term has no room in the frozen three-slot canonical budget
            // without starving real merges. The group declines: the input's
            // own edge — a genuine unit-weight term from a zero-valued
            // constant, reading `1.0 · 0.0` — stays exactly as it was.
            if weight == 0.0 {
                continue;
            }
            let Some(slot) = (0..CANONICAL_CONSTANT_UUIDS.len()).find(|slot| !used.contains(slot))
            else {
                break;
            };
            let rewired = SynapseExport {
                from_uuid: CANONICAL_CONSTANT_UUIDS[slot].to_string(),
                to_uuid: consumer_uuid.to_string(),
                weight,
                synapse_type: group.role.clone(),
                frozen: None,
            };
            let trial_gone: Vec<usize> = gone.iter().chain(&group.members).copied().collect();
            taken.push(rewired.clone());
            let preserved = if per_synapse {
                view.group_preserved(&group, weight)
            } else {
                view.preserved(original, view.values(&trial_gone, &taken))
            };
            if !preserved {
                taken.pop();
                continue;
            }

            used.insert(slot);
            if present.insert(slot) {
                created.push(slot);
            }
            retired.extend(group.members.iter().copied());
            gone = trial_gone;
            if let Some(tags) = tags.as_deref_mut() {
                let sources: Vec<_> = group
                    .members
                    .iter()
                    .map(|&i| &creature.synapses[i])
                    .collect();
                tags.merge_synapses(&rewired, &sources);
            }
            added.push(rewired);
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
    if let Some(tags) = tags {
        tags.retain_for(&next);
    }
    let removed_synapses = before_synapses.saturating_sub(next.synapses.len());

    ConstantMerge {
        creature: next,
        removed_neurons,
        removed_synapses,
        rewired_synapses,
    }
}

/// Whether a neuron holding a canonical UUID is a `constant` emitting exactly
/// [`CANONICAL_CONSTANT_BIAS`], so a weight rewired onto it is read as written.
fn emits_canonical_bias(neuron: &NeuronExport) -> bool {
    neuron.neuron_type == "constant" && neuron.bias == CANONICAL_CONSTANT_BIAS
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
        frozen: None,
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

/// The forward pass's view of one consumer, used to judge a merge in `f32`.
///
/// This is a guard, not a port: TypeScript merges without it, and discards a
/// result that moves a role-typed `IF` creature's output through
/// `verifyExactBehaviour`. That probe is ported separately (Issue #814) and
/// `compact_creature` runs it after the safe pass. This view judges one consumer
/// only, so an `IF` further downstream is the probe's to catch, not this guard's.
///
/// The view holds only what is fixed for the creature, so the same consumer can
/// be read before the merge and under any trial set of retired and added
/// synapses.
struct ConsumerView<'a> {
    creature: &'a CreatureExport,
    consumer: &'a NeuronExport,
    /// Indices into `creature.synapses` of every synapse into the consumer.
    inbound: &'a [usize],
    /// Bias of every finite `constant` neuron, canonical or not.
    constant_bias: &'a HashMap<&'a str, f64>,
}

/// An `IF` neuron's three sums: condition, positive arm and negative arm.
const LANES: usize = 3;
const CONDITION: usize = 0;
const POSITIVE: usize = 1;
const NEGATIVE: usize = 2;

impl ConsumerView<'_> {
    fn is_if(&self) -> bool {
        matches!(
            self.consumer.squash.as_deref().map(parse_squash_name),
            Some(Ok(SquashType::If))
        )
    }

    /// Whether the consumer reads each inbound value on its own, so the group is
    /// the unit that is judged. See `merge_groups`.
    fn is_per_synapse(&self) -> bool {
        match self.consumer.squash.as_deref().map(parse_squash_name) {
            None | Some(Ok(SquashType::If)) => false,
            Some(Ok(squash)) => squash.is_aggregate(),
            Some(Err(_)) => true,
        }
    }

    /// The lane a synapse role feeds. An additive consumer has one lane.
    fn lane(&self, role: Option<&str>) -> usize {
        if !self.is_if() {
            return POSITIVE;
        }
        match parse_synapse_type(role).if_role() {
            SynapseType::Condition => CONDITION,
            SynapseType::Negative => NEGATIVE,
            _ => POSITIVE,
        }
    }

    /// The `f32` value the forward pass forms from the consumer's constant-sourced
    /// terms alone, per lane, with `gone` synapses removed and `added` appended.
    ///
    /// Each term is `activation(constant) · weight`, where the activation is
    /// `apply_limit_range(IDENTITY, bias)`, the value a constant neuron emits. The
    /// terms are taken in the order the compiled network lists them: the surviving
    /// synapses in synapse order, then the appended ones.
    ///
    /// - An `IF` sums each role from `0` in that order, and adds its bias to an
    ///   arm but not to the condition (`network.rs`, the `IF` arm of `activate`).
    /// - Every other consumer starts its sum **at its bias** and adds each term in
    ///   turn (`simd::scalar::weighted_sum`), so its one value sits in the
    ///   [`POSITIVE`] lane. `(bias + a) + b` is not `(a + b) + bias` in `f32`.
    ///   From [`SINGLE_RECORD_SIMD_MIN`] inbound synapses the forward pass runs a
    ///   vector kernel whose lane order and fused multiply-add differ by target,
    ///   so no single `f32` order is *the* value. There the value is only
    ///   returned when it is robust (see [`robust_additive_sign`]); otherwise
    ///   `None`, and the merge is refused.
    ///
    /// Terms from a non-constant source vary with the record and are not part of
    /// the value. Terms from an existing canonical constant count, at that
    /// neuron's bias.
    fn values(&self, gone: &[usize], added: &[SynapseExport]) -> Option<[f32; LANES]> {
        let activation = |bias: f64| apply_limit_range(SquashType::Identity, bias as f32);
        let bias_of = |synapse: &SynapseExport, default: Option<f64>| {
            self.constant_bias
                .get(synapse.from_uuid.as_str())
                .copied()
                .or(default)
        };
        // Constant-sourced terms in compiled order: (lane, f32 term).
        let mut terms: Vec<(usize, f32)> = Vec::new();
        for &index in self.inbound {
            let synapse = &self.creature.synapses[index];
            if gone.contains(&index) {
                continue;
            }
            if let Some(bias) = bias_of(synapse, None) {
                terms.push((
                    self.lane(synapse.synapse_type.as_deref()),
                    activation(bias) * synapse.weight as f32,
                ));
            }
        }
        for synapse in added {
            let bias = bias_of(synapse, Some(CANONICAL_CONSTANT_BIAS))?;
            terms.push((
                self.lane(synapse.synapse_type.as_deref()),
                activation(bias) * synapse.weight as f32,
            ));
        }

        let bias = self.consumer.bias as f32;
        let mut sums = [0.0_f32; LANES];
        if self.is_if() {
            for (lane, term) in terms {
                sums[lane] += term;
            }
            sums[POSITIVE] += bias;
            sums[NEGATIVE] += bias;
            return Some(sums);
        }

        let synapses = self.inbound.len() - gone.len() + added.len();
        if synapses >= SINGLE_RECORD_SIMD_MIN {
            sums[POSITIVE] =
                robust_additive_sign(bias, terms.iter().map(|(_, term)| *term), synapses)?;
            return Some(sums);
        }
        sums[POSITIVE] = bias;
        for (_, term) in terms {
            sums[POSITIVE] += term;
        }
        Some(sums)
    }

    /// Whether the merge that produced `after` leaves what the consumer reads as
    /// `before` read.
    ///
    /// Nothing is merged when a value is `NaN` or infinite on either side, since
    /// the forward pass clamps an overflow to a finite limit that the merged
    /// term would not reach. Otherwise:
    ///
    /// - an `IF` condition keeps its branch, `branch_of_selector` picking the same
    ///   one for each, so a sum that rounds to `0` in `f32` (negative branch) is
    ///   never rewired onto a value that reads positive;
    /// - every other value keeps its zero-ness and sign, because it may feed an
    ///   `IF` condition one hop downstream, where a value that is exactly `0` in
    ///   `f32` but `1.49e-8` after the merge flips the branch.
    ///
    /// The value judged is the consumer's own, so an `IF`'s bias, the other role
    /// groups of an additive consumer and an existing canonical constant's term
    /// all count. A per-synapse consumer (an aggregate) reads each edge on its
    /// own, so the `group` is judged alone, for zero-ness and sign.
    ///
    /// The test is the sign, not the bit pattern. A one-ulp rounding difference
    /// that keeps the sign changes no branch, and refusing it would block the
    /// ordinary case of constant edges that merge correctly.
    fn preserved(&self, before: Option<[f32; LANES]>, after: Option<[f32; LANES]>) -> bool {
        let (Some(before), Some(after)) = (before, after) else {
            return false;
        };
        let (before, after) = (&before, &after);
        let same_sign = |a: f32, b: f32| (a == 0.0) == (b == 0.0) && (a > 0.0) == (b > 0.0);
        before.iter().chain(after).all(|value| value.is_finite())
            && branch_of_selector(before[CONDITION]) == branch_of_selector(after[CONDITION])
            && same_sign(before[POSITIVE], after[POSITIVE])
            && same_sign(before[NEGATIVE], after[NEGATIVE])
    }

    /// A per-synapse consumer: the group's own `f32` term against the merged
    /// edge's, both finite and of the same zero-ness and sign.
    fn group_preserved(&self, group: &MergeGroup, combined: f64) -> bool {
        let activation = |bias: f64| apply_limit_range(SquashType::Identity, bias as f32);
        let mut original = 0.0_f32;
        for &index in &group.members {
            let synapse = &self.creature.synapses[index];
            let bias = self.constant_bias[synapse.from_uuid.as_str()];
            original += activation(bias) * synapse.weight as f32;
        }
        let merged = activation(CANONICAL_CONSTANT_BIAS) * combined as f32;
        original.is_finite()
            && merged.is_finite()
            && (original == 0.0) == (merged == 0.0)
            && (original > 0.0) == (merged > 0.0)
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

/// The sign of `bias + Σ terms` as a finite `±1.0`, when **every** `f32`
/// summation order and fused-multiply-add variant agrees on it, else `None`.
///
/// Used for a consumer the forward pass sums with a vector kernel, whose order
/// is not fixed. Each term is already an `f32` product, so the exact sum is
/// formed in `f64` and compared with a bound on any `f32` summation's error,
/// `(n + 1) · ε · Σ|x|`, where `n` counts the consumer's inbound synapses and
/// the bias is the `+ 1`. A sum within the bound, an exact cancellation
/// included, may read as zero or as either sign, so it is refused, as is one
/// whose terms could overflow `f32` in some order.
fn robust_additive_sign(
    bias: f32,
    terms: impl Iterator<Item = f32>,
    synapses: usize,
) -> Option<f32> {
    let mut sum = f64::from(bias);
    let mut magnitude = f64::from(bias).abs();
    for term in terms {
        sum += f64::from(term);
        magnitude += f64::from(term).abs();
    }
    let bound = (synapses + 2) as f64 * f64::from(f32::EPSILON) * magnitude;
    (magnitude.is_finite() && magnitude <= f64::from(f32::MAX) / 2.0 && sum.abs() > bound)
        .then(|| sum.signum() as f32)
}

impl crate::compact_creature::DirectRewrite for ConstantMerge {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            removed_neurons: 0,
            removed_synapses: 0,
            rewired_synapses: 0,
        }
    }
}
