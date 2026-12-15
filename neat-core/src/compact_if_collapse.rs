//! Exact constant-condition IF collapse (Issue #779).
//!
//! Ports NEAT-AI `collapseConstantIf` (`src/compact/IfCollapse.ts`, pinned
//! revision `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`). An `IF` neuron picks
//! its branch from `condition = Σ weight · value` over its `condition`-role
//! inbound edges. When every condition source is constant, that selector is
//! fixed at compaction time, so the neuron is rewritten to an `IDENTITY` over
//! its taken branch:
//!
//! - `condition > 0` takes the positive branch; `condition <= 0` takes the
//!   negative branch, so exactly zero takes the negative one.
//! - Taken edges lose their role and become ordinary additive edges. Condition
//!   edges and the untaken branch's edges are dropped.
//! - The squash becomes `IDENTITY`. The bias is kept.
//!
//! The rewrite itself is `prune_cleanup::flatten_static_if` and the
//! `f32` selector sum is `prune_cleanup::condition_selector`, the same
//! two helpers the cleanup's `IF` pass uses; this module adds only what a
//! compaction needs on top: which sources count as constant, the `f64`
//! agreement guard and the back-edge refusal.
//!
//! Branch roles are read the way `IF.ts` reads them: `condition` and `negative`
//! are explicit, and every other edge, including an untyped one, is positive.
//! Constant values come from the same routine the constant fold uses. A
//! condition source without a constant value leaves the neuron untouched, and
//! so does an `IF` with no condition edge at all.
//!
//! The forward pass picks its branch from an `f32` selector, while the constants
//! are held in `f64`. The selector is worked out in both widths and the neuron
//! collapses only when they pick the same branch and are finite; a sum that
//! rounds across zero in `f32` (or is `NaN`) leaves the `IF` in place, so the
//! rewrite never changes an output.
//!
//! The forward pass reads a source's slot in listing order, so a condition that
//! is reached through a back edge (a source listed at or after its target)
//! reads a stale value - `0` on a fresh network - rather than the settled
//! constant. Such an `IF` is left in place, as is any `IF` whose condition
//! sources have a back edge anywhere upstream of them.
//!
//! Stranded constants are not removed here. A constant whose only edge was a
//! condition edge has no outbound edge any more, so the constant fold and
//! cleanup absorb it. [`collapse_constant_if_with_tags`] preserves frozen IFs
//! and IFs with any frozen inbound edge through its sidecar. The memetic record is dropped
//! only when something collapsed, as TypeScript's `delete memetic` does; an
//! unchanged creature comes back as it went in, memetic record included.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;

use crate::compact_constant_fold::constant_values;
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, compile_creature, parse_squash_name,
    parse_synapse_type,
};
use crate::prune_cleanup::{branch_of_selector, condition_selector, flatten_static_if_with_tags};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// Result of collapsing constant-conditioned `IF` neurons.
#[derive(Debug, Clone, PartialEq)]
pub struct IfCollapse {
    /// The creature after the collapse. Equal to the input when nothing collapsed.
    pub creature: CreatureExport,
    /// `IF` neurons rewritten to `IDENTITY`.
    pub collapsed_ifs: usize,
    /// Synapses removed: the condition edges plus the untaken branch's edges.
    pub removed_synapses: usize,
}

impl IfCollapse {
    /// Whether any `IF` neuron was collapsed.
    pub fn changed(&self) -> bool {
        self.collapsed_ifs > 0
    }
}

/// Collapse every `IF` neuron whose condition inputs are all constant.
///
/// Constant values are computed once, over the input. Each `IF` is decided on
/// its own inbound edges, which no other `IF` shares, so the order the neurons
/// are visited in does not change the result.
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// frozen candidate is skipped, and a rewrite that would still break
/// [`check_frozen_topology`](crate::check_frozen_topology) returns the input
/// unchanged.
pub fn collapse_constant_if(creature: &CreatureExport) -> IfCollapse {
    crate::compact_creature::frozen_direct_infallible(creature, None, |tags| {
        collapse_constant_if_impl(creature, tags)
    })
}

/// Collapse constant selectors while preserving tags on the selected branch.
///
/// Honours the frozen-topology rule like [`collapse_constant_if`], over the
/// tags' frozen sets as well as the struct marks.
pub fn collapse_constant_if_with_tags(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> IfCollapse {
    crate::compact_creature::frozen_direct_infallible(creature, Some(tags), |tags| {
        collapse_constant_if_impl(creature, tags)
    })
}

/// [`collapse_constant_if_with_tags`] without the direct-call frozen check, for
/// compaction, which narrows under its own gate (Issue #964).
pub(crate) fn collapse_constant_if_with_tags_unchecked(
    creature: &CreatureExport,
    tags: &mut crate::compact_tags::CompactionTags,
) -> IfCollapse {
    collapse_constant_if_impl(creature, Some(tags))
}

fn collapse_constant_if_impl(
    creature: &CreatureExport,
    mut tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> IfCollapse {
    let values = constant_values(creature);
    let Some(forward) = forward_constants(creature) else {
        return IfCollapse {
            creature: creature.clone(),
            collapsed_ifs: 0,
            removed_synapses: 0,
        };
    };

    let mut inbound: HashMap<&str, Vec<usize>> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        inbound
            .entry(synapse.to_uuid.as_str())
            .or_default()
            .push(index);
    }

    let position: HashMap<&str, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(index, neuron)| (neuron.uuid.as_str(), index))
        .collect();

    let mut next = creature.clone();
    let mut collapsed_ifs = 0;
    let mut removed_synapses = 0;

    for neuron in &creature.neurons {
        if !is_if(neuron)
            || tags
                .as_ref()
                .is_some_and(|t| t.frozen_neurons.contains(&neuron.uuid))
        {
            continue;
        }
        let ins: &[usize] = inbound
            .get(neuron.uuid.as_str())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if tags
            .as_ref()
            .is_some_and(|t| ins.iter().any(|&i| t.synapse_frozen(&creature.synapses[i])))
        {
            continue;
        }
        let Some(branch) = constant_branch(creature, &neuron.uuid, ins, &values, &forward) else {
            continue;
        };
        if condition_is_reached_through_back_edge(creature, ins, &inbound, &position) {
            continue;
        }

        removed_synapses +=
            flatten_static_if_with_tags(&mut next, &neuron.uuid, branch, tags.as_deref_mut()).len();
        collapsed_ifs += 1;
    }

    if collapsed_ifs > 0 {
        if let Some(tags) = tags {
            tags.retain_for(&next);
        }
        next.memetic = None;
    }

    IfCollapse {
        creature: next,
        collapsed_ifs,
        removed_synapses,
    }
}

fn is_if(neuron: &NeuronExport) -> bool {
    neuron
        .squash
        .as_deref()
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(|squash| squash == SquashType::If)
}

/// The `f32` activation the forward pass gives every neuron when no input is
/// set, by uuid.
///
/// A constant source does not depend on the input, so its compiled activation is
/// the exact value the forward pass reads for it, hidden sources included.
/// Since Issue #820, [`constant_values`] reads the same activations for hidden
/// sources, but a `constant` source is still its f64 bias there, so the two
/// routes can still disagree, and that is why this check stays. `None` when the
/// creature does not compile, so a creature the forward pass cannot run is never
/// rewritten.
fn forward_constants(creature: &CreatureExport) -> Option<HashMap<String, f32>> {
    let mut network = compile_creature(creature).ok()?;
    let zeros = vec![0.0_f32; creature.input];
    network.activate(&zeros, creature.output);
    let activations = network.activations();
    Some(
        creature
            .neurons
            .iter()
            .enumerate()
            .map(|(index, neuron)| (neuron.uuid.clone(), activations[creature.input + index]))
            .collect(),
    )
}

/// The branch the constant selector takes.
///
/// The selector is `Σ weight · value` over the condition edges among `ins`. It is
/// worked out twice: in `f64`, as TypeScript does, and in `f32` the way the
/// forward pass does (the source's compiled `f32` activation times
/// `weight as f32`, through `condition_selector`). Choosing a branch is
/// all-or-nothing, so a rounding-level difference between the two flips the
/// neuron's output. The collapse is exact only when both agree; otherwise, and
/// whenever either sum is not finite, the neuron is left as it is.
///
/// `None` when there is no condition edge, when one of their sources has no
/// constant value, or when the two selectors cannot be trusted to agree.
fn constant_branch(
    creature: &CreatureExport,
    uuid: &str,
    ins: &[usize],
    values: &HashMap<String, f64>,
    forward: &HashMap<String, f32>,
) -> Option<SynapseType> {
    let mut wide = 0.0_f64;
    let mut has_condition = false;
    for &index in ins {
        let synapse: &SynapseExport = &creature.synapses[index];
        if parse_synapse_type(synapse.synapse_type.as_deref()) != SynapseType::Condition {
            continue;
        }
        has_condition = true;
        wide += synapse.weight * *values.get(&synapse.from_uuid)?;
    }
    if !has_condition {
        return None;
    }

    // The forward pass reads the source's compiled `f32` activation, which for a
    // hidden source need not equal `value as f32`.
    let narrow = condition_selector(creature, uuid, |synapse| {
        Ok::<_, Infallible>(forward.get(synapse.from_uuid.as_str()).copied())
    })
    .ok()??;
    if !wide.is_finite() || !narrow.is_finite() {
        return None;
    }
    let branch = branch_of_selector(narrow);
    ((branch == SynapseType::Positive) == (wide > 0.0)).then_some(branch)
}

/// Whether any condition source of the `IF` is reached through a back edge.
///
/// An edge is a back edge when its source is listed at or after its target (the
/// target's own slot included, so a self-loop counts): the forward pass reads
/// that slot before it is written. Walks the inbound edges of every condition
/// source transitively, because a source listed before the `IF` can still be
/// fed by a later neuron. Observation inputs are not listed and never count.
fn condition_is_reached_through_back_edge(
    creature: &CreatureExport,
    ins: &[usize],
    inbound: &HashMap<&str, Vec<usize>>,
    position: &HashMap<&str, usize>,
) -> bool {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = ins
        .iter()
        .copied()
        .filter(|&index| {
            parse_synapse_type(creature.synapses[index].synapse_type.as_deref())
                == SynapseType::Condition
        })
        .collect();
    while let Some(index) = stack.pop() {
        if !seen.insert(index) {
            continue;
        }
        let synapse = &creature.synapses[index];
        let (Some(&from), Some(&to)) = (
            position.get(synapse.from_uuid.as_str()),
            position.get(synapse.to_uuid.as_str()),
        ) else {
            // An observation input (or an unlisted name) has no slot to be stale.
            continue;
        };
        if from >= to {
            return true;
        }
        if let Some(upstream) = inbound.get(synapse.from_uuid.as_str()) {
            stack.extend(upstream.iter().copied());
        }
    }
    false
}

impl crate::compact_creature::DirectRewrite for IfCollapse {
    fn rewritten(&self) -> &CreatureExport {
        &self.creature
    }

    fn unchanged(input: &CreatureExport) -> Self {
        Self {
            creature: input.clone(),
            collapsed_ifs: 0,
            removed_synapses: 0,
        }
    }
}
