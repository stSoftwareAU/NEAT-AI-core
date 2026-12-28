//! What the operators that take a connection or a neuron away leave behind.

use std::collections::HashSet;

use super::MutationError;
use super::graph::{Edge, Graph};
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::creature::{CreatureError, CreatureExport, NeuronExport, parse_squash_name};
use crate::creature_type::Creature;
use crate::if_graft::{canonical_synapse_keys, sort_synapses_canonically};
use crate::prune_cleanup::zero_inward_activation;
use crate::squash::aggregate_squash_patterns;

impl Graph<'_> {
    /// The self-connections of `in_focus`, except where a hidden neuron feeds
    /// nothing else.
    pub(super) fn removable_self_connections(&self, in_focus: &[bool]) -> Vec<Edge> {
        self.self_connected()
            .filter(|&index| in_focus[index])
            .filter(|&index| {
                self.neuron(index).neuron_type != "hidden"
                    || self.fed_by(index).any(|to| to != index)
            })
            .map(|index| (index, index))
            .collect()
    }

    /// The edges that run from an earlier neuron to a later one, both in focus,
    /// in order of target.
    pub(super) fn back_connections(&self, in_focus: &[bool]) -> Vec<Edge> {
        let mut edges: Vec<Edge> = self
            .edges
            .iter()
            .copied()
            .filter(|&(from, to)| from < to && in_focus[from] && in_focus[to])
            .collect();
        edges.sort_by_key(|&(_, to)| to);
        edges
    }

    /// The creature with `edge` gone, and what that strands seen to: a hidden
    /// neuron that now hears nothing becomes a constant, and a hidden or
    /// constant one that now feeds nothing is removed, with all that fed only it.
    pub(super) fn without(&self, edge: Edge) -> Result<CreatureExport, MutationError> {
        let (from, to) = edge;
        let uuid = |index| Creature::wire_uuid(self.structure, index);
        let (from_uuid, to_uuid) = (uuid(from), uuid(to));
        let mut creature = self.structure.clone();
        creature
            .synapses
            .retain(|s| s.from_uuid != from_uuid || s.to_uuid != to_uuid);

        let target = self.neuron(to);
        let hears = self.edges.iter().any(|&e| e != edge && e.1 == to);
        if target.neuron_type == "hidden" && !hears {
            if self.fed_by(to).any(|fed| fed != to) {
                become_constant(&mut creature, to - self.structure.input)?;
            } else {
                remove_with_orphan_cascade(&mut creature, &to_uuid);
            }
        }
        let feeds = self.edges.iter().any(|&e| e != edge && e.0 == from);
        let kept = from < self.structure.input || self.neuron(from).neuron_type == "output";
        if from != to && !feeds && !kept {
            remove_with_orphan_cascade(&mut creature, &from_uuid);
        }
        sort_synapses_canonically(&mut creature);
        Ok(creature)
    }

    /// The rows of the connections that run from any neuron to a later one, with
    /// either end in focus.
    pub(super) fn forward_connections(&self, in_focus: &[bool]) -> Vec<usize> {
        let keys = canonical_synapse_keys(self.structure).into_iter();
        keys.enumerate()
            .filter(|&(_, (from, to, _))| from < to && (in_focus[from] || in_focus[to]))
            .map(|(row, _)| row)
            .collect()
    }

    /// The creature with the neuron at `index` gone, and what that strands seen
    /// to, as in [`Self::without`].
    pub(super) fn without_neuron(&self, index: usize) -> Result<CreatureExport, MutationError> {
        let mut creature = self.structure.clone();
        remove_with_orphan_cascade(&mut creature, &self.neuron(index).uuid);
        let heard: HashSet<String> = creature
            .synapses
            .iter()
            .map(|s| s.to_uuid.clone())
            .collect();
        let deaf = |n: &NeuronExport| n.neuron_type == "hidden" && !heard.contains(&n.uuid);
        while let Some(place) = creature.neurons.iter().rposition(deaf) {
            become_constant(&mut creature, place)?;
        }
        sort_synapses_canonically(&mut creature);
        Ok(creature)
    }
}

/// Turn the neuron at `place` into the constant it computes with nothing to
/// hear, and list it after the other constants.
fn become_constant(creature: &mut CreatureExport, place: usize) -> Result<(), CreatureError> {
    let mut neuron = creature.neurons.remove(place);
    let squash = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))?;
    // An aggregate has no scalar squash: it answers its bias.
    if !matches!(squash, aggregate_squash_patterns!()) {
        neuron.bias = f64::from(zero_inward_activation(squash, neuron.bias));
    }
    neuron.neuron_type = "constant".to_owned();
    neuron.squash = None;
    let constants = creature.neurons.iter();
    let after = constants
        .take_while(|n| n.neuron_type == "constant")
        .count();
    creature.neurons.insert(after, neuron);
    Ok(())
}
