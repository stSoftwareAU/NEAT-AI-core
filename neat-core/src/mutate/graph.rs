//! A creature's edges by index, as the mutation operators read them.

use super::MutationError;
use crate::creature::{CreatureExport, NeuronExport};
use crate::creature_type::Creature;
use crate::if_graft::canonical_synapse_keys;

/// The `(from, to)` indices of an edge, inputs first. An `IF` can hear one
/// source in several roles; they are one edge here.
pub(super) type Edge = (usize, usize);

/// A creature's edges by index.
pub(super) struct Graph<'a> {
    pub(super) structure: &'a CreatureExport,
    /// In order of source, then target.
    pub(super) edges: Vec<Edge>,
    /// What each neuron hears, in order.
    sources: Vec<Vec<usize>>,
    pub(super) size: usize,
}

impl<'a> Graph<'a> {
    pub(super) fn new(structure: &'a CreatureExport) -> Self {
        let keys = canonical_synapse_keys(structure);
        let mut edges: Vec<Edge> = keys.into_iter().map(|(from, to, _)| (from, to)).collect();
        edges.sort_unstable();
        edges.dedup();
        let size = structure.input + structure.neurons.len();
        let mut sources = vec![Vec::new(); size];
        for &(from, to) in &edges {
            sources[to].push(from);
        }
        Self {
            structure,
            edges,
            sources,
            size,
        }
    }

    /// Whether each neuron is in focus.
    pub(super) fn focus(&self, names: Option<&[String]>) -> Result<Vec<bool>, MutationError> {
        let Some(names) = names else {
            return Ok(vec![true; self.size]);
        };
        let mut queue = resolve(self.structure, names)?;
        queue.extend(self.self_connected());
        let mut found = vec![false; self.size];
        while let Some(index) = queue.pop() {
            if !std::mem::replace(&mut found[index], true) {
                queue.extend(self.fed_by(index));
            }
        }
        Ok(found)
    }

    /// The neurons `index` feeds, itself included when it does.
    pub(super) fn fed_by(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.edges.partition_point(|&(from, _)| from < index);
        self.edges[start..]
            .iter()
            .take_while(move |(from, _)| *from == index)
            .map(|&(_, to)| to)
    }

    /// The neurons `index` hears, itself included when it does.
    pub(super) fn heard_by(&self, index: usize) -> &[usize] {
        &self.sources[index]
    }

    /// Whether `to` hears `from`, in any role.
    pub(super) fn connects(&self, from: usize, to: usize) -> bool {
        self.sources[to].binary_search(&from).is_ok()
    }

    pub(super) fn self_connected(&self) -> impl Iterator<Item = usize> + '_ {
        self.edges
            .iter()
            .filter(|(from, to)| from == to)
            .map(|&(from, _)| from)
    }

    pub(super) fn neuron(&self, index: usize) -> &'a NeuronExport {
        &self.structure.neurons[index - self.structure.input]
    }

    /// Whether `index` is an input or a constant, which hears nothing.
    pub(super) fn is_source_only(&self, index: usize) -> bool {
        index < self.structure.input || self.neuron(index).neuron_type == "constant"
    }

    /// The outputs are the last neurons.
    pub(super) fn first_output(&self) -> usize {
        self.size - self.structure.output
    }

    pub(super) fn is_output(&self, index: usize) -> bool {
        index >= self.first_output()
    }
}

/// The indices of the neurons called `names`, in that order.
pub(super) fn resolve(
    structure: &CreatureExport,
    names: &[String],
) -> Result<Vec<usize>, MutationError> {
    let size = structure.input + structure.neurons.len();
    let find = |name: &String| {
        (0..size)
            .find(|&index| Creature::wire_uuid(structure, index) == *name)
            .ok_or_else(|| MutationError::UnknownFocus(name.clone()))
    };
    names.iter().map(find).collect()
}
