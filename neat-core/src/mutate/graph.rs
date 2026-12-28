//! A creature's edges by index, as the mutation operators read them.

use std::ops::Deref;

use super::MutationError;
use crate::creature::{CreatureExport, NeuronExport};
use crate::creature_type::Creature;
use crate::depth::Wiring;

/// A creature's edges by index.
pub(super) struct Graph<'a> {
    pub(super) structure: &'a CreatureExport,
    wiring: Wiring,
}

impl Deref for Graph<'_> {
    type Target = Wiring;

    fn deref(&self) -> &Wiring {
        &self.wiring
    }
}

impl<'a> Graph<'a> {
    pub(super) fn new(structure: &'a CreatureExport) -> Self {
        Self {
            structure,
            wiring: Wiring::of(structure),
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

    pub(super) fn self_connected(&self) -> impl Iterator<Item = usize> + '_ {
        self.edges
            .iter()
            .filter(|(from, to)| from == to)
            .map(|&(from, _)| from)
    }

    pub(super) fn neuron(&self, index: usize) -> &'a NeuronExport {
        &self.structure.neurons[index - self.structure.input]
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
