//! A child as it is put together.

use std::collections::{HashMap, HashSet};

use super::parent::Parent;
use super::{CrossoverError, Source};
use crate::creature::{CreatureExport, NeuronExport, SynapseExport};
use crate::creature_load::DEFAULT_SEMANTIC_VERSION;
use crate::creature_type::{Creature, Extras, Tags};

pub(super) type Neuron = (NeuronExport, Extras);
pub(super) type Synapse = (SynapseExport, Extras);

/// The tag that says which way of crossing brought a neuron here.
pub(super) const APPROACH: &str = "approach";

/// A creature of these neurons and synapses, which may not be whole yet. It has
/// the shape of `like`, and nothing else of it.
pub(super) fn assemble(
    like: &CreatureExport,
    forward_only: bool,
    neurons: Vec<Neuron>,
    synapses: Vec<Synapse>,
) -> Creature {
    let (neurons, neuron_extras) = neurons.into_iter().unzip();
    let (synapses, synapse_extras) = synapses.into_iter().unzip();
    let mut child = Creature {
        structure: CreatureExport {
            input: like.input,
            output: like.output,
            neurons,
            synapses,
            semantic_version: Some(DEFAULT_SEMANTIC_VERSION.to_owned()),
            forward_only,
            memetic: None,
        },
        neuron_extras,
        synapse_extras,
        tags: Tags::default(),
        memetic: None,
    };
    child.sort_synapses();
    child
}

/// Whether `child` is one of its parents over again. Nothing is learned from one.
pub(super) fn copies_a_parent(child: &Creature, parents: [&Parent<'_>; 2]) -> bool {
    parents
        .iter()
        .any(|parent| is_copy(&child.structure, &parent.creature.structure))
}

/// Whether the two have the same neurons and synapses, in any order.
fn is_copy(child: &CreatureExport, parent: &CreatureExport) -> bool {
    if child.neurons.len() != parent.neurons.len() || child.synapses.len() != parent.synapses.len()
    {
        return false;
    }
    let neurons: HashMap<&str, &NeuronExport> = parent
        .neurons
        .iter()
        .map(|neuron| (neuron.uuid.as_str(), neuron))
        .collect();
    let same = child.neurons.iter().all(|neuron| {
        neurons.get(neuron.uuid.as_str()).is_some_and(|other| {
            neuron.neuron_type == other.neuron_type
                && neuron.bias == other.bias
                && neuron.squash == other.squash
                && neuron.is_frozen() == other.is_frozen()
        })
    });
    same && {
        let synapses: HashSet<_> = parent.synapses.iter().map(synapse_content).collect();
        child
            .synapses
            .iter()
            .all(|synapse| synapses.contains(&synapse_content(synapse)))
    }
}

fn synapse_content(synapse: &SynapseExport) -> (&str, &str, Option<&str>, u64, bool) {
    (
        &synapse.from_uuid,
        &synapse.to_uuid,
        synapse.synapse_type.as_deref(),
        synapse.weight.to_bits(),
        synapse.is_frozen(),
    )
}

/// How many times a UUID that is taken is asked for again.
const MOST_ATTEMPTS: usize = 1_000;

impl Source<'_> {
    /// A UUID that is not in `used`, where it is now.
    pub(super) fn fresh_uuid(
        &mut self,
        used: &mut HashSet<String>,
    ) -> Result<String, CrossoverError> {
        let mut last = String::new();
        for _ in 0..MOST_ATTEMPTS {
            last = (self.uuid)();
            if last.is_empty() {
                break;
            }
            if used.insert(last.clone()) {
                return Ok(last);
            }
        }
        Err(CrossoverError::BadUuid(last))
    }
}
