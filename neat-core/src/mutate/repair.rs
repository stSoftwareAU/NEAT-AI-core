//! Making a creature whole after its connections or neurons have changed.

use super::MutationError;
use super::connect::{IF_ROLES, hears_itself};
use super::graph::Graph;
use super::squash::squash_of;
use crate::compact_exact_zero::finalise_exact_zero;
use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::compact_tags::CompactionTags;
use crate::creature::{SynapseExport, canonical_input_index, parse_synapse_type};
use crate::creature_type::Creature;
use crate::creature_validate::{ValidationFailure, reason};
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::if_graft::canonical_synapse_keys;
use crate::prune_cleanup::CleanupError;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

impl Creature {
    /// Make every neuron one that can be computed and is worth computing,
    /// answering whether anything changed.
    ///
    /// - With `forward_only`, the creature becomes forward-only: each connection
    ///   from a neuron to itself or an earlier one goes.
    /// - A hidden or constant neuron that feeds nothing goes, with all that fed
    ///   only it.
    /// - A hidden neuron or output that hears nothing is given a random
    ///   connection from an earlier neuron. So is an `IF`, for each role it
    ///   lacks; one with too few neurons before it becomes an `IDENTITY`.
    /// - A `MINIMUM` or `MAXIMUM` of one value becomes an `IDENTITY`. No
    ///   aggregate hears itself.
    /// - Connections of weight zero go, as in [`finalise_exact_zero`].
    ///
    /// The memetic record goes when anything changed. `random` is as in
    /// [`Creature::mutate`].
    ///
    /// # Errors
    /// See [`MutationError`]; a frozen neuron that would have to go is one, and
    /// a connection that leads to an input is another, unless `forward_only`
    /// drops it. The creature is then unchanged.
    pub fn repair(
        &mut self,
        forward_only: bool,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<bool, MutationError> {
        let mut whole = self.clone();
        whole.structure.forward_only |= forward_only;
        whole.sort_synapses();
        whole.drop_backward(forward_only)?;
        whole.refuse_hearing_inputs()?;
        whole.drop_unused()?;
        whole.hear_enough(random)?;
        let finish = || {
            finalise_exact_zero(whole.structure(), &[], &mut CompactionTags::default())
                .map_err(MutationError::Repair)
        };
        if whole.is_plainly_finished()? {
            debug_assert!(!finish()?.changed);
        } else {
            let finished = finish()?;
            if finished.changed {
                whole.replace_structure(finished.creature);
                whole.sort_synapses();
            }
        }
        if whole.structure() == self.structure() {
            return Ok(false);
        }
        whole.clear_memetic();
        *self = whole;
        Ok(true)
    }

    /// Whether [`finalise_exact_zero`], most of the time a repair takes, would
    /// find nothing to do. It answers `false` where telling is not simple.
    fn is_plainly_finished(&self) -> Result<bool, MutationError> {
        let structure = self.structure();
        let carried = |value: f64| (value as f32).is_finite();
        for neuron in &structure.neurons {
            if neuron.neuron_type == "constant" || !carried(neuron.bias) {
                return Ok(false);
            }
        }
        let mut last = None;
        for ((from, to, _), synapse) in canonical_synapse_keys(structure)
            .into_iter()
            .zip(&structure.synapses)
        {
            let ends = (from, to);
            // An `IF` can hear one neuron twice, in two roles that may be one.
            if from >= to
                || last.replace(ends) >= Some(ends)
                || synapse.weight as f32 == 0.0
                || !carried(synapse.weight)
                || (synapse.synapse_type.is_some()
                    && squash_of(&structure.neurons[to - structure.input])? != SquashType::If)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Refuse a creature with a connection that leads to an input, which has
    /// nothing to hear it with.
    pub(super) fn refuse_hearing_inputs(&self) -> Result<(), MutationError> {
        let structure = self.structure();
        let is_input = |uuid: &str| {
            canonical_input_index(uuid).is_some_and(|index| index < structure.input)
                && !structure.neurons.iter().any(|neuron| neuron.uuid == uuid)
        };
        match structure.synapses.iter().find(|s| is_input(&s.to_uuid)) {
            None => Ok(()),
            Some(SynapseExport {
                from_uuid, to_uuid, ..
            }) => Err(MutationError::Refused(ValidationFailure::topology(
                reason::INVALID_CONNECTION,
                format!("The connection from '{from_uuid}' leads to an input, '{to_uuid}'"),
            ))),
        }
    }

    /// Drop what an aggregate hears of itself, and with `all` every connection
    /// that does not run from an earlier neuron to a later one.
    fn drop_backward(&mut self, all: bool) -> Result<(), MutationError> {
        let graph = Graph::new(self.structure());
        let mut backward = Vec::new();
        for &(from, to) in graph.edges.iter().filter(|(from, to)| from >= to) {
            let to_input = to < graph.structure.input;
            if all || (from == to && !to_input && !hears_itself(squash_of(graph.neuron(to))?)) {
                let uuid = |index| Self::wire_uuid(self.structure(), index);
                backward.push((uuid(from), uuid(to)));
            }
        }
        for (from, to) in backward {
            for role in [SynapseType::Standard].into_iter().chain(IF_ROLES) {
                self.disconnect(&from, &to, role);
            }
        }
        Ok(())
    }

    /// Remove each hidden or constant neuron that feeds nothing, and all that
    /// fed only it.
    fn drop_unused(&mut self) -> Result<(), MutationError> {
        let graph = Graph::new(self.structure());
        let unused: Vec<String> = (self.structure().input..graph.first_output())
            .filter(|&index| graph.fed_by(index).next().is_none())
            .map(|index| graph.neuron(index).uuid.clone())
            .collect();
        if unused.is_empty() {
            return Ok(());
        }
        let mut structure = self.structure().clone();
        for uuid in unused {
            remove_with_orphan_cascade(&mut structure, &uuid);
        }
        check_frozen_structure(self.structure(), &structure, FrozenCheck::default())
            .map_err(|error| MutationError::Repair(CleanupError::FrozenTopology(error)))?;
        self.replace_structure(structure);
        Ok(())
    }

    /// Connect each neuron until it hears what its squash needs.
    fn hear_enough(&mut self, random: &mut dyn FnMut() -> f64) -> Result<(), MutationError> {
        let input = self.structure().input;
        let mut heard = vec![Vec::new(); self.structure().neurons.len()];
        let keys = canonical_synapse_keys(self.structure());
        for ((_, to, _), synapse) in keys.into_iter().zip(&self.structure().synapses) {
            let role = parse_synapse_type(synapse.synapse_type.as_deref());
            heard[to - input].push(role.if_role());
        }
        for (place, mut roles) in heard.into_iter().enumerate() {
            let neuron = &self.structure().neurons[place];
            if neuron.neuron_type == "constant" {
                continue;
            }
            let uuid = neuron.uuid.clone();
            let squash = squash_of(neuron)?;
            if roles.is_empty() {
                let role = match squash {
                    SquashType::If => IF_ROLES[0],
                    _ => SynapseType::Standard,
                };
                if self.hear_more(&uuid, input + place, [role], random)? {
                    roles.push(role);
                }
            }
            let enough = match squash {
                SquashType::If => {
                    let lacking = IF_ROLES.into_iter().filter(|role| !roles.contains(role));
                    self.hear_more(&uuid, input + place, lacking, random)?
                }
                SquashType::Minimum | SquashType::Maximum => roles.len() > 1,
                _ => true,
            };
            if !enough {
                self.carry(&uuid, "IDENTITY", random)?;
            }
        }
        Ok(())
    }
}
