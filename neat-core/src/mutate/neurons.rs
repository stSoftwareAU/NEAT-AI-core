//! The operators that add a neuron, or take one away.

use super::connect::{IF_ROLES, random_weight};
use super::find::Find;
use super::graph::Graph;
use super::squash::Choices;
use super::{Mutation, MutationError, MutationOptions, draw, pick};
use crate::compact_unused_tags::NEWBORN_GRACE_TAG;
use crate::creature::{
    NeuronExport, SynapseExport, is_if_squash, parse_synapse_type, squash_name_from,
};
use crate::creature_type::Creature;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

impl Creature {
    /// Add a hidden neuron that hears one earlier neuron and feeds one later one.
    pub(super) fn add_neuron(
        &mut self,
        focus: Option<&[String]>,
        options: &MutationOptions,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let choices = Choices::new(options)?;
        let structure = self.structure();
        let graph = Graph::new(structure);
        let in_focus = match focus {
            None => None,
            Some(_) => Some(graph.focus(focus)?),
        };

        let bias = draw(random)? * 0.2 - 0.1;
        let Some(squash) = choices.draw(None, None, random)? else {
            return Ok(None);
        };
        let uuid = self.new_uuid(random)?;
        let constants = structure.neurons.iter();
        let constants = constants.take_while(|n| n.neuron_type == "constant");
        let hidden = structure.input..graph.first_output() + 1;
        let guess = hidden.start + (draw(random)? * hidden.len() as f64) as usize;
        let at = guess.max(structure.input + constants.count());

        let focused = |index: &usize| in_focus.as_ref().is_some_and(|focus| focus[*index]);
        let mut sources: Vec<usize> = (0..at).filter(focused).collect();
        if sources.is_empty() {
            sources = (0..at).collect();
        }
        let mut targets: Vec<usize> = (at..graph.size).filter(focused).collect();
        if targets.is_empty() {
            // NEAT-AI also drew the new neuron itself, and then took the next.
            targets = [at].into_iter().chain(at..graph.size).collect();
        }
        let (Some(&source), Some(&target)) = (pick(&sources, random)?, pick(&targets, random)?)
        else {
            return Ok(None);
        };
        let mut takers = (target..graph.size).chain(at..target);
        let Some(target) = takers.find(|&index| graph.takes_edges(index)) else {
            return Ok(None);
        };
        let source = Self::wire_uuid(structure, source);
        let heard = random_weight(1.0, random)?;
        let fed = random_weight(options.structural_weight_scale, random)?;
        let role = graph.new_role(target, random)?;
        let target = Self::wire_uuid(structure, target);

        let mut changed = self.clone();
        let neuron = NeuronExport {
            id: None,
            neuron_type: "hidden".to_owned(),
            uuid: uuid.clone(),
            bias,
            squash: Some(squash_name_from(SquashType::Identity).to_owned()),
            tags: None,
            frozen: None,
        };
        changed.insert_neuron(at - self.structure().input, neuron);
        changed
            .connect(&source, &uuid, SynapseType::Standard, heard)
            .and_then(|()| changed.connect(&uuid, &target, role, fed))
            .map_err(MutationError::Refused)?;
        if changed.carry(&uuid, squash.name, random)?.is_none() {
            // An `IF` with too few neurons before it.
            changed.carry(&uuid, "IDENTITY", random)?;
        }
        let rounds = options.structural_newborn_grace_rounds;
        if rounds > 0
            && let Some(tags) = changed.neuron_tags_mut(&uuid)
        {
            tags.set(NEWBORN_GRACE_TAG, &rounds.to_string());
        }
        *self = changed;
        Ok(Some(self.changed_at(uuid)))
    }

    /// Remove a hidden or constant neuron.
    pub(super) fn remove_neuron(
        &mut self,
        focus: Option<&[String]>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let find = Find::new(self.structure(), focus)?;
        let Some(index) = find.guess_removable(random)? else {
            return Ok(None);
        };
        let site = find.neuron(index).uuid.clone();
        let mut changed = self.clone();
        changed.replace_structure(Graph::new(self.structure()).without_neuron(index)?);
        changed.simplify_ifs(random)?;
        Ok(self.become_unless_frozen(changed, site))
    }

    /// Make an `IDENTITY` of every `IF` that no longer hears all three roles.
    fn simplify_ifs(&mut self, random: &mut dyn FnMut() -> f64) -> Result<(), MutationError> {
        let structure = self.structure();
        let short = |neuron: &&NeuronExport| {
            let hears = |role: SynapseType| {
                let plays = |s: &SynapseExport| {
                    s.to_uuid == neuron.uuid
                        && parse_synapse_type(s.synapse_type.as_deref()).if_role() == role
                };
                structure.synapses.iter().any(plays)
            };
            is_if_squash(neuron.squash.as_deref()) && !IF_ROLES.into_iter().all(hears)
        };
        let short = structure.neurons.iter().filter(short);
        let short: Vec<String> = short.map(|neuron| neuron.uuid.clone()).collect();
        for uuid in short {
            self.carry(&uuid, "IDENTITY", random)?;
        }
        Ok(())
    }

    /// A UUID that no neuron here has.
    fn new_uuid(&self, random: &mut dyn FnMut() -> f64) -> Result<String, MutationError> {
        loop {
            let uuid = random_uuid(random)?;
            if !self.structure().neurons.iter().any(|n| n.uuid == uuid) {
                return Ok(uuid);
            }
        }
    }
}

/// A version 4 UUID.
pub(crate) fn random_uuid(random: &mut dyn FnMut() -> f64) -> Result<String, MutationError> {
    let mut bits = 0_u128;
    for _ in 0..4 {
        let word = (draw(random)? * 2_f64.powi(32)) as u32;
        bits = bits << 32 | u128::from(word);
    }
    bits = bits & !(0xf << 76) | 0x4 << 76;
    bits = bits & !(0x3 << 62) | 0x2 << 62;
    let hex = format!("{bits:032x}");
    let parts = [
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..],
    ];
    Ok(parts.join("-"))
}
