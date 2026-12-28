//! The operators that change what a neuron computes: its squash, or its squash
//! and bias together.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::connect::{IF_ROLES, any_if_role, hears_itself, random_weight};
use super::find::Find;
use super::graph::Graph;
use super::serial_run::{depths, serial_runs};
use super::{Mutation, MutationError, MutationOptions, Resquash, draw};
use crate::compact_duplicate_synapses::repair_inward_synapses_unchecked;
use crate::creature::{
    CreatureError, NeuronExport, SynapseExport, parse_squash_name, synapse_type_name_from,
};
use crate::creature_type::Creature;
use crate::derivative::apply_derivative;
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// How often [`Creature::swap_neurons`] looks for a second neuron, and
/// [`hear_another`] guesses at a source.
const GUESSES: usize = 12;

/// How often each squash is drawn, against the others, by the name NEAT-AI
/// writes.
const DEFAULT_WEIGHTS: [(&str, f64); 35] = [
    ("ABSOLUTE", 14.0),
    ("ArcTan", 23.0),
    ("BENT_IDENTITY", 20.0),
    ("BIPOLAR", 1.0),
    ("BIPOLAR_SIGMOID", 1.0),
    ("COMPLEMENT", 1.0),
    ("Cosine", 15.0),
    ("Cube", 13.0),
    ("ELU", 33.0),
    ("Exponential", 2.0),
    ("GAUSSIAN", 10.0),
    ("GELU", 34.0),
    ("HARD_TANH", 21.0),
    ("IDENTITY", 1.0),
    ("IF", 1.0),
    ("ISRU", 12.0),
    ("LeakyReLU", 36.0),
    ("LOGISTIC", 25.0),
    ("LogSigmoid", 11.0),
    ("MAXIMUM", 1.0),
    ("MINIMUM", 1.0),
    ("Mish", 31.0),
    ("ReLU", 5.0),
    ("ReLU6", 3.0),
    ("SELU", 32.0),
    ("SINE", 16.0),
    ("SOFTSIGN", 22.0),
    ("Softplus", 24.0),
    ("SQRT", 1.0),
    ("SQUARE", 1.0),
    ("StdInverse", 1.0),
    ("STEP", 2.0),
    ("Swish", 35.0),
    ("TAN", 2.0),
    ("TANH", 30.0),
];

/// Where a neuron sits between the inputs and the outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum LayerBucket {
    /// Fed by nothing but inputs and constants.
    InputAdjacent,
    /// Between the other two.
    Mid,
    /// An output, or as deep as any hidden neuron is.
    OutputAdjacent,
}

/// How many connections a neuron hears.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum FanIn {
    /// Fewer than [`SquashEffect::fan_in_low_threshold`].
    Low,
    /// Between the thresholds.
    Medium,
    /// [`SquashEffect::fan_in_high_threshold`] or more.
    High,
}

/// The kind of place a neuron has in a creature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
#[allow(missing_docs)]
pub struct NeuronRole {
    pub layer: LayerBucket,
    pub fan_in: FanIn,
}

/// What changing a neuron's squash has done for creatures so far, which
/// [`super::MutationOperator::ModifySquash`] leans on (NEAT-AI#2457).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
#[non_exhaustive]
pub struct SquashEffect {
    /// The fewest changes to neurons of a role before its record is used.
    pub min_samples: u32,
    /// How much of the time the record is ignored.
    pub exploration_weight: f64,
    /// How much a better record counts for.
    pub boltzmann_beta: f64,
    /// See [`FanIn`].
    pub fan_in_low_threshold: usize,
    /// See [`FanIn`].
    pub fan_in_high_threshold: usize,
    /// The record of each role that has one.
    pub roles: Vec<RoleEffect>,
}

impl Default for SquashEffect {
    fn default() -> Self {
        Self {
            min_samples: 20,
            exploration_weight: 0.2,
            boltzmann_beta: 25.0,
            fan_in_low_threshold: 3,
            fan_in_high_threshold: 8,
            roles: Vec::new(),
        }
    }
}

/// The record of the neurons of one role.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
#[allow(missing_docs)]
pub struct RoleEffect {
    pub role: NeuronRole,
    /// How many changes it holds.
    pub sample_count: u32,
    /// How much the score has moved, on average, by the name of the new squash.
    pub ema: HashMap<String, f64>,
}

impl Creature {
    /// Give a neuron another squash.
    pub(super) fn modify_squash(
        &mut self,
        focus: Option<&[String]>,
        options: &MutationOptions,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let choices = Choices::new(options)?;
        let find = Find::new(self.structure(), focus)?;
        let Some(index) = find.guess(find.not_inputs(), random)? else {
            return Ok(None);
        };
        let neuron = find.neuron(index);
        if options.keep_output_squash && neuron.neuron_type == "output" {
            return Ok(None);
        }
        let old = squash_of(neuron)?;
        let (uuid, bias) = (neuron.uuid.clone(), neuron.bias);
        let effect = options.squash_effect.as_ref();
        let role = effect.map(|effect| self.role(index, effect));
        let record = effect.zip(role);

        let mut new = choices.draw(Some(old), record, random)?;
        if options.deep_chain_squash_bias > 0.0
            && new.is_some_and(|new| blocks_gradient(new.squash))
            && self.run_length(index) >= options.deep_chain_min_length
            && draw(random)? < options.deep_chain_squash_bias
        {
            new = choices.draw(Some(old), record, random)?;
        }
        let Some(new) = new else {
            return Ok(None);
        };

        let Some([name]) = self.recompute([(&uuid, new.name, bias)], random)? else {
            return Ok(None);
        };
        if parse_squash_name(&name)? == old {
            return Ok(None);
        }
        // A CRISPR graft marks its neurons, and this is no longer what it put there.
        if let Some(tags) = self.neuron_tags_mut(&uuid) {
            tags.remove("CRISPR");
        }
        let mut mutation = self.changed_at(uuid);
        mutation.resquash = role.map(|role| Resquash { role, squash: name });
        Ok(Some(mutation))
    }

    /// Swap the squash and bias of two hidden neurons.
    pub(super) fn swap_neurons(
        &mut self,
        focus: Option<&[String]>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let find = Find::new(self.structure(), focus)?;
        if find.not_outputs().len() < 2 {
            return Ok(None);
        }
        let Some(first) = find.guess(find.not_outputs(), random)? else {
            return Ok(None);
        };
        let first = find.neuron(first);
        let squash = squash_of(first)?;
        for _ in 0..GUESSES {
            let Some(second) = find.guess(find.not_outputs(), random)? else {
                continue;
            };
            let second = find.neuron(second);
            let other = squash_of(second)?;
            if other == squash && second.bias == first.bias {
                continue;
            }
            let (one, two) = (first.uuid.clone(), second.uuid.clone());
            let names = [first, second].map(|n| n.squash.clone().unwrap_or_default());
            let changes = [
                (&*one, &*names[1], second.bias),
                (&*two, &*names[0], first.bias),
            ];
            let swapped = self.recompute(changes, random)?;
            return Ok(swapped.map(|_| self.changed_at(one)));
        }
        Ok(None)
    }

    /// Give neurons a squash and a bias each, answering the squashes they end
    /// with, or `None`, with nothing changed, when one's connections cannot
    /// carry its new squash.
    fn recompute<const N: usize>(
        &mut self,
        changes: [(&str, &str, f64); N],
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<[String; N]>, MutationError> {
        let mut changed = self.clone();
        let mut squashes = [const { String::new() }; N];
        for (squash, (uuid, new, bias)) in squashes.iter_mut().zip(changes) {
            let Some(carried) = changed.carry(uuid, new, random)? else {
                return Ok(None);
            };
            carried.clone_into(squash);
            changed
                .set_bias(uuid, bias)
                .map_err(MutationError::Refused)?;
        }
        let check = FrozenCheck::default();
        if check_frozen_structure(self.structure(), changed.structure(), check).is_err() {
            return Ok(None);
        }
        *self = changed;
        Ok(Some(squashes))
    }

    /// Give the neuron called `uuid` a squash, and its connections the roles the
    /// squash hears, answering the squash it ends with.
    ///
    /// Only an `IF` hears roles, one at least of each. No aggregate hears itself,
    /// and a minimum or maximum of one value is an identity.
    pub(super) fn carry<'a>(
        &mut self,
        uuid: &str,
        mut name: &'a str,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<&'a str>, MutationError> {
        let new = parse_squash_name(name)?;
        let place = self.structure().neurons.iter().position(|n| n.uuid == uuid);
        let place = place.expect("the neuron was found here");
        let old = squash_of(&self.structure().neurons[place])?;
        if old == new {
            return Ok(Some(name));
        }
        if old == SquashType::If {
            let repair = repair_inward_synapses_unchecked(self.structure(), uuid, true)
                .map_err(MutationError::Repair)?;
            self.replace_synapse_rows(repair.rows.creature.synapses, &repair.rows.source_rows);
        }
        if !hears_itself(new) {
            self.disconnect(uuid, uuid, SynapseType::Standard);
            let feeds = |s: &SynapseExport| s.from_uuid == uuid;
            if self.structure().neurons[place].neuron_type == "hidden"
                && !self.structure().synapses.iter().any(feeds)
            {
                return Ok(None);
            }
            let hears = |s: &&SynapseExport| s.to_uuid == uuid;
            match self.structure().synapses.iter().filter(hears).count() {
                0 => return Ok(None),
                1 if new != SquashType::If => name = "IDENTITY",
                _ => {}
            }
        }
        self.set_squash(place, name);
        if new == SquashType::If && !self.hear_in_roles(uuid, place, random)? {
            return Ok(None);
        }
        Ok(Some(name))
    }

    /// Give each connection to a new `IF` a role, and connect it to more sources
    /// until it hears all three. Answers whether it does.
    fn hear_in_roles(
        &mut self,
        uuid: &str,
        place: usize,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<bool, MutationError> {
        let mut wanted = IF_ROLES.into_iter();
        let mut synapses = self.structure().synapses.clone();
        for synapse in synapses.iter_mut().rev().filter(|s| s.to_uuid == uuid) {
            let role = match wanted.next() {
                Some(role) => role,
                None => any_if_role(random)?,
            };
            synapse.synapse_type = synapse_type_name_from(role).map(str::to_owned);
        }
        let unmoved: Vec<Vec<usize>> = (0..synapses.len()).map(|row| vec![row]).collect();
        self.replace_synapse_rows(synapses, &unmoved);

        self.hear_more(uuid, self.structure().input + place, wanted, random)
    }

    /// Connect the neuron at `index`, called `uuid`, to another source for each
    /// of `roles`. Answers whether there were enough.
    pub(super) fn hear_more(
        &mut self,
        uuid: &str,
        index: usize,
        roles: impl IntoIterator<Item = SynapseType>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<bool, MutationError> {
        for role in roles {
            let Some(source) = self.another_source(uuid, index, random)? else {
                return Ok(false);
            };
            let weight = random_weight(1.0, random)?;
            self.connect(&source, uuid, role, weight)
                .map_err(MutationError::Refused)?;
        }
        Ok(true)
    }

    /// A neuron before `index`, not an output, that it does not hear yet.
    fn another_source(
        &self,
        uuid: &str,
        index: usize,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<String>, MutationError> {
        let structure = self.structure();
        let first_output = structure.input + structure.neurons.len() - structure.output;
        let unheard = |from: usize| {
            let from = Self::wire_uuid(structure, from);
            let heard = |s: &SynapseExport| s.from_uuid == from && s.to_uuid == uuid;
            (!structure.synapses.iter().any(heard)).then_some(from)
        };
        for _ in 0..GUESSES {
            let from = (draw(random)? * index as f64) as usize;
            if let Some(from) = unheard(from.min(first_output - 1)) {
                return Ok(Some(from));
            }
        }
        Ok((0..index.min(first_output)).find_map(unheard))
    }

    fn role(&self, index: usize, effect: &SquashEffect) -> NeuronRole {
        let structure = self.structure();
        let uuid = Self::wire_uuid(structure, index);
        let hears = structure.synapses.iter().filter(|s| s.to_uuid == uuid);
        let fan_in = match hears.count() {
            few if few < effect.fan_in_low_threshold => FanIn::Low,
            many if many >= effect.fan_in_high_threshold => FanIn::High,
            _ => FanIn::Medium,
        };
        let graph = Graph::new(structure);
        let layer = if graph.is_output(index) {
            LayerBucket::OutputAdjacent
        } else {
            let depths = depths(&graph);
            let deepest = depths[..graph.first_output()].iter().max();
            match depths[index] {
                0 | 1 => LayerBucket::InputAdjacent,
                depth if Some(&depth) == deepest => LayerBucket::OutputAdjacent,
                _ => LayerBucket::Mid,
            }
        };
        NeuronRole { layer, fan_in }
    }

    /// How many hidden neurons are in the serial run that `index` is part of.
    fn run_length(&self, index: usize) -> usize {
        let runs = serial_runs(&Graph::new(self.structure()));
        let own = runs.iter().find(|run| run.members.contains(&index));
        own.map_or(0, |run| run.members.len())
    }
}

/// A squash a neuron may be given.
#[derive(Clone, Copy)]
pub(super) struct Choice<'a> {
    pub(super) name: &'a str,
    squash: SquashType,
    weight: f64,
}

pub(super) struct Choices<'a>(Vec<Choice<'a>>);

impl<'a> Choices<'a> {
    pub(super) fn new(options: &'a MutationOptions) -> Result<Self, MutationError> {
        let weights: Vec<(&str, f64)> = match &options.squash_weights {
            Some(weights) => weights.iter().map(|(name, w)| (&**name, *w)).collect(),
            None => DEFAULT_WEIGHTS.to_vec(),
        };
        let choice = |(name, weight): (&'a str, f64)| {
            if !weight.is_finite() || weight <= 0.0 {
                return Err(MutationError::BadOption(format!(
                    "squashWeights: '{name}' must weigh a finite number greater than zero, \
                     was {weight}"
                )));
            }
            let squash = parse_squash_name(name)?;
            Ok(Choice {
                name,
                squash,
                weight,
            })
        };
        weights
            .into_iter()
            .map(choice)
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// Any but `old`: by `record` once it holds enough, and otherwise by weight.
    pub(super) fn draw(
        &self,
        old: Option<SquashType>,
        record: Option<(&SquashEffect, NeuronRole)>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Choice<'a>>, MutationError> {
        let differs = |choice: &Choice<'_>| Some(choice.squash) != old;
        let others = || self.0.iter().copied().filter(differs);
        if let Some((effect, role)) = record {
            let own = effect.roles.iter().find(|own| own.role == role);
            if let Some(own) = own.filter(|own| own.sample_count >= effect.min_samples)
                && draw(random)? >= effect.exploration_weight
            {
                let by_effect = others().map(|choice| {
                    let ema = own.ema.get(choice.name).copied().unwrap_or(0.0);
                    let weight = (effect.boltzmann_beta * ema).exp();
                    Choice { weight, ..choice }
                });
                if let Some(choice) = weighted(by_effect, random)? {
                    return Ok(Some(choice));
                }
            }
        }
        weighted(others(), random)
    }
}

/// One of `choices`, each as likely as it weighs. `None`, without a draw, when
/// there are none, or their weights add up to more than can be counted.
fn weighted<'a>(
    choices: impl Iterator<Item = Choice<'a>>,
    random: &mut dyn FnMut() -> f64,
) -> Result<Option<Choice<'a>>, MutationError> {
    let mut total = 0.0;
    let running: Vec<(Choice<'a>, f64)> = choices
        .map(|choice| {
            total += choice.weight;
            (choice, total)
        })
        .collect();
    if running.is_empty() || !total.is_finite() || total <= 0.0 {
        return Ok(None);
    }
    let target = draw(random)? * total;
    let chosen = running.iter().find(|(_, sum)| target < *sum);
    Ok(chosen.or(running.last()).map(|&(choice, _)| choice))
}

/// Whether nothing is learnt through `squash` more often than not: its slope is
/// zero over most of -8 to 8, or it hears only one of its sources
/// (NEAT-AI#3974).
fn blocks_gradient(squash: SquashType) -> bool {
    const SAMPLES: u8 = 160;
    if matches!(
        squash,
        SquashType::If | SquashType::Minimum | SquashType::Maximum
    ) {
        return true;
    }
    let flat = |sample: &u8| apply_derivative(squash, f32::from(*sample) * 0.1 - 7.95) == 0.0;
    (0..SAMPLES).filter(flat).count() > usize::from(SAMPLES / 2)
}

pub(super) fn squash_of(neuron: &NeuronExport) -> Result<SquashType, CreatureError> {
    parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
}
