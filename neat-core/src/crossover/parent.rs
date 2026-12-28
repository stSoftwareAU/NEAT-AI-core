//! What crossover reads of a parent.

use std::collections::HashMap;

use super::pairing::{Heard, pairs};
use crate::creature::{CreatureExport, NeuronExport, SynapseExport};
use crate::creature_load::is_placeholder_uuid;
use crate::creature_type::{Creature, Extras};
use crate::if_graft::canonical_synapse_keys;

/// A parent, whose neurons are known by position, the inputs first.
///
/// Neurons that the parents share have one number, and any other a number of
/// its own. The mother's numbers are her positions.
pub(super) struct Parent<'a> {
    pub(super) creature: &'a Creature,
    pub(super) numbers: Vec<usize>,
    /// The position of each number, where this parent has it.
    places: Vec<Option<usize>>,
    /// The ends of each synapse, by position.
    pub(super) ends: Vec<(usize, usize)>,
    /// The rows of the synapses into each neuron.
    into: Vec<Vec<usize>>,
}

impl<'a> Parent<'a> {
    /// Both parents, numbered.
    pub(super) fn both(mother: &'a Creature, father: &'a Creature) -> [Self; 2] {
        let (hers, his) = (mother.structure(), father.structure());
        let size = |structure: &CreatureExport| structure.input + structure.neurons.len();
        let known: HashMap<&str, usize> = hers
            .neurons
            .iter()
            .map(|neuron| neuron.uuid.as_str())
            .zip(hers.input..)
            .collect();
        let mut new = size(hers)..;
        let his_own = his.neurons.iter().map(|neuron| {
            let shared = known.get(neuron.uuid.as_str());
            shared
                .filter(|_| !is_placeholder_uuid(&neuron.uuid))
                .copied()
                .unwrap_or_else(|| new.next().expect("a range without an end"))
        });
        let numbers: Vec<usize> = (0..his.input).chain(his_own).collect();
        let count = size(hers) + size(his);
        [
            Self::new(mother, (0..size(hers)).collect(), count),
            Self::new(father, numbers, count),
        ]
    }

    fn new(creature: &'a Creature, numbers: Vec<usize>, count: usize) -> Self {
        let ends: Vec<(usize, usize)> = canonical_synapse_keys(creature.structure())
            .into_iter()
            .map(|(from, to, _)| (from, to))
            .collect();
        let mut into = vec![Vec::new(); numbers.len()];
        for (row, &(_, to)) in ends.iter().enumerate() {
            into[to].push(row);
        }
        let mut parent = Self {
            creature,
            numbers,
            places: vec![None; count],
            ends,
            into,
        };
        parent.find_places();
        parent
    }

    fn find_places(&mut self) {
        self.places.fill(None);
        for (place, &number) in self.numbers.iter().enumerate() {
            self.places[number] = Some(place);
        }
    }

    pub(super) const fn input(&self) -> usize {
        self.creature.structure.input
    }

    pub(super) const fn size(&self) -> usize {
        self.numbers.len()
    }

    /// Where the neuron with `number` is, if this parent has it.
    pub(super) fn place(&self, number: usize) -> Option<usize> {
        self.places[number]
    }

    /// The neuron at `place`, which is not an input.
    pub(super) fn neuron(&self, place: usize) -> &'a NeuronExport {
        &self.creature.structure.neurons[place - self.input()]
    }

    /// The neuron at `place` with its tags, for a child.
    pub(super) fn neuron_to_give(&self, place: usize) -> (NeuronExport, Extras) {
        let mut neuron = self.neuron(place).clone();
        neuron.id = None;
        let extras = &self.creature.neuron_extras[place - self.input()];
        (neuron, tags_only(extras))
    }

    /// The synapse in `row` with its tags, for a child.
    pub(super) fn synapse_to_give(&self, row: usize) -> (SynapseExport, Extras) {
        let synapse = self.creature.structure.synapses[row].clone();
        (synapse, tags_only(&self.creature.synapse_extras[row]))
    }

    /// Each synapse into the neuron at `place`: its row and where it is from.
    pub(super) fn heard_by(&self, place: usize) -> impl Iterator<Item = (usize, usize)> {
        self.into[place].iter().map(|&row| (row, self.ends[row].0))
    }

    /// Each synapse out of the neuron at `place`: its row and where it goes.
    pub(super) fn fed_by(&self, place: usize) -> impl Iterator<Item = (usize, usize)> {
        let rows = self.ends.iter().enumerate();
        rows.filter(move |(_, ends)| ends.0 == place)
            .map(|(row, ends)| (row, ends.1))
    }

    pub(super) fn weight(&self, row: usize) -> f64 {
        self.creature.structure.synapses[row].weight
    }

    /// The positions of the hidden neurons.
    pub(super) fn hidden(&self) -> impl Iterator<Item = usize> {
        (self.input()..self.size()).filter(|&place| self.neuron(place).neuron_type == "hidden")
    }

    /// What the neuron at `place` hears, by the number of each source. The last
    /// role of a source stands for them all.
    pub(super) fn heard(&self, place: usize) -> Heard {
        let mut heard: Heard = Vec::with_capacity(self.into[place].len());
        for (row, from) in self.heard_by(place) {
            let (from, weight) = (self.numbers[from], self.weight(row));
            match heard.last_mut().filter(|last| last.0 == from) {
                Some(last) => last.1 = weight,
                None => heard.push((from, weight)),
            }
        }
        heard
    }

    /// Give this father's hidden neurons the numbers of hers that they are most
    /// like, where the parents do not share them already.
    pub(super) fn graft_onto(&mut self, mother: &Self) {
        let not_hers = |place: usize| {
            mother
                .place(self.numbers[place])
                .is_none_or(|hers| mother.neuron(hers).neuron_type != "hidden")
        };
        let his: Vec<usize> = self.hidden().filter(|&place| not_hers(place)).collect();
        let hers: Vec<usize> = mother
            .hidden()
            .filter(|&place| self.place(mother.numbers[place]).is_none())
            .collect();
        for (her_place, his_place) in pairs((mother, &hers), (self, &his)) {
            self.numbers[his_place] = mother.numbers[her_place];
        }
        self.find_places();
    }
}

/// A child does not take what training recorded of its parents.
fn tags_only(extras: &Extras) -> Extras {
    Extras {
        tags: extras.tags.clone(),
        trace: None,
    }
}
