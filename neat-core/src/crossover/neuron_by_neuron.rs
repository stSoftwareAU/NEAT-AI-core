//! A child that has each neuron from one parent or the other.

use std::collections::HashSet;
use std::ops::Range;

use super::child::{APPROACH, Neuron, assemble, copies_a_parent};
use super::order::order;
use super::parent::Parent;
use super::{CrossoverError, MaybeChild, Source};
use crate::creature::{NeuronExport, SynapseExport, input_wire_uuid};
use crate::creature_type::{Creature, Extras};
use crate::if_graft::canonical_synapse_keys;
use crate::mutate::random_weight;

/// Which parent each neuron of a child is from, by its number.
pub(super) struct Chosen<'a> {
    from: Vec<Option<&'a Parent<'a>>>,
}

impl<'a> Chosen<'a> {
    fn parent(&self, number: usize) -> &'a Parent<'a> {
        self.from[number].expect("a chosen neuron")
    }

    /// The parent that a neuron is from, and where that parent has it.
    fn origin(&self, number: usize) -> (&'a Parent<'a>, usize) {
        let parent = self.parent(number);
        let place = parent.place(number);
        (
            parent,
            place.expect("a neuron is from a parent that has it"),
        )
    }

    /// The version of a neuron, not an input, that the child has.
    pub(super) fn neuron(&self, number: usize) -> &'a NeuronExport {
        let (parent, place) = self.origin(number);
        parent.neuron(place)
    }

    /// The number of each neuron that this version hears, once for each synapse.
    pub(super) fn sources(&self, number: usize) -> impl Iterator<Item = usize> + use<'a> {
        let (parent, place) = self.origin(number);
        parent.heard_by(place).map(|(_, from)| parent.numbers[from])
    }
}

/// Cross the parents neuron by neuron. The father may have been grafted.
pub(super) fn cross(
    mother: &Parent<'_>,
    father: &Parent<'_>,
    forward_only: bool,
    source: &mut Source<'_>,
) -> MaybeChild {
    let parents = [mother, father];
    let chosen = choose(parents, source)?;
    let input = mother.input();
    let outputs = mother.size() - mother.creature.structure.output..mother.size();
    let inner = reached(&chosen, input, outputs.clone());
    let Some(inner) = order(parents, &chosen, inner) else {
        return Ok(None);
    };
    let numbers: Vec<usize> = (0..input).chain(inner).chain(outputs).collect();
    let mut places = vec![None; chosen.from.len()];
    for (place, &number) in numbers.iter().enumerate() {
        places[number] = Some(place);
    }

    let neurons = give_neurons(mother, &chosen, &numbers[input..], source)?;
    let name = |place: usize| match place.checked_sub(input) {
        Some(listed) => neurons[listed].0.uuid.clone(),
        None => input_wire_uuid(place),
    };
    let mut synapses = Vec::new();
    for (to, &number) in numbers.iter().enumerate().skip(input) {
        let (parent, place) = chosen.origin(number);
        for (row, from) in parent.heard_by(place) {
            let from = places[parent.numbers[from]].expect("a child has all that it hears");
            if forward_only && from >= to {
                continue;
            }
            let (mut synapse, extras) = parent.synapse_to_give(row);
            synapse.from_uuid = name(from);
            synapse.to_uuid = name(to);
            synapses.push((synapse, extras));
        }
    }
    let shape = mother.creature.structure();
    let mut child = assemble(shape, forward_only, neurons, synapses);
    if copies_a_parent(&child, parents) {
        return Ok(None);
    }
    if forward_only {
        reconnect(&mut child, &numbers, &places, parents, source)?;
    }
    Ok(Some(child))
}

/// Take each neuron from the mother or the father, one draw for each that he has.
///
/// A frozen version is taken without a draw, the mother's before the father's.
/// What a taken neuron hears is taken too: it can be the father's alone.
fn choose<'a>(
    [mother, father]: [&'a Parent<'a>; 2],
    source: &mut Source<'_>,
) -> Result<Chosen<'a>, CrossoverError> {
    let input = mother.input();
    let mut from: Vec<Option<&Parent<'_>>> = vec![None; mother.size() + father.size()];
    let mut taken: Vec<usize> = mother.numbers[input..].to_vec();
    for &number in &taken {
        from[number] = Some(mother);
    }
    for place in input..father.size() {
        let number = father.numbers[place];
        let hers = mother.place(number).map(|place| mother.neuron(place));
        let his = if hers.is_some_and(NeuronExport::is_frozen) {
            false
        } else {
            father.neuron(place).is_frozen() || source.second_of_two()?
        };
        if his {
            if hers.is_none() {
                taken.push(number);
            }
            from[number] = Some(father);
        }
    }
    let mut next = 0;
    while let Some(&number) = taken.get(next) {
        next += 1;
        let parent = from[number].expect("it was taken");
        let place = parent.place(number).expect("it is from this parent");
        for (_, heard) in parent.heard_by(place) {
            let number = parent.numbers[heard];
            if from[number].is_some() {
                continue;
            }
            from[number] = Some(parent);
            if heard < input {
                // An input is the same in both. NEAT-AI asked all the same, and
                // this keeps a recorded run on its course.
                source.draw()?;
            } else {
                taken.push(number);
            }
        }
    }
    Ok(Chosen { from })
}

/// The hidden and constant neurons that an output depends on.
fn reached(chosen: &Chosen<'_>, input: usize, outputs: Range<usize>) -> Vec<usize> {
    let mut seen = vec![false; chosen.from.len()];
    seen[..input].fill(true);
    seen[outputs.clone()].fill(true);
    let mut queue: Vec<usize> = outputs.collect();
    let mut inner = Vec::new();
    while let Some(number) = queue.pop() {
        for from in chosen.sources(number) {
            if !std::mem::replace(&mut seen[from], true) {
                inner.push(from);
                queue.push(from);
            }
        }
    }
    inner
}

/// The neurons with `numbers`, none an input, under the names they have in the
/// child.
///
/// A grafted neuron gets its own name back, unless another has it.
fn give_neurons(
    mother: &Parent<'_>,
    chosen: &Chosen<'_>,
    numbers: &[usize],
    source: &mut Source<'_>,
) -> Result<Vec<Neuron>, CrossoverError> {
    let mut neurons = Vec::with_capacity(numbers.len());
    let mut own_names = Vec::new();
    for &number in numbers {
        let (parent, place) = chosen.origin(number);
        let (mut neuron, mut extras) = parent.neuron_to_give(place);
        if let Some(hers) = mother.place(number) {
            let hers = &mother.neuron(hers).uuid;
            if *hers != neuron.uuid {
                extras.tags.set(APPROACH, "graft");
                own_names.push((neurons.len(), std::mem::take(&mut neuron.uuid)));
                neuron.uuid.clone_from(hers);
            }
        }
        neurons.push((neuron, extras));
    }

    let mut used: HashSet<String> = HashSet::with_capacity(neurons.len());
    let mut twice = Vec::new();
    for (index, (neuron, _)) in neurons.iter().enumerate() {
        if !used.insert(neuron.uuid.clone()) {
            twice.push(index);
        }
    }
    for index in twice {
        neurons[index].0.uuid = source.fresh_uuid(&mut used)?;
    }
    for (index, own) in own_names {
        if used.insert(own.clone()) {
            let hers = std::mem::replace(&mut neurons[index].0.uuid, own);
            used.remove(&hers);
        }
    }
    Ok(neurons)
}

/// Connect again what lost its last connection because it would have run
/// backwards in the child: a neuron that hears nothing, or a constant that feeds
/// nothing.
///
/// The first of a parent's connections that runs forwards is taken, the mother's
/// before the father's. When there is none, the weight is random, from the first
/// input or to the next neuron that is no constant.
fn reconnect(
    child: &mut Creature,
    numbers: &[usize],
    places: &[Option<usize>],
    parents: [&Parent<'_>; 2],
    source: &mut Source<'_>,
) -> Result<(), CrossoverError> {
    let input = child.structure.input;
    let mut hears = vec![false; numbers.len()];
    let mut feeds = vec![false; numbers.len()];
    for (from, to, _) in canonical_synapse_keys(&child.structure) {
        (feeds[from], hears[to]) = (true, true);
    }
    let listed = child.structure.neurons.iter().zip(input..);
    let (constants, others): (Vec<_>, Vec<_>) =
        listed.partition(|(neuron, _)| neuron.neuron_type == "constant");
    let place = |(_, place): &(&NeuronExport, usize)| *place;
    let (constants, others): (Vec<usize>, Vec<usize>) = (
        constants.iter().map(place).collect(),
        others.iter().map(place).collect(),
    );

    let mut give = |ends: (usize, usize), old: Option<(&Parent<'_>, usize)>| {
        let (weight, synapse_type) = match old {
            Some((parent, row)) => {
                let synapse = &parent.creature.structure.synapses[row];
                (synapse.weight, synapse.synapse_type.clone())
            }
            None => (random_weight(1.0, source.random)?, None),
        };
        child.structure.synapses.push(SynapseExport {
            from_uuid: Creature::wire_uuid(&child.structure, ends.0),
            to_uuid: Creature::wire_uuid(&child.structure, ends.1),
            weight,
            synapse_type,
            frozen: None,
        });
        child.synapse_extras.push(Extras::default());
        Ok::<_, CrossoverError>(())
    };
    let here = |parent: &Parent<'_>, theirs: usize| places[parent.numbers[theirs]];
    for &to in others.iter().filter(|&&to| !hears[to]) {
        let old = parents.into_iter().find_map(|parent| {
            let mut heard = parent.heard_by(parent.place(numbers[to])?);
            heard.find_map(|(row, from)| {
                let from = here(parent, from).filter(|&from| from < to)?;
                Some((from, (parent, row)))
            })
        });
        let (from, old) = old.map_or((0, None), |(from, old)| (from, Some(old)));
        give((from, to), old)?;
        feeds[from] = true;
    }
    for &from in constants.iter().filter(|&&from| !feeds[from]) {
        let old = parents.into_iter().find_map(|parent| {
            let mut fed = parent.fed_by(parent.place(numbers[from])?);
            fed.find_map(|(row, to)| {
                let to = here(parent, to).filter(|&to| to > from)?;
                Some((to, (parent, row)))
            })
        });
        // The outputs come after every constant.
        let (to, old) = old.map_or((others[0], None), |(to, old)| (to, Some(old)));
        give((from, to), old)?;
    }
    child.sort_synapses();
    Ok(())
}
