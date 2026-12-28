//! A child of parents that share next to nothing: the mother, with something of
//! the father's in her.

use std::collections::{HashMap, HashSet, VecDeque};

use super::child::{APPROACH, Neuron, Synapse, assemble, copies_a_parent};
use super::pairing::pairs;
use super::parent::Parent;
use super::{MaybeChild, Source};
use crate::creature::{NeuronExport, SynapseExport, input_wire_uuid, parse_synapse_type};
use crate::creature_type::{Creature, Extras};
use crate::mutate::random_weight;
use crate::synapse_type::SynapseType;

/// The most neurons in a piece. The fewest is two.
const LARGEST_PIECE: usize = 5;
/// How many of the best pieces one is picked from.
const PIECES_TO_PICK_FROM: usize = 3;
/// What a piece keeps of the weights of its inputs: this, and up to the next
/// share more. A planted neuron should not drown out hers.
const KEPT_OF_INPUTS: f64 = 0.3;
const KEPT_OF_INPUTS_RANGE: f64 = 0.4;
/// The scale of the weight from a piece to an output, and what is kept of it.
const FEED_SCALE: f64 = 0.5;
const KEPT_OF_FEED: f64 = 0.5;
/// The mother's least share of a blended weight, and how much more she may have.
const HER_SHARE: f64 = 0.6;
const HER_SHARE_RANGE: f64 = 0.3;
/// What a neuron keeps of the weight of an input that only the father reads.
const KEPT_OF_HIS_INPUT: f64 = 0.5;

/// Her neurons and synapses, for a child to start with.
fn hers(mother: &Parent<'_>) -> (Vec<Neuron>, Vec<Synapse>) {
    (
        (mother.input()..mother.size())
            .map(|place| mother.neuron_to_give(place))
            .collect(),
        (0..mother.ends.len())
            .map(|row| mother.synapse_to_give(row))
            .collect(),
    )
}

/// Blend some of his weights into hers.
///
/// Each of her hidden neurons is paired with the one of his that it is most
/// like. What both hear from an input, and what both feed to an output, gets a
/// weight between theirs. An input that only his hears is added with a part of
/// its weight. One draw is her share.
pub(super) fn blend(
    mother: &Parent<'_>,
    father: &Parent<'_>,
    source: &mut Source<'_>,
) -> MaybeChild {
    let (neurons, mut synapses) = hers(mother);
    let his: Vec<usize> = father.hidden().collect();
    let hidden: Vec<usize> = mother.hidden().collect();
    let pairs = pairs((father, &his), (mother, &hidden));
    let his_for: HashMap<usize, usize> = pairs.iter().map(|&(his, hers)| (hers, his)).collect();

    let input = mother.input();
    let output_offset = |parent: &Parent<'_>| parent.size() - parent.creature.structure().output;
    let role = |parent: &Parent<'_>, row: usize| {
        let synapse = &parent.creature.structure().synapses[row];
        parse_synapse_type(synapse.synapse_type.as_deref())
    };
    // His weights: from an input to a hidden neuron, whatever the role, and from
    // any neuron to an output, by role.
    let mut from_input = HashMap::new();
    let mut to_output = HashMap::new();
    for (row, &(from, to)) in father.ends.iter().enumerate() {
        if let Some(output) = to.checked_sub(output_offset(father)) {
            to_output.insert((from, output, role(father, row)), father.weight(row));
        } else if from < input {
            from_input.insert((from, to), father.weight(row));
        }
    }

    let her_share = HER_SHARE + source.draw()? * HER_SHARE_RANGE;
    let mut heard = HashSet::new();
    for (row, &(from, to)) in mother.ends.iter().enumerate() {
        let his = if from < input {
            if role(mother, row) == SynapseType::Standard {
                heard.insert((from, to));
            }
            his_for.get(&to).and_then(|&to| from_input.get(&(from, to)))
        } else {
            to.checked_sub(output_offset(mother)).and_then(|output| {
                let from = *his_for.get(&from)?;
                to_output.get(&(from, output, role(mother, row)))
            })
        };
        if let Some(his) = his {
            let weight = &mut synapses[row].0.weight;
            *weight = her_share * *weight + (1.0 - her_share) * his;
        }
    }
    for (his, hers) in pairs {
        for (from, weight) in father.heard(his) {
            // An input has the same number in both.
            if from < input && !heard.contains(&(from, hers)) {
                let to = &mother.neuron(hers).uuid;
                synapses.push(new_synapse(
                    input_wire_uuid(from),
                    to.clone(),
                    weight * KEPT_OF_HIS_INPUT,
                ));
            }
        }
    }
    Ok(new_child([mother, father], neurons, synapses))
}

/// Plant a piece of him in her: a few hidden neurons that work together.
///
/// Its first neurons hear the inputs that they heard in him, with a part of the
/// weight, and each of its last feeds one of her outputs, with a random weight.
/// There is no child when one of the first hears no input, or when the piece has
/// a neuron before one that it hears and the child is forward-only.
pub(super) fn plant(
    mother: &Parent<'_>,
    father: &Parent<'_>,
    source: &mut Source<'_>,
) -> MaybeChild {
    let pieces = pieces(father);
    if pieces.is_empty() {
        return Ok(None);
    }
    let best = pieces.len().min(PIECES_TO_PICK_FROM);
    let piece = &pieces[(source.draw()? * best as f64) as usize];

    let (mut neurons, mut synapses) = hers(mother);
    let mut used: HashSet<String> = neurons.iter().map(|(one, _)| one.uuid.clone()).collect();
    let mut names = HashMap::new();
    let mut planted = Vec::with_capacity(piece.neurons.len());
    for &place in &piece.neurons {
        let uuid = source.fresh_uuid(&mut used)?;
        let his = father.neuron(place);
        let neuron = NeuronExport {
            uuid: uuid.clone(),
            bias: his.bias,
            squash: his.squash.clone(),
            neuron_type: his.neuron_type.clone(),
            id: None,
            tags: None,
            frozen: None,
        };
        let mut extras = Extras::default();
        extras.tags.set(APPROACH, "transplant");
        planted.push((neuron, extras));
        names.insert(place, uuid);
    }
    let output = mother.creature.structure().output;
    let before_outputs = neurons.len() - output;
    let output_names: Vec<String> = neurons[before_outputs..]
        .iter()
        .map(|(neuron, _)| neuron.uuid.clone())
        .collect();
    neurons.splice(before_outputs..before_outputs, planted);

    let (mut firsts, mut lasts) = (piece.neurons.clone(), piece.neurons.clone());
    for &row in &piece.synapses {
        let (from, to) = father.ends[row];
        firsts.retain(|&place| place != to);
        lasts.retain(|&place| place != from);
        let role = father.creature.structure().synapses[row]
            .synapse_type
            .clone();
        let mut synapse = new_synapse(names[&from].clone(), names[&to].clone(), father.weight(row));
        synapse.0.synapse_type = role;
        synapses.push(synapse);
    }
    // In a ring every neuron hears and feeds another.
    if firsts.is_empty() {
        firsts.extend(piece.neurons.first());
    }
    if lasts.is_empty() {
        lasts.extend(piece.neurons.last());
    }
    let mut works = !mother.creature.structure().forward_only || piece.is_forward_only(father);
    for place in firsts {
        let before = synapses.len();
        for (row, from) in father.heard_by(place) {
            if from < father.input() {
                let kept = KEPT_OF_INPUTS + source.draw()? * KEPT_OF_INPUTS_RANGE;
                synapses.push(new_synapse(
                    input_wire_uuid(from),
                    names[&place].clone(),
                    father.weight(row) * kept,
                ));
            }
        }
        works &= synapses.len() > before;
    }
    for place in lasts {
        let fed = (source.draw()? * output as f64) as usize;
        let weight = random_weight(FEED_SCALE, source.random)? * KEPT_OF_FEED;
        synapses.push(new_synapse(
            names[&place].clone(),
            output_names[fed].clone(),
            weight,
        ));
    }
    if !works {
        return Ok(None);
    }
    Ok(new_child([mother, father], neurons, synapses))
}

fn new_synapse(from_uuid: String, to_uuid: String, weight: f64) -> Synapse {
    let synapse = SynapseExport {
        from_uuid,
        to_uuid,
        weight,
        synapse_type: None,
        frozen: None,
    };
    (synapse, Extras::default())
}

/// The child, unless it is a parent over again.
fn new_child(
    parents: [&Parent<'_>; 2],
    neurons: Vec<Neuron>,
    synapses: Vec<Synapse>,
) -> Option<Creature> {
    let mother = parents[0].creature.structure();
    let child = assemble(mother, mother.forward_only, neurons, synapses);
    (!copies_a_parent(&child, parents)).then_some(child)
}

/// Hidden neurons that work together.
struct Piece {
    /// By position, in the order they were found.
    neurons: Vec<usize>,
    /// The rows of the synapses between them.
    synapses: Vec<usize>,
    /// How much of what they hear and feed is among themselves.
    share: f64,
}

impl Piece {
    /// Whether each neuron comes after those of the piece that it hears.
    fn is_forward_only(&self, parent: &Parent<'_>) -> bool {
        let turn = |place| self.neurons.iter().position(|&one| one == place);
        self.synapses.iter().all(|&row| {
            let (from, to) = parent.ends[row];
            turn(from) < turn(to)
        })
    }
}

/// Every piece of `parent`, the most closed first.
///
/// From each hidden neuron the neurons that it feeds or hears are gathered, and
/// then theirs. The first two make a piece, and the first three, up to
/// [`LARGEST_PIECE`].
fn pieces(parent: &Parent<'_>) -> Vec<Piece> {
    let mut near: HashMap<usize, [Vec<usize>; 2]> = parent
        .hidden()
        .map(|place| (place, Default::default()))
        .collect();
    for &(from, to) in &parent.ends {
        if near.contains_key(&from) && near.contains_key(&to) {
            for (place, way, other) in [(from, 0, to), (to, 1, from)] {
                near.get_mut(&place).expect("it is hidden")[way].push(other);
            }
        }
    }
    let mut seen = HashSet::new();
    let mut pieces = Vec::new();
    for start in parent.hidden() {
        let mut gathered = vec![start];
        let mut queue = VecDeque::from([start]);
        while let Some(place) = queue.pop_front() {
            for &other in near[&place].iter().flatten() {
                if gathered.len() < LARGEST_PIECE && !gathered.contains(&other) {
                    gathered.push(other);
                    queue.push_back(other);
                }
            }
        }
        for size in 2..=gathered.len() {
            let neurons = &gathered[..size];
            let mut members = neurons.to_vec();
            members.sort_unstable();
            if seen.insert(members) {
                pieces.extend(piece(parent, neurons));
            }
        }
    }
    pieces.sort_by(|a, b| b.share.total_cmp(&a.share));
    pieces
}

/// These neurons as a piece, or `None` when nothing goes in or nothing comes out.
fn piece(parent: &Parent<'_>, neurons: &[usize]) -> Option<Piece> {
    let mut synapses = Vec::new();
    let (mut ins, mut outs) = (0_usize, 0_usize);
    for (row, (from, to)) in parent.ends.iter().enumerate() {
        match (neurons.contains(from), neurons.contains(to)) {
            (true, true) => synapses.push(row),
            (false, true) => ins += 1,
            (true, false) => outs += 1,
            (false, false) => {}
        }
    }
    let all = synapses.len() + ins + outs;
    (ins > 0 && outs > 0).then(|| Piece {
        neurons: neurons.to_vec(),
        share: synapses.len() as f64 / all as f64,
        synapses,
    })
}
