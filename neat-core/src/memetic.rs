//! What a creature remembers of the changes that made it better (NEAT-AI#4490).
//!
//! A memetic record holds the biases and weights that a creature had before they
//! were changed, and the score it had with them. It lets a later change carry on in
//! a direction that helped, and lets the older creature be put back.
//!
//! - [`Creature::inherit_memetic`] and [`Creature::start_memetic`] give one to a
//!   creature that was just made from another.
//! - [`Creature::set_memetic`] gives a creature a record made elsewhere.
//! - [`Creature::restored`] puts back the creature a record describes.
//! - [`memetic_momentum`] and [`next_ancestry`] serve fine-tuning.
//!
//! Records are in the wire shape that [`Creature::memetic`] gives. Every rule here is
//! NEAT-AI's TypeScript as it was; `tests/memetic.rs` holds this to what that did.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::creature::canonical_input_index;
use crate::creature::{NeuronExport, SynapseExport};
use crate::creature_memetic_wire::MAX_ANCESTRY_DEPTH;
use crate::creature_type::Creature;
use crate::creature_validate::ValidationFailure;
use crate::js_json::{JsonObject, JsonValue, number_text};
use crate::synapse_type::SynapseType;

/// A weight that moved less than this did not move.
const WEIGHT_MOVED: f64 = 0.000_001;

/// The two ends of a synapse.
type Pair<'a> = (&'a str, &'a str);

fn pair(synapse: &SynapseExport) -> Pair<'_> {
    (&synapse.from_uuid, &synapse.to_uuid)
}

fn weight_row((from, to): Pair<'_>, weight: f64) -> JsonValue {
    JsonValue::Object(JsonObject::from_pairs([
        ("fromUUID".to_owned(), JsonValue::String(from.to_owned())),
        ("toUUID".to_owned(), JsonValue::String(to.to_owned())),
        ("weight".to_owned(), JsonValue::Number(weight)),
    ]))
}

/// A snapshot's biases, by the neuron each is of.
fn biases(snapshot: &JsonObject) -> impl Iterator<Item = (&str, &JsonValue)> {
    let biases = snapshot.get("biases").and_then(JsonValue::as_object);
    biases.into_iter().flat_map(JsonObject::iter)
}

/// A snapshot's weights, by the synapse each is of.
fn weights(snapshot: &JsonObject) -> impl Iterator<Item = (Pair<'_>, Option<&JsonValue>)> {
    let rows = snapshot.get("weights").and_then(JsonValue::as_array);
    rows.unwrap_or_default().iter().filter_map(|row| {
        let row = row.as_object()?;
        let end = |key| row.get(key).and_then(JsonValue::as_str);
        Some(((end("fromUUID")?, end("toUUID")?), row.get("weight")))
    })
}

/// Creatures that were made from another.
impl Creature {
    /// Take up the record of `parent`, from which this creature was just made, with
    /// what has changed since added to it. Answers whether there was one to take up.
    ///
    /// There is none when `parent` has no record, or when the two do not have the
    /// same neurons, squashes and synapses, or when `parent` has two synapses between
    /// one pair of neurons. This creature then keeps what record it had.
    ///
    /// What the record already holds of a bias or a weight stays, because it is
    /// older. For a new entry a weight is the parent's, and a bias this creature's
    /// own, as NEAT-AI has always kept them.
    pub fn inherit_memetic(&mut self, parent: &Self) -> bool {
        let Some(record) = inherited(parent, self) else {
            return false;
        };
        self.memetic = Some(record);
        true
    }

    /// Start a record of how this creature differs from `parent`, from which it was
    /// just made and whose score was `score`. Answers whether it did.
    ///
    /// It does not when the two differ in more than biases and weights. This creature
    /// then keeps what record it had.
    pub fn start_memetic(&mut self, parent: &Self, score: f64) -> bool {
        let Some(record) = first(parent, self, score) else {
            return false;
        };
        self.memetic = Some(record);
        true
    }
}

fn inherited(parent: &Creature, child: &Creature) -> Option<JsonObject> {
    let record = parent.memetic()?;
    let (before, after) = (parent.structure(), child.structure());
    if before.input != after.input || before.neurons.len() != after.neurons.len() {
        return None;
    }
    let neurons = by_uuid(&before.neurons);
    let recorded: HashSet<&str> = biases(record).map(|(uuid, _)| uuid).collect();
    let mut new_biases = Vec::new();
    for neuron in &after.neurons {
        let was = neurons.get(neuron.uuid.as_str())?;
        if was.squash != neuron.squash {
            return None;
        }
        if was.bias != neuron.bias && !recorded.contains(neuron.uuid.as_str()) {
            new_biases.push((neuron.uuid.clone(), JsonValue::Number(neuron.bias)));
        }
    }

    let mut synapses = HashMap::with_capacity(before.synapses.len());
    for synapse in &before.synapses {
        if synapses.insert(pair(synapse), synapse.weight).is_some() {
            return None;
        }
    }
    let mut recorded: HashSet<Pair<'_>> = weights(record).map(|(pair, _)| pair).collect();
    let mut kept = HashSet::with_capacity(synapses.len());
    let mut new_weights = Vec::new();
    for synapse in &after.synapses {
        let pair = pair(synapse);
        let was = *synapses.get(&pair)?;
        kept.insert(pair);
        if (synapse.weight - was).abs() > WEIGHT_MOVED && recorded.insert(pair) {
            new_weights.push(weight_row(pair, was));
        }
    }
    if kept.len() < synapses.len() {
        return None;
    }

    let mut record = record.clone();
    if !new_biases.is_empty() {
        let known = biases(&record).map(|(uuid, bias)| (uuid.to_owned(), bias.clone()));
        let all = JsonObject::from_pairs(known.chain(new_biases));
        record.insert("biases", JsonValue::Object(all));
    }
    if !new_weights.is_empty() {
        match record.get_mut("weights") {
            Some(JsonValue::Array(rows)) => rows.append(&mut new_weights),
            _ => record.insert("weights", JsonValue::Array(new_weights)),
        }
    }
    Some(record)
}

fn first(parent: &Creature, child: &Creature, score: f64) -> Option<JsonObject> {
    let (before, after) = (parent.structure(), child.structure());
    if before.input != after.input
        || before.neurons.len() != after.neurons.len()
        || before.synapses.len() != after.synapses.len()
    {
        return None;
    }
    let neurons = by_uuid(&before.neurons);
    let alike = after.neurons.iter().all(|neuron| {
        let was = neurons.get(neuron.uuid.as_str());
        was.is_some_and(|was| was.squash == neuron.squash)
    });
    let synapses: HashSet<Pair<'_>> = before.synapses.iter().map(pair).collect();
    if !alike || !after.synapses.iter().all(|s| synapses.contains(&pair(s))) {
        return None;
    }
    // Place by place and from the end, as TypeScript did: where two synapses join one
    // pair, the order says which of the weights is read first.
    let neurons = before.neurons.iter().zip(&after.neurons).rev();
    let biases = neurons
        .filter(|(was, is)| was.bias != is.bias)
        .map(|(was, _)| (was.uuid.clone(), JsonValue::Number(was.bias)));
    let synapses = before.synapses.iter().zip(&after.synapses).rev();
    let weights = synapses
        .filter(|(was, is)| was.weight != is.weight)
        .map(|(was, _)| weight_row(pair(was), was.weight));
    Some(JsonObject::from_pairs([
        ("generation".to_owned(), JsonValue::Number(0.0)),
        ("score".to_owned(), JsonValue::Number(score)),
        (
            "biases".to_owned(),
            JsonValue::Object(JsonObject::from_pairs(biases)),
        ),
        ("weights".to_owned(), JsonValue::Array(weights.collect())),
    ]))
}

fn by_uuid(neurons: &[NeuronExport]) -> HashMap<&str, &NeuronExport> {
    neurons.iter().map(|n| (n.uuid.as_str(), n)).collect()
}

/// Why a creature could not be put back.
#[derive(Debug, Clone, PartialEq)]
pub enum RestoreError {
    /// The record does not hold a number where it must.
    Unreadable(&'static str),
    /// The creature cannot take a synapse that the record holds.
    Invalid(ValidationFailure),
}

impl fmt::Display for RestoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(what) => write!(f, "A memetic record's {what} must be a number"),
            Self::Invalid(failure) => f.write_str(&failure.message),
        }
    }
}

impl std::error::Error for RestoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unreadable(_) => None,
            Self::Invalid(failure) => Some(failure),
        }
    }
}

impl Creature {
    /// This creature with the biases and weights that `record` holds put back, or
    /// `None` when it does not have a neuron the record names, or has two synapses
    /// between a pair that the record has one weight for. A synapse it has lost comes
    /// back. This creature stays as it is, whatever record it has itself.
    ///
    /// The tag `restored` gives the record's generation, and `approach` says that this
    /// is fine-tuning's work. `score` is this creature's own: the tag `score` becomes
    /// the record's when that is lower, or when there is no `score`.
    ///
    /// # Errors
    /// See [`RestoreError`].
    pub fn restored(
        &self,
        record: &JsonObject,
        score: Option<f64>,
    ) -> Result<Option<Self>, RestoreError> {
        let number = |value: Option<&JsonValue>, what| {
            let number = value.and_then(JsonValue::as_number);
            let number = number.filter(|number| number.is_finite());
            number.ok_or(RestoreError::Unreadable(what))
        };
        let generation = number(record.get("generation"), "generation")?;
        let then = number(record.get("score"), "score")?;

        let structure = self.structure();
        let neurons = structure.neurons.iter().enumerate();
        let neurons: HashMap<&str, usize> = neurons.map(|(i, n)| (n.uuid.as_str(), i)).collect();
        let mut synapses: HashMap<Pair<'_>, Vec<usize>> = HashMap::new();
        for (place, synapse) in structure.synapses.iter().enumerate() {
            synapses.entry(pair(synapse)).or_default().push(place);
        }

        let mut whole = self.clone();
        for (uuid, bias) in biases(record) {
            let Some(place) = neurons.get(uuid) else {
                return Ok(None);
            };
            whole.structure.neurons[*place].bias = number(Some(bias), "bias")?;
        }
        let mut lost: Vec<(Pair<'_>, f64)> = Vec::new();
        for (pair, weight) in weights(record) {
            let known = |uuid| {
                neurons.contains_key(uuid)
                    || canonical_input_index(uuid).is_some_and(|index| index < structure.input)
            };
            if !known(pair.0) || !known(pair.1) {
                return Ok(None);
            }
            let weight = number(weight, "weight")?;
            match synapses.get(&pair).map(Vec::as_slice) {
                Some([place]) => whole.structure.synapses[*place].weight = weight,
                Some(_) => return Ok(None),
                None => match lost.iter_mut().find(|(other, _)| *other == pair) {
                    Some(entry) => entry.1 = weight,
                    None => lost.push((pair, weight)),
                },
            }
        }
        for ((from, to), weight) in lost {
            whole
                .connect(from, to, SynapseType::Standard, weight)
                .map_err(RestoreError::Invalid)?;
        }

        let tags = whole.tags_mut();
        tags.set("restored", &number_text(generation));
        tags.set("approach", "fine");
        tags.set("approach-logged", "fine");
        if score.is_none_or(|now| now == 0.0 || then < now) {
            tags.set("score", &number_text(then));
        }
        whole.memetic = Some(record.clone());
        whole.prune_memetic();
        Ok(Some(whole))
    }
}

/// How a value has moved through a record's generations.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Momentum {
    /// How large a step to take, from 0.5 for a value that kept turning to 2 for
    /// one that kept its direction.
    pub factor: f64,
    /// Which way it went on the whole: 1, -1, or 0 for neither.
    pub suggested_direction: f64,
}

/// The [`Momentum`] of everything that a record knows two values or more of.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MemeticMomentum<'a> {
    /// By the neuron whose bias it is.
    pub biases: Vec<(&'a str, Momentum)>,
    /// By the neurons that the synapse is from and to.
    pub weights: Vec<((&'a str, &'a str), Momentum)>,
}

/// Work out where each bias and weight in `record` has been heading, from its oldest
/// ancestor to the record itself. Neurons go by whatever the record calls them.
#[must_use]
pub fn memetic_momentum(record: &JsonObject) -> MemeticMomentum<'_> {
    let ancestry = record.get("ancestry").and_then(JsonValue::as_array);
    let ancestry = ancestry.unwrap_or_default().iter().rev();
    let snapshots: Vec<&JsonObject> = ancestry
        .filter_map(JsonValue::as_object)
        .chain([record])
        .collect();
    let number = JsonValue::as_number;
    MemeticMomentum {
        biases: momenta(
            snapshots
                .iter()
                .map(|snapshot| biases(snapshot).filter_map(|(uuid, b)| Some((uuid, number(b)?)))),
        ),
        weights: momenta(
            snapshots.iter().map(|snapshot| {
                weights(snapshot).filter_map(|(pair, w)| Some((pair, number(w?)?)))
            }),
        ),
    }
}

/// The momentum of each name with a value in two of `snapshots`. Where a snapshot
/// has several values for a name, its first counts.
fn momenta<K: Copy + Eq + std::hash::Hash>(
    snapshots: impl Iterator<Item = impl Iterator<Item = (K, f64)>>,
) -> Vec<(K, Momentum)> {
    let mut places: HashMap<K, usize> = HashMap::new();
    let mut found: Vec<(K, usize, Vec<f64>)> = Vec::new();
    for (age, snapshot) in snapshots.enumerate() {
        for (name, value) in snapshot {
            let place = *places.entry(name).or_insert(found.len());
            match found.get_mut(place) {
                None => found.push((name, age, vec![value])),
                Some((_, seen, values)) if *seen < age => {
                    *seen = age;
                    values.push(value);
                }
                Some(_) => {}
            }
        }
    }
    let found = found.into_iter();
    found
        .filter_map(|(name, _, values)| Some((name, momentum(&values)?)))
        .collect()
}

fn momentum(values: &[f64]) -> Option<Momentum> {
    let steps: Vec<f64> = values.windows(2).map(|pair| pair[1] - pair[0]).collect();
    if steps.is_empty() {
        return None;
    }
    let count = steps.len() as f64;
    let average = steps.iter().sum::<f64>() / count;
    let agreeing = steps.iter().map(|&step| {
        if (step > 0.0 && average > 0.0) || (step < 0.0 && average < 0.0) {
            1.0
        } else if step == 0.0 || average == 0.0 {
            0.5
        } else {
            0.0
        }
    });
    let consistency = agreeing.sum::<f64>() / count;
    let factor = if consistency >= 0.8 {
        1.5 + (consistency - 0.8) * 2.5
    } else if consistency >= 0.5 {
        1.0 + (consistency - 0.5) * (1.5 / 0.3)
    } else {
        0.5 + consistency
    };
    let suggested_direction = if average > 0.0 {
        1.0
    } else if average < 0.0 {
        -1.0
    } else {
        0.0
    };
    Some(Momentum {
        factor: factor.clamp(0.5, 2.0),
        suggested_direction,
    })
}

/// The ancestry of the generation after `record`: `record` itself, and then its own
/// ancestors, as many as a record keeps. A record of generation 0 has made nothing
/// yet, so the next one keeps its ancestry as it is.
#[must_use]
pub fn next_ancestry(record: &JsonObject) -> Vec<JsonValue> {
    let older = record.get("ancestry").and_then(JsonValue::as_array);
    let older = older.unwrap_or_default().iter().cloned();
    let generation = record.get("generation").and_then(JsonValue::as_number);
    if !generation.is_some_and(|generation| generation > 0.0) {
        return older.collect();
    }
    let kept = ["generation", "weights", "biases", "score"];
    let snapshot = kept
        .into_iter()
        .filter_map(|key| Some((key.to_owned(), record.get(key)?.clone())));
    let snapshot = JsonValue::Object(JsonObject::from_pairs(snapshot));
    [snapshot]
        .into_iter()
        .chain(older)
        .take(MAX_ANCESTRY_DEPTH)
        .collect()
}
