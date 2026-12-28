//! Give a father the names his mother uses (NEAT-AI#4478).
//!
//! Crossover pairs the neurons of two parents by UUID. Parents that grew apart
//! can hold the same neuron under two names, so before they are crossed a father
//! neuron takes the UUID of the mother neuron it matches:
//!
//! 1. When every neuron of the father already has the mother's name, nothing
//!    changes.
//! 2. When the parents share too few hidden neurons, location decides. Two
//!    neurons are in the same place when they are as far from the same input,
//!    output or shared neuron, their strongest incoming weight has the same
//!    sign, and they rank alike by it among their neighbours.
//! 3. Then a hidden neuron with the same connections in both parents matches.
//!
//! No mother neuron is matched twice, and no name is given that the father has
//! already. A [placeholder](is_placeholder_uuid) is not a name two parents can
//! share: it never counts as shared here and is never given to the father.
//! NEAT-AI's TypeScript treated it as any other name.
//!
//! ```
//! use neat_core::Creature;
//!
//! let parent = |hidden: &str| {
//!     Creature::from_json(&format!(
//!         r#"{{"input":1,"output":1,"neurons":[
//!             {{"type":"hidden","uuid":"{hidden}","bias":0,"squash":"TANH"}},
//!             {{"type":"output","uuid":"output-0","bias":0,"squash":"TANH"}}],
//!             "synapses":[{{"fromUUID":"input-0","toUUID":"{hidden}","weight":1}},
//!             {{"fromUUID":"{hidden}","toUUID":"output-0","weight":1}}]}}"#
//!     ))
//! };
//! let (mother, father) = (parent("hers")?, parent("his")?);
//! let aligned = father.aligned_to(&mother, 0.2);
//! assert_eq!(aligned.structure().neurons[0].uuid, "hers");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};

use serde::Deserialize;

use crate::creature::{CreatureExport, input_wire_uuid};
use crate::creature_load::is_placeholder_uuid;
use crate::creature_type::Creature;
use crate::genetic_distance::genetic_compatibility;
use crate::network::MAX_NODE_COUNT;

/// The father's neurons to rename, in his own order: his UUID, then the mother's.
///
/// Location is tried when the parents' [`genetic_compatibility`] is below
/// `location_threshold`, so never at 0. Names are matched as the module says.
#[must_use]
pub fn father_renames<'a>(
    mother: &'a CreatureExport,
    father: &'a CreatureExport,
    location_threshold: f64,
) -> Vec<(&'a str, &'a str)> {
    renames(&mother.into(), &father.into(), location_threshold)
}

/// [`father_renames`] of two parents sent as names and numbers, as a JSON array
/// of pairs: `[["his","hers"]]`.
///
/// `mother` and `father` are JSON with `input` and each neuron's `type` and
/// `uuid`; nothing else is read. The synapses are rows of three numbers: from, to
/// and weight. An end is a neuron's position, the inputs first and then the
/// neurons as listed. The names of tens of thousands of synapses would take
/// longer to send and read than the matching takes.
///
/// # Errors
/// Which parent cannot be read, and where.
pub fn father_renames_indexed(
    mother: &str,
    mother_synapses: &[f64],
    father: &str,
    father_synapses: &[f64],
    location_threshold: f64,
) -> Result<String, String> {
    let hers = ParentJson::read(mother).map_err(|error| format!("the mother: {error}"))?;
    let his = ParentJson::read(father).map_err(|error| format!("the father: {error}"))?;
    let mother = hers
        .parent(mother_synapses)
        .map_err(|error| format!("the mother: {error}"))?;
    let father = his
        .parent(father_synapses)
        .map_err(|error| format!("the father: {error}"))?;
    let pairs = renames(&mother, &father, location_threshold);
    Ok(serde_json::to_string(&pairs).expect("pairs of strings are JSON"))
}

impl Creature {
    /// This father with the mother's names, as [`father_renames`] matches them.
    ///
    /// Everything else stays his, in his own order, but for the memetic record:
    /// it goes when a neuron is renamed or could have been.
    #[must_use]
    pub fn aligned_to(&self, mother: &Self, location_threshold: f64) -> Self {
        let mut aligned = self.clone();
        let (mother, father) = (mother.structure(), self.structure());
        if has_her_names(&mother.into(), &father.into()) {
            return aligned;
        }
        aligned.clear_memetic();
        let renames: HashMap<&str, &str> = father_renames(mother, father, location_threshold)
            .into_iter()
            .collect();
        aligned.rename_neurons(&renames);
        aligned
    }
}

/// What matching reads of a parent.
struct Parent<'a> {
    input: usize,
    neurons: Vec<Listed<'a>>,
    /// The positions a synapse joins, inputs first and then `neurons`, and its
    /// weight.
    synapses: Vec<(usize, usize, f64)>,
}

/// A neuron that a creature lists: any but an input.
struct Listed<'a> {
    kind: &'a str,
    uuid: &'a str,
}

impl<'a> From<&'a CreatureExport> for Parent<'a> {
    fn from(creature: &'a CreatureExport) -> Self {
        let inputs: Vec<String> = (0..creature.input).map(input_wire_uuid).collect();
        let listed = creature.neurons.iter().map(|neuron| neuron.uuid.as_str());
        let names = inputs.iter().map(String::as_str).chain(listed);
        let places: HashMap<&str, usize> = names.zip(0..).collect();
        // A synapse to a neuron that is not there joins nothing.
        let synapses = creature.synapses.iter().filter_map(|synapse| {
            let place = |name: &String| places.get(name.as_str()).copied();
            Some((
                place(&synapse.from_uuid)?,
                place(&synapse.to_uuid)?,
                synapse.weight,
            ))
        });
        let neurons = creature.neurons.iter().map(|neuron| Listed {
            kind: &neuron.neuron_type,
            uuid: &neuron.uuid,
        });
        Self {
            input: creature.input,
            neurons: neurons.collect(),
            synapses: synapses.collect(),
        }
    }
}

/// A parent's names as the JSON has them, copied only where one has an escape.
#[derive(Deserialize)]
struct ParentJson<'a> {
    input: usize,
    #[serde(borrow)]
    neurons: Vec<NeuronJson<'a>>,
}

#[derive(Deserialize)]
struct NeuronJson<'a> {
    #[serde(borrow, rename = "type")]
    kind: Cow<'a, str>,
    #[serde(borrow)]
    uuid: Cow<'a, str>,
}

impl<'a> ParentJson<'a> {
    fn read(json: &'a str) -> Result<Self, String> {
        let parent: Self = serde_json::from_str(json).map_err(|error| error.to_string())?;
        if parent.input > MAX_NODE_COUNT {
            return Err(format!(
                "{} inputs, more than the {MAX_NODE_COUNT} nodes a creature can have",
                parent.input
            ));
        }
        Ok(parent)
    }

    fn parent(&self, synapses: &[f64]) -> Result<Parent<'_>, String> {
        let count = self.input + self.neurons.len();
        let (rows, rest) = synapses.as_chunks::<3>();
        if !rest.is_empty() {
            return Err(format!(
                "{} numbers of synapses, which is not three for each",
                synapses.len()
            ));
        }
        let position = |row: usize, end: f64| {
            let place = end as usize;
            if place as f64 == end && place < count {
                Ok(place)
            } else {
                Err(format!(
                    "synapse {row} joins neuron {end}, and there are {count}"
                ))
            }
        };
        let synapses = rows
            .iter()
            .enumerate()
            .map(|(row, &[from, to, weight])| {
                Ok((position(row, from)?, position(row, to)?, weight))
            })
            .collect::<Result<_, String>>()?;
        let neurons = self.neurons.iter().map(|neuron| Listed {
            kind: &neuron.kind,
            uuid: &neuron.uuid,
        });
        Ok(Parent {
            input: self.input,
            neurons: neurons.collect(),
            synapses,
        })
    }
}

impl<'a> Parent<'a> {
    fn hidden(&self) -> impl Iterator<Item = &'a str> {
        let hidden = self.neurons.iter().filter(|neuron| neuron.kind == "hidden");
        hidden.map(|neuron| neuron.uuid)
    }
}

/// Whether every neuron the father lists already has the name of one of hers.
fn has_her_names(mother: &Parent, father: &Parent) -> bool {
    let hers: HashSet<&str> = mother.neurons.iter().map(|neuron| neuron.uuid).collect();
    let mut his = father.neurons.iter();
    his.all(|neuron| hers.contains(neuron.uuid) && !is_placeholder_uuid(neuron.uuid))
}

fn renames<'a>(
    mother: &Parent<'a>,
    father: &Parent<'a>,
    location_threshold: f64,
) -> Vec<(&'a str, &'a str)> {
    if has_her_names(mother, father) {
        return Vec::new();
    }
    let inputs: Vec<String> = (0..mother.input.max(father.input))
        .map(input_wire_uuid)
        .collect();
    let mut names = Names::default();
    for input in &inputs {
        names.number(input);
    }
    let mother_graph = Graph::new(mother, &mut names);
    let father_graph = Graph::new(father, &mut names);
    let names = names.list;

    let mut matches = Matches {
        free: vec![false; names.len()],
        hers: HashMap::new(),
    };
    for &neuron in &mother_graph.listed {
        matches.free[neuron] = !is_placeholder_uuid(names[neuron]);
    }
    for &neuron in &father_graph.listed {
        matches.free[neuron] = false;
    }

    if genetic_compatibility(mother.hidden(), father.hidden()) < location_threshold {
        let his: HashSet<&str> = father.hidden().collect();
        let shared: HashSet<&str> = mother
            .hidden()
            .filter(|uuid| his.contains(uuid) && !is_placeholder_uuid(uuid))
            .collect();
        let mut hers = HashMap::new();
        for (neuron, spots) in mother_graph.spots(&names, &shared) {
            hers.extend(spots.into_iter().map(|spot| (spot, neuron)));
        }
        for (neuron, spots) in father_graph.spots(&names, &shared) {
            let mut found = spots.iter().filter_map(|spot| hers.get(spot));
            found.any(|&her| matches.add(neuron, her));
        }
    }

    let his = father_graph.hidden_by_connections();
    for (connections, her) in mother_graph.hidden_by_connections() {
        if let Some(&neuron) = his.get(&connections) {
            matches.add(neuron, her);
        }
    }

    let hers = mother_graph.listed.iter().zip(&mother.neurons);
    let hers: HashMap<usize, &str> = hers.map(|(&her, listed)| (her, listed.uuid)).collect();
    let his = father_graph.listed.iter().zip(&father.neurons);
    his.filter_map(|(neuron, listed)| Some((listed.uuid, hers[matches.hers.get(neuron)?])))
        .collect()
}

/// Which father neuron takes the name of which mother neuron, by number.
struct Matches {
    /// Whether the name with this number can still be given to the father.
    free: Vec<bool>,
    hers: HashMap<usize, usize>,
}

impl Matches {
    /// Match two neurons unless either is taken, answering whether it did.
    fn add(&mut self, neuron: usize, her: usize) -> bool {
        let can = self.free[her] && !self.hers.contains_key(&neuron);
        if can {
            self.free[her] = false;
            self.hers.insert(neuron, her);
        }
        can
    }
}

/// A number for each neuron name in either parent. Inputs come first, in order.
#[derive(Default)]
struct Names<'a> {
    list: Vec<&'a str>,
    numbers: HashMap<&'a str, usize>,
}

impl<'a> Names<'a> {
    fn number(&mut self, name: &'a str) -> usize {
        *self.numbers.entry(name).or_insert_with(|| {
            self.list.push(name);
            self.list.len() - 1
        })
    }
}

/// A parent's neurons, by the number of their names, and what joins them.
struct Graph {
    listed: Vec<usize>,
    inputs: Vec<usize>,
    /// Hidden and constant neurons.
    structural: Vec<usize>,
    hidden: Vec<usize>,
    /// In the order of their numbers in the creature.
    outputs: Vec<usize>,
    /// Per number, the neurons that feed it and their weights.
    incoming: Vec<Vec<(usize, f64)>>,
    /// Per number, the neurons that it feeds.
    outgoing: Vec<Vec<usize>>,
}

/// A place in the network that a neuron of either parent can be in.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Place {
    reach: Reach,
    /// The nearest neuron that [`Self::reach`] starts from.
    anchor: usize,
    steps: usize,
    /// The sign of the strongest incoming weight. Zero is positive.
    negative: bool,
}

/// How a neuron is reached from an anchor.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Reach {
    FromInput,
    ToOutput,
    AfterShared,
    BeforeShared,
}

/// A place, and the rank there by strongest incoming weight.
type Spot = (Place, usize);

/// The strongest connection into a neuron. Of two as strong, the one from the
/// name that sorts first.
#[derive(Clone, Copy)]
struct Strongest {
    from: usize,
    weight: f64,
}

impl Strongest {
    /// The stronger comes first.
    fn compare(&self, other: &Self, names: &[&str]) -> Ordering {
        let (this, that) = (self.weight.abs(), other.weight.abs());
        that.total_cmp(&this)
            .then_with(|| names[self.from].cmp(names[other.from]))
    }
}

impl Graph {
    fn new<'a>(parent: &Parent<'a>, names: &mut Names<'a>) -> Self {
        let of_kind = |kinds: &[&str], names: &mut Names<'a>| -> Vec<usize> {
            let neurons = parent.neurons.iter();
            neurons
                .filter(|neuron| kinds.contains(&neuron.kind))
                .map(|neuron| names.number(neuron.uuid))
                .collect()
        };
        let structural = of_kind(&["hidden", "constant"], names);
        let hidden = of_kind(&["hidden"], names);
        let outputs = of_kind(&["output"], names);
        let listed = parent.neurons.iter();
        let listed: Vec<usize> = listed.map(|neuron| names.number(neuron.uuid)).collect();
        let inputs: Vec<usize> = (0..parent.input).collect();

        let numbers: Vec<usize> = inputs.iter().chain(&listed).copied().collect();
        let mut incoming = vec![Vec::new(); names.list.len()];
        let mut outgoing = vec![Vec::new(); names.list.len()];
        for &(from, to, weight) in &parent.synapses {
            let (from, to) = (numbers[from], numbers[to]);
            incoming[to].push((from, weight));
            outgoing[from].push(to);
        }
        Self {
            listed,
            inputs,
            structural,
            hidden,
            outputs,
            incoming,
            outgoing,
        }
    }
}

impl Graph {
    /// The places of every hidden or constant neuron that something feeds.
    ///
    /// The first place that suits decides a match, so both orders matter. They
    /// are the TypeScript's: a neuron's places are from an input, to an output,
    /// then around the shared neurons, and the neurons come as their places do.
    fn spots(&self, names: &[&str], shared: &HashSet<&str>) -> Vec<(usize, Vec<Spot>)> {
        let mut outputs = self.outputs.clone();
        // `output-10` comes after `output-9`.
        outputs.sort_by_key(|&output| (names[output].len(), names[output]));
        let mut anchors = self.structural.clone();
        anchors.retain(|&neuron| shared.contains(names[neuron]));
        anchors.sort_by_key(|&neuron| names[neuron]);

        let feeds = |neuron: usize| self.outgoing[neuron].iter().copied();
        let fed_by = |neuron: usize| self.incoming[neuron].iter().map(|&(from, _)| from);
        let sweeps = [
            vec![(Reach::FromInput, self.nearest(&self.inputs, feeds))],
            vec![(Reach::ToOutput, self.nearest(&outputs, fed_by))],
            vec![
                (Reach::AfterShared, self.nearest(&anchors, feeds)),
                (Reach::BeforeShared, self.nearest(&anchors, fed_by)),
            ],
        ];
        let fed: Vec<(usize, Strongest)> = self
            .structural
            .iter()
            .filter_map(|&neuron| Some((neuron, self.strongest(neuron, names)?)))
            .collect();

        let mut found = InOrder::default();
        for sweep in &sweeps {
            let mut places = InOrder::default();
            for &(neuron, strongest) in &fed {
                for (reach, nearest) in sweep {
                    if let Some((anchor, steps @ 1..)) = nearest[neuron] {
                        let place = Place {
                            reach: *reach,
                            anchor,
                            steps,
                            negative: strongest.weight < 0.0,
                        };
                        places.push(place, (neuron, strongest));
                    }
                }
            }
            for (place, mut neurons) in places.rows {
                neurons.sort_by(|(a, one), (b, other)| {
                    let by_name = || names[*a].cmp(names[*b]);
                    one.compare(other, names).then_with(by_name)
                });
                for (rank, (neuron, _)) in neurons.into_iter().enumerate() {
                    found.push(neuron, (place, rank));
                }
            }
        }
        found.rows
    }

    /// The nearest of `anchors` to each neuron along `next`, and the steps from
    /// it. Of two as near, the one listed first.
    fn nearest<I: Iterator<Item = usize>>(
        &self,
        anchors: &[usize],
        next: impl Fn(usize) -> I,
    ) -> Vec<Option<(usize, usize)>> {
        let mut nearest = vec![None; self.incoming.len()];
        for &anchor in anchors {
            nearest[anchor] = Some((anchor, 0));
        }
        let mut queue: VecDeque<usize> = anchors.iter().copied().collect();
        while let Some(neuron) = queue.pop_front() {
            let reached = nearest[neuron].map(|(anchor, steps)| (anchor, steps + 1));
            for neighbour in next(neuron) {
                if nearest[neighbour].is_none() {
                    nearest[neighbour] = reached;
                    queue.push_back(neighbour);
                }
            }
        }
        nearest
    }

    fn strongest(&self, neuron: usize, names: &[&str]) -> Option<Strongest> {
        let incoming = self.incoming[neuron].iter();
        incoming
            .map(|&(from, weight)| Strongest { from, weight })
            .min_by(|one, other| one.compare(other, names))
    }

    /// Hidden neurons by what feeds them and what they feed. Where two have the
    /// same connections, the last one listed.
    fn hidden_by_connections(&self) -> HashMap<(Vec<usize>, Vec<usize>), usize> {
        let sorted = |mut ends: Vec<usize>| {
            ends.sort_unstable();
            ends
        };
        let hidden = self.hidden.iter();
        hidden
            .map(|&neuron| {
                let feeds = self.incoming[neuron]
                    .iter()
                    .map(|&(from, _)| from)
                    .collect();
                let fed = self.outgoing[neuron].clone();
                ((sorted(feeds), sorted(fed)), neuron)
            })
            .collect()
    }
}

/// Values by key, the keys in the order each was first seen.
struct InOrder<K, V> {
    rows: Vec<(K, Vec<V>)>,
    places: HashMap<K, usize>,
}

impl<K, V> Default for InOrder<K, V> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            places: HashMap::new(),
        }
    }
}

impl<K: Copy + Eq + std::hash::Hash, V> InOrder<K, V> {
    fn push(&mut self, key: K, value: V) {
        let place = *self.places.entry(key).or_insert_with(|| {
            self.rows.push((key, Vec::new()));
            self.rows.len() - 1
        });
        self.rows[place].1.push(value);
    }
}
