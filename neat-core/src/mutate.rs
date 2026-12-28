//! Mutation: one random change to a creature (NEAT-AI#4453).
//!
//! These are NEAT-AI's mutation operators. Each picks one place to change from
//! all the places it could, using random numbers its caller supplies, so a
//! recorded or seeded run makes the same choice again.
//!
//! ```
//! use neat_core::{Creature, MutationOperator};
//!
//! let mut creature = Creature::from_json(
//!     r#"{"input":1,"output":1,
//!         "neurons":[{"type":"output","uuid":"output-0","bias":0,"squash":"TANH"}],
//!         "synapses":[{"weight":0.5,"fromUUID":"input-0","toUUID":"output-0"},
//!                     {"weight":0.1,"fromUUID":"output-0","toUUID":"output-0"}]}"#,
//! )?;
//! let mutation = creature
//!     .mutate(MutationOperator::SubSelfConnection, None, &mut || 0.5)?
//!     .expect("there is a self-connection to remove");
//! assert_eq!(mutation.site.as_deref(), Some("output-0"));
//! assert_eq!(creature.structure().synapses.len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What holds for every operator
//!
//! - **Focus.** Given a focus, an operator changes only neurons in it: the named
//!   ones, every neuron with a self-connection, and all that either feeds.
//! - **Frozen structure stays.** A change that would break
//!   [`check_frozen_structure`] is not made (NEAT-AI#4260).
//! - **The memetic record goes.** It describes the creature before the change.
//! - **Refusing changes nothing.** The creature is as it was after an error, and
//!   when no change was made.
//!
//! # Where this and the TypeScript it replaces differ
//!
//! - **A frozen creature is left alone, not refused.** `SubBackCon` threw when
//!   the neuron it would strand could not be removed for a frozen neighbour.
//! - **`SubBackCon` clears away the source it stranded.** When the target became
//!   a constant, TypeScript looked for the source at its old index, found another
//!   neuron, and left the source behind feeding nothing.
//! - **`SubSelfCon` passes over a neuron that feeds only itself** however many
//!   roles it does so in. TypeScript counted an `IF`'s roles as outward
//!   connections, and left it feeding nothing.
//! - **A `StdInverse` neuron becomes the constant it was computing.** TypeScript
//!   stored `1/bias` in double precision, which the forward pass never used.

use std::fmt;

use serde::Deserialize;

use crate::compact_remove_neuron::remove_with_orphan_cascade;
use crate::creature::{CreatureError, CreatureExport, NeuronExport, parse_squash_name};
use crate::creature_type::Creature;
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::if_graft::{canonical_synapse_keys, sort_synapses_canonically};
use crate::prune_cleanup::zero_inward_activation;
use crate::squash::aggregate_squash_patterns;

/// A kind of change. The wire names are NEAT-AI's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum MutationOperator {
    /// Remove one self-connection.
    #[serde(rename = "SUB_SELF_CONN")]
    SubSelfConnection,
    /// Remove one connection between two neurons, from the earlier to the later.
    ///
    /// NEAT-AI calls that a back connection.
    #[serde(rename = "SUB_BACK_CONN")]
    SubBackConnection,
}

/// A change that was made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mutation {
    /// The UUID of the neuron it was made at. `None` when the change removed it.
    pub site: Option<String>,
}

/// Why a mutation could not be tried.
#[derive(Debug)]
#[non_exhaustive]
pub enum MutationError {
    /// The random source answered something outside `[0, 1)`.
    BadDraw(f64),
    /// The focus names a neuron the creature does not have.
    UnknownFocus(String),
    /// A neuron to be changed has a squash that is not known.
    Creature(CreatureError),
}

impl fmt::Display for MutationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadDraw(draw) => write!(f, "A random draw must be in [0, 1), got {draw}"),
            Self::UnknownFocus(uuid) => {
                write!(f, "The creature has no neuron '{uuid}' to focus on")
            }
            Self::Creature(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MutationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Creature(error) => Some(error),
            Self::BadDraw(_) | Self::UnknownFocus(_) => None,
        }
    }
}

impl From<CreatureError> for MutationError {
    fn from(error: CreatureError) -> Self {
        Self::Creature(error)
    }
}

impl Creature {
    /// Make one random change, answering `None` when `operator` finds nothing it
    /// may change.
    ///
    /// `focus` names neurons by UUID; `None` is the whole creature. `random`
    /// answers a number in `[0, 1)` each time it is called.
    ///
    /// # Errors
    /// See [`MutationError`]. The creature is then unchanged.
    pub fn mutate(
        &mut self,
        operator: MutationOperator,
        focus: Option<&[String]>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let graph = Graph::new(self.structure());
        let in_focus = graph.focus(focus)?;
        let edges = match operator {
            MutationOperator::SubSelfConnection => graph.removable_self_connections(&in_focus),
            MutationOperator::SubBackConnection => graph.back_connections(&in_focus),
        };
        let Some(&edge) = pick(&edges, random)? else {
            return Ok(None);
        };
        let site = Self::wire_uuid(self.structure(), edge.1);
        let changed = graph.without(edge)?;
        if check_frozen_structure(self.structure(), &changed, FrozenCheck::default()).is_err() {
            return Ok(None);
        }
        self.replace_structure(changed);
        self.clear_memetic();
        let survives = self.structure().neurons.iter().any(|n| n.uuid == site);
        Ok(Some(Mutation {
            site: survives.then_some(site),
        }))
    }
}

/// One of `candidates`, or `None` without a draw when there are none.
fn pick<'a, T>(
    candidates: &'a [T],
    random: &mut dyn FnMut() -> f64,
) -> Result<Option<&'a T>, MutationError> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let draw = random();
    if !(0.0..1.0).contains(&draw) {
        return Err(MutationError::BadDraw(draw));
    }
    Ok(candidates.get((draw * candidates.len() as f64) as usize))
}

/// The `(from, to)` indices of an edge, inputs first. An `IF` can hear one
/// source in several roles; they are one edge here.
type Edge = (usize, usize);

/// A creature's edges by index.
struct Graph<'a> {
    structure: &'a CreatureExport,
    /// In order of source, then target.
    edges: Vec<Edge>,
    size: usize,
}

impl<'a> Graph<'a> {
    fn new(structure: &'a CreatureExport) -> Self {
        let keys = canonical_synapse_keys(structure);
        let mut edges: Vec<Edge> = keys.into_iter().map(|(from, to, _)| (from, to)).collect();
        edges.sort_unstable();
        edges.dedup();
        Self {
            structure,
            edges,
            size: structure.input + structure.neurons.len(),
        }
    }

    /// Whether each neuron is in focus.
    fn focus(&self, names: Option<&[String]>) -> Result<Vec<bool>, MutationError> {
        let Some(names) = names else {
            return Ok(vec![true; self.size]);
        };
        let mut queue = Vec::with_capacity(names.len());
        for name in names {
            let index = (0..self.size).find(|&i| Creature::wire_uuid(self.structure, i) == *name);
            queue.push(index.ok_or_else(|| MutationError::UnknownFocus(name.clone()))?);
        }
        queue.extend(self.self_connected());
        let mut found = vec![false; self.size];
        while let Some(index) = queue.pop() {
            if !std::mem::replace(&mut found[index], true) {
                queue.extend(self.fed_by(index));
            }
        }
        Ok(found)
    }

    /// The neurons `index` feeds, itself included when it does.
    fn fed_by(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.edges.partition_point(|&(from, _)| from < index);
        self.edges[start..]
            .iter()
            .take_while(move |(from, _)| *from == index)
            .map(|&(_, to)| to)
    }

    fn self_connected(&self) -> impl Iterator<Item = usize> + '_ {
        self.edges
            .iter()
            .filter(|(from, to)| from == to)
            .map(|&(from, _)| from)
    }

    /// The self-connections of `in_focus`, except where a hidden neuron feeds
    /// nothing else.
    fn removable_self_connections(&self, in_focus: &[bool]) -> Vec<Edge> {
        self.self_connected()
            .filter(|&index| in_focus[index])
            .filter(|&index| {
                self.neuron(index).neuron_type != "hidden"
                    || self.fed_by(index).any(|to| to != index)
            })
            .map(|index| (index, index))
            .collect()
    }

    /// The edges that run from an earlier neuron to a later one, both in focus,
    /// in order of target.
    fn back_connections(&self, in_focus: &[bool]) -> Vec<Edge> {
        let mut edges: Vec<Edge> = self
            .edges
            .iter()
            .copied()
            .filter(|&(from, to)| from < to && in_focus[from] && in_focus[to])
            .collect();
        edges.sort_by_key(|&(_, to)| to);
        edges
    }

    fn neuron(&self, index: usize) -> &'a NeuronExport {
        &self.structure.neurons[index - self.structure.input]
    }

    /// The creature with `edge` gone, and what that strands seen to: a hidden
    /// neuron that now hears nothing becomes a constant, and a hidden or
    /// constant one that now feeds nothing is removed, with all that fed only it.
    fn without(&self, edge: Edge) -> Result<CreatureExport, MutationError> {
        let (from, to) = edge;
        let uuid = |index| Creature::wire_uuid(self.structure, index);
        let (from_uuid, to_uuid) = (uuid(from), uuid(to));
        let mut creature = self.structure.clone();
        creature
            .synapses
            .retain(|s| s.from_uuid != from_uuid || s.to_uuid != to_uuid);

        let target = self.neuron(to);
        let hears = self.edges.iter().any(|&e| e != edge && e.1 == to);
        if target.neuron_type == "hidden" && !hears {
            if self.fed_by(to).any(|fed| fed != to) {
                become_constant(&mut creature, to - self.structure.input)?;
            } else {
                remove_with_orphan_cascade(&mut creature, &to_uuid);
            }
        }
        let feeds = self.edges.iter().any(|&e| e != edge && e.0 == from);
        let kept = from < self.structure.input || self.neuron(from).neuron_type == "output";
        if from != to && !feeds && !kept {
            remove_with_orphan_cascade(&mut creature, &from_uuid);
        }
        sort_synapses_canonically(&mut creature);
        Ok(creature)
    }
}

/// Turn the neuron at `place` into the constant it computes with nothing to
/// hear, and list it after the other constants.
fn become_constant(creature: &mut CreatureExport, place: usize) -> Result<(), CreatureError> {
    let mut neuron = creature.neurons.remove(place);
    let squash = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))?;
    // An aggregate has no scalar squash: it answers its bias.
    if !matches!(squash, aggregate_squash_patterns!()) {
        neuron.bias = f64::from(zero_inward_activation(squash, neuron.bias));
    }
    neuron.neuron_type = "constant".to_owned();
    neuron.squash = None;
    let constants = creature.neurons.iter();
    let after = constants
        .take_while(|n| n.neuron_type == "constant")
        .count();
    creature.neurons.insert(after, neuron);
    Ok(())
}
