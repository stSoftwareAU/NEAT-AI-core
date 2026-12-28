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
//! - **A frozen neuron is never picked to hear a new connection.** `AddSelfCon`,
//!   `AddBackCon` and `AddSkipConnection` could pick one, and then undid it.
//! - **A new connection into an `IF` has a role from the start,** any of the
//!   three. TypeScript added it without one, and its repair then drew the role.
//! - **`AddSelfCon` passes over `IF`, `MINIMUM` and `MAXIMUM` neurons.**
//!   TypeScript's repair took the connection away again.
//! - **A draw of exactly 0.5 gives a new weight of 1e-7.** TypeScript threw.
//! - **A `StdInverse` neuron becomes the constant it was computing.** TypeScript
//!   stored `1/bias` in double precision, which the forward pass never used.

use std::fmt;

use serde::Deserialize;

use crate::creature::{CreatureError, CreatureExport};
use crate::creature_type::Creature;
use crate::creature_validate::ValidationFailure;
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::synapse_type::SynapseType;

use connect::random_weight;
use graph::{Edge, Graph};

mod connect;
mod graph;
mod remove;
mod serial_run;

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
    /// Add a connection from a hidden neuron to itself.
    #[serde(rename = "ADD_SELF_CONN")]
    AddSelfConnection,
    /// Add a connection between two neurons that are not inputs, from the
    /// earlier to the later.
    #[serde(rename = "ADD_BACK_CONN")]
    AddBackConnection,
    /// Add a connection from any neuron to a later one.
    #[serde(rename = "ADD_CONN")]
    AddConnection,
    /// Add a connection around the longest run of neurons in single file, from
    /// its first neuron to one its last feeds (NEAT-AI#3973).
    #[serde(rename = "ADD_SKIP_CONN")]
    AddSkipConnection,
}

/// What tunes the operators. The wire names are NEAT-AI's own.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
#[non_exhaustive]
pub struct MutationOptions {
    /// The range of the weight `AddConnection` and `AddSkipConnection` give a new
    /// connection: 1 is from -0.5 to 0.5 (NEAT-AI#3970).
    pub structural_weight_scale: f64,
    /// The fewest hidden neurons in single file that `AddSkipConnection` goes
    /// around. At least 2.
    pub skip_min_run_length: usize,
}

impl Default for MutationOptions {
    fn default() -> Self {
        Self {
            structural_weight_scale: 1.0,
            skip_min_run_length: 4,
        }
    }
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
    /// An option is out of range.
    BadOption(String),
    /// The creature would not take the change.
    Refused(ValidationFailure),
}

impl fmt::Display for MutationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadDraw(draw) => write!(f, "A random draw must be in [0, 1), got {draw}"),
            Self::UnknownFocus(uuid) => {
                write!(f, "The creature has no neuron '{uuid}' to focus on")
            }
            Self::Creature(error) => error.fmt(f),
            Self::BadOption(message) => f.write_str(message),
            Self::Refused(failure) => failure.fmt(f),
        }
    }
}

impl std::error::Error for MutationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Creature(error) => Some(error),
            Self::Refused(failure) => Some(failure),
            Self::BadDraw(_) | Self::UnknownFocus(_) | Self::BadOption(_) => None,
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
        self.mutate_with(operator, focus, &MutationOptions::default(), random)
    }

    /// [`Creature::mutate`], tuned by `options`.
    ///
    /// # Errors
    /// See [`MutationError`]. The creature is then unchanged.
    pub fn mutate_with(
        &mut self,
        operator: MutationOperator,
        focus: Option<&[String]>,
        options: &MutationOptions,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        options.check()?;
        let graph = Graph::new(self.structure());
        let in_focus = graph.focus(focus)?;
        let narrowed = focus.map(|_| &in_focus[..]);
        let edge = match operator {
            MutationOperator::SubSelfConnection => {
                pick(&graph.removable_self_connections(&in_focus), random)?.copied()
            }
            MutationOperator::SubBackConnection => {
                pick(&graph.back_connections(&in_focus), random)?.copied()
            }
            MutationOperator::AddSelfConnection => {
                pick(&graph.self_connectable(&in_focus), random)?.copied()
            }
            MutationOperator::AddBackConnection => graph.new_back_connection(&in_focus, random)?,
            MutationOperator::AddConnection => graph.new_connection(narrowed, random)?,
            MutationOperator::AddSkipConnection => {
                graph.best_bypass(narrowed, options.skip_min_run_length)
            }
        };
        let Some(edge) = edge else {
            return Ok(None);
        };
        match operator {
            MutationOperator::SubSelfConnection | MutationOperator::SubBackConnection => {
                let changed = graph.without(edge)?;
                self.take(edge, changed)
            }
            MutationOperator::AddSelfConnection
            | MutationOperator::AddBackConnection
            | MutationOperator::AddConnection
            | MutationOperator::AddSkipConnection => {
                let weight = random_weight(options.weight_scale(operator), random)?;
                let role = graph.new_role(edge.1, random)?;
                self.add(edge, role, weight)
            }
        }
    }

    /// Take `changed`, which `edge` was taken from, unless something frozen
    /// would not survive it.
    fn take(
        &mut self,
        edge: Edge,
        changed: CreatureExport,
    ) -> Result<Option<Mutation>, MutationError> {
        if check_frozen_structure(self.structure(), &changed, FrozenCheck::default()).is_err() {
            return Ok(None);
        }
        let site = Self::wire_uuid(self.structure(), edge.1);
        self.replace_structure(changed);
        self.clear_memetic();
        let survives = self.structure().neurons.iter().any(|n| n.uuid == site);
        Ok(Some(Mutation {
            site: survives.then_some(site),
        }))
    }

    fn add(
        &mut self,
        (from, to): Edge,
        role: SynapseType,
        weight: f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let from = Self::wire_uuid(self.structure(), from);
        let site = Self::wire_uuid(self.structure(), to);
        self.connect(&from, &site, role, weight)
            .map_err(MutationError::Refused)?;
        self.clear_memetic();
        Ok(Some(Mutation { site: Some(site) }))
    }
}

/// The next random number.
fn draw(random: &mut dyn FnMut() -> f64) -> Result<f64, MutationError> {
    let draw = random();
    if (0.0..1.0).contains(&draw) {
        Ok(draw)
    } else {
        Err(MutationError::BadDraw(draw))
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
    Ok(candidates.get((draw(random)? * candidates.len() as f64) as usize))
}
