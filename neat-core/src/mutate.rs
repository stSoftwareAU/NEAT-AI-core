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
//! - **A frozen creature is left alone, not refused.** `SubNeuron` threw when
//!   what it would strand could not be removed for a frozen neighbour.
//! - **A back connection runs backward,** from a later neuron to an earlier one.
//!   `SubBackCon` took forward ones (NEAT-AI#4464), and `AddBackCon` added them
//!   (NEAT-AI#4466).
//! - **`SubSelfCon` passes over a neuron that feeds only itself** however many
//!   roles it does so in. TypeScript counted an `IF`'s roles as outward
//!   connections, and left it feeding nothing.
//! - **A frozen neuron is never picked to hear a new connection.** `AddSelfCon`,
//!   `AddBackCon`, `AddSkipConnection` and `AddNeuron` could pick one, and then
//!   undid it.
//! - **A new connection into an `IF` has a role from the start,** any of the
//!   three. TypeScript added it without one, and its repair then drew the role.
//! - **`AddSelfCon` passes over `IF`, `MINIMUM` and `MAXIMUM` neurons.**
//!   TypeScript's repair took the connection away again.
//! - **A draw of exactly 0.5 gives a new weight of 1e-7.** TypeScript threw.
//! - **A `StdInverse` neuron becomes the constant it was computing.** TypeScript
//!   stored `1/bias` in double precision, which the forward pass never used.
//! - **A frozen neuron is never picked for a new bias or squash.** `ModBias`,
//!   `ModSquash` and `SwapNeurons` guessed it, and gave up or changed it anyway.
//! - **A squash the connections cannot carry is not given.** TypeScript connected
//!   the neuron at random, or made it a `TANH` or `IDENTITY`, in its repair.
//! - **A `MINIMUM` or `MAXIMUM` of one value is an `IDENTITY` from the start,**
//!   and [`Resquash`] says so. TypeScript's repair did that after the squash was
//!   recorded.
//! - **A [`SquashEffect`] offers each squash once, and only those allowed.**
//!   TypeScript counted a squash again for every alias, and offered `SOFTMAX`,
//!   which is a `LOGISTIC` here.
//! - **A draw next to 1 picks the last neuron.** `ModBias`, `ModSquash` and
//!   `SubNeuron` threw.
//! - **The draws name the neuron `AddNeuron` adds.** TypeScript asked the platform
//!   for its UUID, so a recorded run named it anew each time.
//! - **That neuron always feeds another.** Unless told to go only forward,
//!   TypeScript could give it nothing to feed but itself.
//! - **A focus stays on the neurons it names.** `AddNeuron` in TypeScript went by
//!   position, and the new neuron moved each later one along by one.
//! - **An `IF` that `SubNeuron` leaves short of a role is an `IDENTITY` wherever it
//!   stands.** TypeScript passed over the first three positions, inputs included.
//! - **`SubNeuron` names no site,** the neuron being gone. TypeScript named the one
//!   that took its place.
//!
//! [`Creature::repair`] is NEAT-AI's `creature.fix()`, and differs in these:
//!
//! - **An `IF` that cannot hear all three roles is an `IDENTITY`.** TypeScript made
//!   it a random squash, a `TANH` or an `IDENTITY`, or moved a connection from one
//!   role to another, which changed what the `IF` decided.
//! - **A connection into an `IF` without a role is a positive one,** as it is when
//!   the network runs. TypeScript gave it the first role that was missing.
//! - **An aggregate that feeds only itself goes.** TypeScript took its
//!   self-connection away and then gave it something to feed at random.
//! - **A `MINIMUM` or `MAXIMUM` given its only value is an `IDENTITY` at once.**
//!   TypeScript left that to the next repair.
//! - **An output after the first that hears nothing leans to the last hidden
//!   neuron.** Its draw covers the outputs before it, and stops there instead.
//! - **A connection that takes over another's weight does not take its tags.**
//! - **Only what the frozen parts need stands in the way.** TypeScript also refused
//!   to remove what a frozen neuron fed.

use std::fmt;

use serde::Deserialize;

use crate::compact_creature::CompactError;
use crate::creature::{CreatureError, parse_synapse_type};
use crate::creature_type::Creature;
use crate::creature_validate::ValidationFailure;
use crate::depth::Edge;
use crate::frozen_topology::{FrozenCheck, check_frozen_structure};
use crate::prune_cleanup::{CleanupError, SynapseKey};
use crate::prune_neuron::PruneError;
use crate::prune_synapse::prune_synapse;

pub(crate) use connect::random_weight;
use graph::Graph;
pub(crate) use neurons::random_uuid;
pub(crate) use squash::random_squash;

pub use crate::depth::LayerBucket;
pub use squash::{FanIn, NeuronRole, RoleEffect, SquashEffect};
pub use values::Regularisation;

mod connect;
mod find;
mod graph;
mod neurons;
mod remove;
mod repair;
mod serial_run;
mod squash;
mod values;

/// A kind of change. The wire names are NEAT-AI's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum MutationOperator {
    /// Remove one self-connection.
    #[serde(rename = "SUB_SELF_CONN")]
    SubSelfConnection,
    /// Remove one connection from a neuron to an earlier one.
    #[serde(rename = "SUB_BACK_CONN")]
    SubBackConnection,
    /// Add a connection from a hidden neuron to itself.
    #[serde(rename = "ADD_SELF_CONN")]
    AddSelfConnection,
    /// Add a connection from a hidden or constant neuron to an earlier one.
    #[serde(rename = "ADD_BACK_CONN")]
    AddBackConnection,
    /// Add a connection from any neuron to a later one.
    #[serde(rename = "ADD_CONN")]
    AddConnection,
    /// Add a connection around the longest run of neurons in single file, from
    /// its first neuron to one its last feeds (NEAT-AI#3973).
    #[serde(rename = "ADD_SKIP_CONN")]
    AddSkipConnection,
    /// Change the weight of a connection.
    #[serde(rename = "MOD_WEIGHT")]
    ModifyWeight,
    /// Change the bias of a neuron.
    #[serde(rename = "MOD_BIAS")]
    ModifyBias,
    /// Give a neuron another squash.
    #[serde(rename = "MOD_SQUASH")]
    ModifySquash,
    /// Swap the squash and bias of two hidden neurons.
    #[serde(rename = "SWAP_NODES")]
    SwapNeurons,
    /// Add a hidden neuron, between any neuron and a later one.
    #[serde(rename = "ADD_NODE")]
    AddNeuron,
    /// Remove a hidden or constant neuron.
    #[serde(rename = "SUB_NODE")]
    SubNeuron,
    /// Remove one connection from any neuron to a later one, by
    /// [`prune_synapse()`], which rewrites what that decides.
    #[serde(rename = "SUB_CONN")]
    SubConnection,
}

/// What tunes the operators. The wire names are NEAT-AI's own.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
#[non_exhaustive]
pub struct MutationOptions {
    /// The range of the weight `AddConnection` and `AddSkipConnection` give a new
    /// connection, and `AddNeuron` the one from its new neuron: 1 is from -0.5 to
    /// 0.5 (NEAT-AI#3970).
    pub structural_weight_scale: f64,
    /// How many rounds of compaction leave alone a neuron `AddNeuron` adds
    /// (NEAT-AI#3970).
    pub structural_newborn_grace_rounds: u32,
    /// The fewest hidden neurons in single file that `AddSkipConnection` goes
    /// around. At least 2.
    pub skip_min_run_length: usize,
    /// What `ModifyWeight` holds weights to.
    pub weight_regularisation: Regularisation,
    /// What `ModifyBias` holds biases to.
    pub bias_regularisation: Regularisation,
    /// The squashes `ModifySquash` draws from, by the name to write, and how often
    /// it draws each against the others. `None` is NEAT-AI's own mix.
    pub squash_weights: Option<Vec<(String, f64)>>,
    /// Whether `ModifySquash` leaves outputs alone (NEAT-AI#3797).
    pub keep_output_squash: bool,
    /// How much of the time `ModifySquash` draws again, once, when it would put a
    /// squash that blocks the gradient in a long serial run (NEAT-AI#3974).
    pub deep_chain_squash_bias: f64,
    /// The fewest hidden neurons in single file that make a long run. At least 2.
    pub deep_chain_min_length: usize,
    /// What earlier changes of squash did. `None` draws by `squash_weights`.
    pub squash_effect: Option<SquashEffect>,
}

impl Default for MutationOptions {
    fn default() -> Self {
        Self {
            structural_weight_scale: 1.0,
            structural_newborn_grace_rounds: 0,
            skip_min_run_length: 4,
            weight_regularisation: Regularisation::default(),
            bias_regularisation: Regularisation::default(),
            squash_weights: None,
            keep_output_squash: false,
            deep_chain_squash_bias: 0.0,
            deep_chain_min_length: 4,
            squash_effect: None,
        }
    }
}

impl MutationOptions {
    fn check(&self) -> Result<(), MutationError> {
        let refuse = |message| Err(MutationError::BadOption(message));
        let scale = self.structural_weight_scale;
        if !scale.is_finite() || scale <= 0.0 {
            return refuse(format!(
                "structuralWeightScale must be a finite number greater than zero, was {scale}"
            ));
        }
        for (name, length) in [
            ("skipMinRunLength", self.skip_min_run_length),
            ("deepChainMinLength", self.deep_chain_min_length),
        ] {
            if length < 2 {
                return refuse(format!("{name} must be at least 2, was {length}"));
            }
        }
        let bias = self.deep_chain_squash_bias;
        if !(0.0..=1.0).contains(&bias) {
            return refuse(format!(
                "deepChainSquashBias must be between 0 and 1, was {bias}"
            ));
        }
        self.weight_regularisation.check("weightRegularisation")?;
        self.bias_regularisation.check("biasRegularisation")
    }
}

/// A change that was made.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Mutation {
    /// The UUID of the neuron it was made at. `None` when the change removed it.
    pub site: Option<String>,
    /// What to record once the creature is scored, when `ModifySquash` was given
    /// a [`SquashEffect`].
    pub resquash: Option<Resquash>,
}

/// A neuron given another squash.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct Resquash {
    /// The role the neuron had.
    pub role: NeuronRole,
    /// The name of its new squash.
    pub squash: String,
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
    /// The connections of a neuron that was an `IF` could not be made one a
    /// source, or the creature could not be made whole without changing what it
    /// computes or losing a frozen neuron.
    Repair(CleanupError),
    /// What was left without a connection could not be made whole.
    Prune(PruneError),
    /// A new creature could not be compacted.
    Compact(CompactError),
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
            Self::Repair(error) => error.fmt(f),
            Self::Prune(error) => error.fmt(f),
            Self::Compact(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MutationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Creature(error) => Some(error),
            Self::Refused(failure) => Some(failure),
            Self::Repair(error) => Some(error),
            Self::Prune(error) => Some(error),
            Self::Compact(error) => Some(error),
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
        self.refuse_hearing_inputs()?;
        let narrow = focus.is_some();
        match operator {
            MutationOperator::SubSelfConnection => self.remove_self_connection(focus, random),
            MutationOperator::SubBackConnection => {
                self.prune_connection(focus, random, |graph, focus| graph.back_connections(focus))
            }
            MutationOperator::AddSelfConnection => {
                self.join(focus, 1.0, random, |graph, focus, random| {
                    Ok(pick(&graph.self_connectable(focus), random)?.copied())
                })
            }
            MutationOperator::AddBackConnection => {
                self.join(focus, 1.0, random, |graph, focus, random| {
                    graph.new_back_connection(focus, random)
                })
            }
            MutationOperator::AddConnection => {
                let scale = options.structural_weight_scale;
                self.join(focus, scale, random, |graph, focus, random| {
                    graph.new_connection(narrow.then_some(focus), random)
                })
            }
            MutationOperator::AddSkipConnection => {
                let scale = options.structural_weight_scale;
                self.join(focus, scale, random, |graph, focus, _| {
                    Ok(graph.best_bypass(narrow.then_some(focus), options.skip_min_run_length))
                })
            }
            MutationOperator::ModifyWeight => {
                self.modify_weight(focus, &options.weight_regularisation, random)
            }
            MutationOperator::ModifyBias => {
                self.modify_bias(focus, &options.bias_regularisation, random)
            }
            MutationOperator::ModifySquash => self.modify_squash(focus, options, random),
            MutationOperator::SwapNeurons => self.swap_neurons(focus, random),
            MutationOperator::AddNeuron => self.add_neuron(focus, options, random),
            MutationOperator::SubNeuron => self.remove_neuron(focus, random),
            MutationOperator::SubConnection => {
                self.prune_connection(focus, random, |graph, focus| {
                    graph.forward_connections(focus)
                })
            }
        }
    }

    /// Remove one neuron's self-connection, unless something frozen would not
    /// survive it.
    fn remove_self_connection(
        &mut self,
        focus: Option<&[String]>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<Mutation>, MutationError> {
        let graph = Graph::new(self.structure());
        let looped = graph.removable_self_connections(&graph.focus(focus)?);
        let Some(&index) = pick(&looped, random)? else {
            return Ok(None);
        };
        let site = Self::wire_uuid(self.structure(), index);
        let mut changed = self.clone();
        changed.replace_structure(graph.without_self_connection(index)?);
        Ok(self.become_unless_frozen(changed, site))
    }

    /// Take a change that removed something, made at the neuron called `site`,
    /// unless something frozen did not survive it.
    fn become_unless_frozen(&mut self, changed: Self, site: String) -> Option<Mutation> {
        let check = FrozenCheck::default();
        if check_frozen_structure(self.structure(), changed.structure(), check).is_err() {
            return None;
        }
        *self = changed;
        let survives = self.structure().neurons.iter().any(|n| n.uuid == site);
        let mut mutation = self.changed_at(site);
        mutation.site = mutation.site.filter(|_| survives);
        Some(mutation)
    }

    /// Remove the connection on one of the rows `choices` answers, and rewrite
    /// what that decides.
    fn prune_connection(
        &mut self,
        focus: Option<&[String]>,
        random: &mut dyn FnMut() -> f64,
        choices: impl Fn(&Graph<'_>, &[bool]) -> Vec<usize>,
    ) -> Result<Option<Mutation>, MutationError> {
        let graph = Graph::new(self.structure());
        let rows = choices(&graph, &graph.focus(focus)?);
        let Some(&row) = pick(&rows, random)? else {
            return Ok(None);
        };
        let synapse = &self.structure().synapses[row];
        let key = SynapseKey {
            from_uuid: synapse.from_uuid.clone(),
            to_uuid: synapse.to_uuid.clone(),
            role: parse_synapse_type(synapse.synapse_type.as_deref()),
        };
        let pruned = match prune_synapse(self.structure(), &key, None) {
            Ok(pruned) => pruned.creature,
            Err(
                PruneError::Frozen { .. }
                | PruneError::FrozenSynapse { .. }
                | PruneError::FrozenTopology(_),
            ) => return Ok(None),
            Err(error) => return Err(MutationError::Prune(error)),
        };
        let mut changed = self.clone();
        changed.replace_structure(pruned);
        Ok(self.become_unless_frozen(changed, key.to_uuid))
    }

    /// Add the connection `choose` answers, with a weight between plus and minus
    /// half of `scale`.
    fn join(
        &mut self,
        focus: Option<&[String]>,
        scale: f64,
        random: &mut dyn FnMut() -> f64,
        choose: impl Fn(&Graph<'_>, &[bool], &mut dyn FnMut() -> f64) -> ChosenEdge,
    ) -> Result<Option<Mutation>, MutationError> {
        let graph = Graph::new(self.structure());
        let Some((from, to)) = choose(&graph, &graph.focus(focus)?, random)? else {
            return Ok(None);
        };
        let weight = random_weight(scale, random)?;
        let role = graph.new_role(to, random)?;
        let from = Self::wire_uuid(self.structure(), from);
        let site = Self::wire_uuid(self.structure(), to);
        self.connect(&from, &site, role, weight)
            .map_err(MutationError::Refused)?;
        Ok(Some(self.changed_at(site)))
    }

    /// A change has been made at the neuron called `site`.
    fn changed_at(&mut self, site: String) -> Mutation {
        self.clear_memetic();
        Mutation {
            site: Some(site),
            resquash: None,
        }
    }
}

type ChosenEdge = Result<Option<Edge>, MutationError>;

/// The next random number.
pub(crate) fn draw(random: &mut dyn FnMut() -> f64) -> Result<f64, MutationError> {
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
