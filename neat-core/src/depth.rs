//! How deep each of a creature's neurons is, and where depth leaves no way
//! round (NEAT-AI#4488).
//!
//! A neuron's depth is its longest path from an input. Where a depth holds one
//! neuron, and it feeds the only one at the next depth, a zero gradient there
//! reaches nothing before it (NEAT-AI#3972). The mutation operators, the
//! gradient-depth probe and synthetic connections all read depth from here.
//!
//! ```
//! use neat_core::depth::Wiring;
//!
//! // Input 0 feeds hidden 1, which feeds hidden 2, which feeds output 3.
//! let wiring = Wiring::new(
//!     vec![true, false, false, false],
//!     1,
//!     vec![(0, 1), (1, 2), (2, 3)],
//! )?;
//!
//! assert_eq!(wiring.depths(), [0, 1, 2, 3]);
//! let chains = wiring.serial_chains();
//! assert_eq!(chains[0].members, [1, 2, 3]);
//! # Ok::<(), neat_core::depth::WiringError>(())
//! ```

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::creature::CreatureExport;
use crate::creature_type::Creature;
use crate::if_graft::canonical_synapse_keys;

/// The `(from, to)` indices of a connection, inputs first. An `IF` can hear one
/// source in several roles; they are one connection here.
pub type Edge = (usize, usize);

/// Which neurons feed which, by index: inputs first, outputs last.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wiring {
    /// In order of source, then target.
    pub(crate) edges: Vec<Edge>,
    /// What each neuron hears, in order.
    sources: Vec<Vec<usize>>,
    /// Whether each neuron is an input or a constant, which hears nothing.
    source_only: Vec<bool>,
    outputs: usize,
    pub(crate) size: usize,
}

/// Why a [`Wiring`] cannot be built.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WiringError {
    /// There are more outputs than neurons.
    TooManyOutputs {
        /// How many outputs were given.
        outputs: usize,
        /// How many neurons there are.
        neurons: usize,
    },
    /// A connection names a neuron there is none of.
    NoSuchNeuron {
        /// The connection.
        edge: Edge,
        /// How many neurons there are.
        neurons: usize,
    },
    /// A connection into an input or a constant.
    IntoSourceOnly {
        /// The connection.
        edge: Edge,
    },
    /// [`Wiring::from_columns`] was given a source without a target, or the reverse.
    UnpairedEnds {
        /// How many sources.
        sources: usize,
        /// How many targets.
        targets: usize,
    },
}

impl fmt::Display for WiringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyOutputs { outputs, neurons } => {
                write!(f, "{outputs} outputs, but only {neurons} neurons")
            }
            Self::NoSuchNeuron {
                edge: (from, to),
                neurons,
            } => write!(
                f,
                "a connection from neuron {from} to neuron {to}, but only {neurons} neurons"
            ),
            Self::IntoSourceOnly { edge: (from, to) } => write!(
                f,
                "a connection from neuron {from} into neuron {to}, an input or a constant"
            ),
            Self::UnpairedEnds { sources, targets } => {
                write!(f, "{sources} connection sources, but {targets} targets")
            }
        }
    }
}

impl std::error::Error for WiringError {}

/// A maximal run of at least two depths that hold one neuron each, every one
/// feeding the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerialChain {
    /// The depth of the first member. Each later one is a depth deeper.
    pub start_depth: usize,
    /// The run's neurons, shallowest first. Only the last can be an output.
    pub members: Vec<usize>,
}

impl SerialChain {
    /// The depth of the last member.
    #[must_use]
    pub fn end_depth(&self) -> usize {
        self.start_depth + self.members.len() - 1
    }
}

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

impl LayerBucket {
    /// Its name on the wire.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::InputAdjacent => "input-adjacent",
            Self::Mid => "mid",
            Self::OutputAdjacent => "output-adjacent",
        }
    }
}

impl From<&Creature> for Wiring {
    fn from(creature: &Creature) -> Self {
        Self::of(creature.structure())
    }
}

impl Wiring {
    /// The wiring of `source_only.len()` neurons, the last `outputs` of them
    /// outputs. `source_only` says which are inputs or constants. Connections
    /// can be in any order, and repeat.
    ///
    /// # Errors
    ///
    /// When there are more outputs than neurons, or a connection names a neuron
    /// there is none of or goes into an input or a constant.
    pub fn new(
        source_only: Vec<bool>,
        outputs: usize,
        edges: Vec<Edge>,
    ) -> Result<Self, WiringError> {
        let neurons = source_only.len();
        if outputs > neurons {
            return Err(WiringError::TooManyOutputs { outputs, neurons });
        }
        if let Some(&edge) = edges.iter().find(|(from, to)| *from.max(to) >= neurons) {
            return Err(WiringError::NoSuchNeuron { edge, neurons });
        }
        if let Some(&edge) = edges.iter().find(|&&(_, to)| source_only[to]) {
            return Err(WiringError::IntoSourceOnly { edge });
        }
        Ok(Self::sorted(source_only, outputs, edges))
    }

    /// [`Self::new`], as WASM is called: 1 for an input or a constant, and each
    /// connection's ends in a column of their own.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], or when the columns differ in length.
    pub fn from_columns(
        source_only: &[u8],
        outputs: u32,
        from: &[u32],
        to: &[u32],
    ) -> Result<Self, WiringError> {
        if from.len() != to.len() {
            return Err(WiringError::UnpairedEnds {
                sources: from.len(),
                targets: to.len(),
            });
        }
        let ends = from.iter().zip(to);
        let edges = ends.map(|(&from, &to)| (from as usize, to as usize));
        let source_only = source_only.iter().map(|&flag| flag != 0);
        Self::new(source_only.collect(), outputs as usize, edges.collect())
    }

    /// How many neurons there are.
    #[must_use]
    pub const fn neurons(&self) -> usize {
        self.size
    }

    /// The wiring of a [`Creature`]'s structure, whose connections all resolve.
    pub(crate) fn of(creature: &CreatureExport) -> Self {
        let keys = canonical_synapse_keys(creature);
        let edges = keys.into_iter().map(|(from, to, _)| (from, to)).collect();
        let constant = creature.neurons.iter().map(|n| n.neuron_type == "constant");
        let source_only = vec![true; creature.input].into_iter().chain(constant);
        Self::sorted(source_only.collect(), creature.output, edges)
    }

    fn sorted(source_only: Vec<bool>, outputs: usize, mut edges: Vec<Edge>) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let size = source_only.len();
        let mut sources = vec![Vec::new(); size];
        for &(from, to) in &edges {
            sources[to].push(from);
        }
        Self {
            edges,
            sources,
            source_only,
            outputs,
            size,
        }
    }

    /// The neurons `index` feeds, itself included when it does.
    pub(crate) fn fed_by(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.edges.partition_point(|&(from, _)| from < index);
        self.edges[start..]
            .iter()
            .take_while(move |(from, _)| *from == index)
            .map(|&(_, to)| to)
    }

    /// The neurons `index` hears, itself included when it does.
    pub(crate) fn heard_by(&self, index: usize) -> &[usize] {
        &self.sources[index]
    }

    /// Whether `to` hears `from`, in any role.
    pub(crate) fn connects(&self, from: usize, to: usize) -> bool {
        self.sources[to].binary_search(&from).is_ok()
    }

    /// Whether `index` is an input or a constant, which hears nothing.
    pub(crate) fn is_source_only(&self, index: usize) -> bool {
        self.source_only[index]
    }

    /// The outputs are the last neurons.
    pub(crate) fn first_output(&self) -> usize {
        self.size - self.outputs
    }

    pub(crate) fn is_output(&self, index: usize) -> bool {
        index >= self.first_output()
    }

    /// How deep each neuron is: 0 for an input or a constant, and one more than
    /// the deepest hidden neuron for every output. Self-connections, and what an
    /// output feeds, do not count.
    #[must_use]
    pub fn depths(&self) -> Vec<usize> {
        let hidden = |index: usize| !self.is_source_only(index) && !self.is_output(index);
        let counts = |from: usize, to: usize| from != to && !self.is_output(from);
        let mut waiting = vec![0_usize; self.size];
        for &(from, to) in &self.edges {
            waiting[to] += usize::from(counts(from, to));
        }
        let mut depths: Vec<Option<usize>> = (0..self.size)
            .map(|index| match () {
                () if self.is_source_only(index) => Some(0),
                () if hidden(index) && waiting[index] == 0 => Some(1),
                () => None,
            })
            .collect();

        let mut ready: Vec<usize> = (0..self.size).filter(|&i| depths[i].is_some()).collect();
        while let Some(from) = ready.pop() {
            let next = depths[from].map(|depth| depth + 1);
            for to in self.fed_by(from).filter(|&to| counts(from, to)) {
                depths[to] = depths[to].max(next);
                waiting[to] -= 1;
                if waiting[to] == 0 {
                    ready.push(to);
                }
            }
        }

        // A neuron on a loop, that nothing outside it feeds: one more than what is
        // known of its sources.
        for index in (0..self.size).filter(|&index| hidden(index)) {
            if depths[index].is_none() {
                let sources = self.heard_by(index).iter().filter(|&&from| from != index);
                let deepest = sources.filter_map(|&from| depths[from]).max();
                depths[index] = Some(deepest.unwrap_or(0) + 1);
            }
        }
        let deepest = (0..self.size).filter(|&index| hidden(index));
        let last = deepest.filter_map(|index| depths[index]).max().unwrap_or(0) + 1;
        (0..self.size)
            .map(|index| match depths[index] {
                Some(depth) if !self.is_output(index) => depth,
                _ => last,
            })
            .collect()
    }

    /// Every serial chain, shallowest first.
    #[must_use]
    pub fn serial_chains(&self) -> Vec<SerialChain> {
        let by_depth = by_depth(&self.depths());
        let alone = |depth: usize| match by_depth.get(depth).map(Vec::as_slice) {
            Some(&[index]) => Some(index),
            _ => None,
        };

        let mut chains = Vec::new();
        let mut members: Vec<usize> = Vec::new();
        // Depth 0 is the inputs and constants, which nothing feeds.
        for depth in 1..=by_depth.len() {
            let here = alone(depth);
            let follows = matches!((members.last(), here), (Some(&last), Some(here)) if self.connects(last, here));
            if !follows {
                let members = std::mem::take(&mut members);
                if members.len() > 1 {
                    let start_depth = depth - members.len();
                    chains.push(SerialChain {
                        start_depth,
                        members,
                    });
                }
            }
            members.extend(here);
        }
        chains
    }

    /// Where the neuron at `index` sits between the inputs and the outputs.
    ///
    /// # Panics
    ///
    /// When there is no neuron at `index`.
    #[must_use]
    pub fn layer_bucket(&self, index: usize) -> LayerBucket {
        if self.is_output(index) {
            return LayerBucket::OutputAdjacent;
        }
        let depths = self.depths();
        let deepest = depths[..self.first_output()].iter().max();
        match depths[index] {
            0 | 1 => LayerBucket::InputAdjacent,
            depth if Some(&depth) == deepest => LayerBucket::OutputAdjacent,
            _ => LayerBucket::Mid,
        }
    }
}

/// The neurons at each depth, in order.
pub(crate) fn by_depth(depths: &[usize]) -> Vec<Vec<usize>> {
    let deepest = depths.iter().copied().max().unwrap_or(0);
    let mut levels = vec![Vec::new(); deepest + 1];
    for (index, &depth) in depths.iter().enumerate() {
        levels[depth].push(index);
    }
    levels
}
