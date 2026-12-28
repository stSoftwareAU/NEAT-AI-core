//! How much gradient reaches a creature's hidden neurons at each depth, and what
//! stops it (NEAT-AI#4488).
//!
//! This only measures: it changes nothing, draws no random number, and no trainer
//! calls it. Every output starts with a gradient of 1, and each connection to a
//! deeper neuron carries it back by what that neuron does with the connection on
//! that sample.
//!
//! [`gradient_depth_json`] is the same measurement across the WASM boundary:
//!
//! ```json
//! { "ok": true, "profile": { "samples": 2, "maxDepth": 3, "buckets": [], "serialChain": null } }
//! { "ok": false, "failure": { "class": "AssertionError", "reason": "", "message": "…",
//!     "neuronIndex": null, "synapseIndex": null, "malformed": false } }
//! ```

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;

use serde::Serialize;

use crate::creature::{CreatureError, CreatureExport, compile_creature, parse_squash_name};
use crate::creature_round_trip_json::{assertion, failure};
use crate::creature_type::Creature;
use crate::creature_validate_json::ValidationFailureJson;
use crate::depth::Wiring;
use crate::derivative::apply_derivative;
use crate::if_graft::canonical_synapse_keys;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// How many gradients of each depth the quantiles are read from, unless the
/// caller says.
pub const DEFAULT_QUANTILE_SAMPLE_LIMIT: NonZeroUsize = NonZeroUsize::new(100_000).unwrap();

/// The runner-up of a `MINIMUM` or `MAXIMUM` is within this share of the winner's
/// size, and is given up to `RUNNER_UP_LEAK` of the gradient.
const RUNNER_UP_WINDOW: f64 = 0.2;
const RUNNER_UP_LEAK: f64 = 0.15;
/// The least a winner's size counts as, so that one at about 0 has a window.
const RUNNER_UP_FLOOR: f64 = 1e-7;

/// Why a connection carried nothing back to a neuron whose gradient was 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ZeroGradientCause {
    /// It goes into a squash that is flat there: one that has saturated, or one
    /// such as `STEP` that is flat everywhere.
    ZeroDerivative,
    /// It lost a `MINIMUM` or `MAXIMUM`, and was not close.
    UnselectedMinMax,
    /// It goes into the branch an `IF` did not take.
    UntakenIfBranch,
    /// It goes into an `IF`'s condition.
    IfCondition,
    /// Its weight is 0.
    ZeroWeight,
    /// The neuron it goes into had no gradient either.
    DownstreamZero,
    /// It carried some, and the neuron's others took it away again.
    Cancellation,
    /// The neuron feeds nothing deeper.
    Unreached,
}

impl ZeroGradientCause {
    /// Every cause there is.
    pub const ALL: [Self; 8] = [
        Self::ZeroDerivative,
        Self::UnselectedMinMax,
        Self::UntakenIfBranch,
        Self::IfCondition,
        Self::ZeroWeight,
        Self::DownstreamZero,
        Self::Cancellation,
        Self::Unreached,
    ];
}

/// The gradients of one depth, or of one serial chain.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GradientDepthBucket {
    /// The depth, or that of the chain's first neuron.
    pub depth: usize,
    /// How many neurons were measured.
    pub neurons: usize,
    /// One for each neuron on each sample.
    pub observations: usize,
    /// How many were exactly 0.
    pub zero_observations: usize,
    /// Their share.
    pub zero_fraction: f64,
    /// The mean size of the gradients, zeros included.
    pub mean_abs_gradient: f64,
    /// The median size, by nearest rank.
    pub median_abs_gradient: f64,
    /// The 95th percentile, by nearest rank.
    pub p95_abs_gradient: f64,
    /// The largest size.
    pub max_abs_gradient: f64,
    /// How often a neuron had a gradient on two samples in a row.
    pub sign_flip_comparisons: usize,
    /// How often the second had the other sign.
    pub sign_flips: usize,
    /// Their share.
    pub sign_flip_rate: f64,
    /// What stopped the gradients that were 0, by connection. Every cause is here.
    pub zero_causes: BTreeMap<ZeroGradientCause, usize>,
    /// The squashes behind [`ZeroGradientCause::ZeroDerivative`], as the creature
    /// names them, the most frequent first.
    pub zero_derivative_squashes: Vec<(String, usize)>,
    /// Whether the quantiles are of the first gradients only.
    pub quantiles_truncated: bool,
}

/// The gradients of a creature's longest serial chain.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SerialChainProfile {
    /// The depth of its first neuron.
    pub start_depth: usize,
    /// Its neurons by index, shallowest first. An output among them is not
    /// measured.
    pub members: Vec<usize>,
    /// The gradients of all of them together.
    pub aggregate: GradientDepthBucket,
}

/// What [`probe_gradient_depth`] measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GradientDepthProfile {
    /// How many samples there were.
    pub samples: usize,
    /// How deep the outputs are.
    pub max_depth: usize,
    /// Each depth that has a hidden neuron, shallowest first.
    pub buckets: Vec<GradientDepthBucket>,
    /// The longest serial chain, and the deepest of those.
    pub serial_chain: Option<SerialChainProfile>,
}

/// Why [`probe_gradient_depth`] could not measure.
#[derive(Debug)]
#[non_exhaustive]
pub enum GradientDepthError {
    /// There was no sample.
    NoSamples,
    /// The values do not divide into samples.
    UnevenSamples {
        /// How many values were given.
        values: usize,
        /// How many inputs the creature has.
        inputs: usize,
    },
    /// The creature cannot be activated.
    Compile(CreatureError),
    /// A gradient is too large to be a number.
    NotFinite {
        /// The neuron's index, inputs first.
        neuron: usize,
        /// The sample, from 0.
        sample: usize,
    },
}

impl fmt::Display for GradientDepthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSamples => write!(f, "the gradient-depth probe needs at least one sample"),
            Self::UnevenSamples { values, inputs } => write!(
                f,
                "{values} values do not make whole samples for a creature with {inputs} inputs"
            ),
            Self::Compile(error) => write!(f, "{error}"),
            Self::NotFinite { neuron, sample } => write!(
                f,
                "the gradient of neuron {neuron} on sample {sample} is not finite"
            ),
        }
    }
}

impl std::error::Error for GradientDepthError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Compile(error) => Some(error),
            _ => None,
        }
    }
}

/// What share of a neuron's gradient a connection carries back from it.
type Route = Result<f64, ZeroGradientCause>;

/// What stopped a gradient, and the flat squash if one did.
type Blame<'a> = (ZeroGradientCause, Option<&'a str>);

struct Connection {
    from: usize,
    to: usize,
    role: SynapseType,
    weight: f64,
}

/// A neuron that is not an input or a constant.
struct Neuron<'a> {
    bias: f64,
    squash: SquashType,
    squash_name: &'a str,
    /// What it hears, as indices into the connections.
    heard: Vec<usize>,
}

/// The creature as the probe walks it. Neurons are by index, inputs first.
struct Walk<'a> {
    connections: Vec<Connection>,
    /// `None` for an input or a constant.
    neurons: Vec<Option<Neuron<'a>>>,
    /// The connections that carry gradient back to each neuron: those from it
    /// that go deeper.
    deeper: Vec<Vec<usize>>,
    /// The hidden neurons, deepest first, so that what a neuron feeds is known
    /// before it.
    hidden: Vec<usize>,
}

/// Measure the gradient that reaches each hidden neuron of `creature`.
///
/// `samples` holds the inputs of one sample after another. Their order matters to
/// the sign flips alone, which compare each with the one before it.
/// `quantile_sample_limit` is how many gradients of each depth the quantiles are
/// read from.
///
/// A connection that does not go deeper carries nothing back, though what it adds
/// to a neuron still counts there.
///
/// # Errors
///
/// When there is no sample or part of one, the creature cannot be activated, or a
/// gradient is not finite.
pub fn probe_gradient_depth(
    creature: &Creature,
    samples: &[f32],
    quantile_sample_limit: NonZeroUsize,
) -> Result<GradientDepthProfile, GradientDepthError> {
    let structure = creature.structure();
    let inputs = structure.input;
    let mut network = compile_creature(structure).map_err(GradientDepthError::Compile)?;
    if samples.is_empty() {
        return Err(GradientDepthError::NoSamples);
    }
    let values = samples.len();
    if !values.is_multiple_of(inputs) {
        return Err(GradientDepthError::UnevenSamples { values, inputs });
    }

    let wiring = Wiring::from(creature);
    let depths = wiring.depths();
    let max_depth = depths.iter().copied().max().unwrap_or(0);
    let walk = Walk::of(structure, &wiring, &depths)?;
    // The longest, and of two as long the deeper.
    let chains = wiring.serial_chains().into_iter();
    let chain = chains.max_by_key(|chain| chain.members.len());
    let mut in_chain = vec![false; wiring.neurons()];
    for &index in chain.iter().flat_map(|chain| &chain.members) {
        in_chain[index] = true;
    }

    let mut by_depth = vec![Tally::default(); max_depth + 1];
    let mut along_chain = Tally::default();
    let mut routes: Vec<Route> = vec![Ok(0.0); walk.connections.len()];
    let mut gradients = vec![0.0_f64; wiring.neurons()];
    gradients[wiring.first_output()..].fill(1.0);
    for (sample, record) in samples.chunks_exact(inputs).enumerate() {
        network.reset_state();
        network.activate_and_trace(record, structure.output);
        for neuron in walk.neurons.iter().flatten() {
            neuron.route(&walk.connections, network.activations(), &mut routes);
        }
        for &index in &walk.hidden {
            // Where nothing arrived there is nothing to carry back, however steep
            // the squash there.
            let carried = walk.deeper[index].iter().map(|&connection| {
                match gradients[walk.connections[connection].to] {
                    0.0 => 0.0,
                    gradient => gradient * routes[connection].unwrap_or(0.0),
                }
            });
            let gradient: f64 = carried.sum();
            if !gradient.is_finite() {
                return Err(GradientDepthError::NotFinite {
                    neuron: index,
                    sample,
                });
            }
            let blamed = match gradient == 0.0 {
                true => walk.blame(index, &routes, &gradients),
                false => Vec::new(),
            };
            // 0 before the first sample, which has nothing to be compared with.
            let previous = std::mem::replace(&mut gradients[index], gradient);
            let along_chain = in_chain[index].then_some(&mut along_chain);
            for tally in std::iter::once(&mut by_depth[depths[index]]).chain(along_chain) {
                tally.add(gradient, previous, &blamed, quantile_sample_limit);
            }
        }
    }

    let samples = values / inputs;
    let measured = by_depth.into_iter().enumerate();
    let measured = measured.filter(|(_, tally)| tally.observations > 0);
    Ok(GradientDepthProfile {
        samples,
        max_depth,
        buckets: measured
            .map(|(depth, tally)| tally.finish(depth, samples))
            .collect(),
        serial_chain: chain.map(|chain| SerialChainProfile {
            start_depth: chain.start_depth,
            members: chain.members,
            aggregate: along_chain.finish(chain.start_depth, samples),
        }),
    })
}

impl<'a> Walk<'a> {
    fn of(
        structure: &'a CreatureExport,
        wiring: &Wiring,
        depths: &[usize],
    ) -> Result<Self, GradientDepthError> {
        let keys = canonical_synapse_keys(structure).into_iter();
        let connections = keys.zip(&structure.synapses);
        let connections = connections.map(|((from, to, role), synapse)| Connection {
            from,
            to,
            role: SynapseType::from(role),
            weight: synapse.weight,
        });
        let connections: Vec<Connection> = connections.collect();

        let mut deeper = vec![Vec::new(); wiring.neurons()];
        let mut heard = deeper.clone();
        for (index, connection) in connections.iter().enumerate() {
            heard[connection.to].push(index);
            if depths[connection.to] > depths[connection.from] {
                deeper[connection.from].push(index);
            }
        }
        let neurons = heard.into_iter().enumerate().map(|(index, heard)| {
            if wiring.is_source_only(index) {
                return Ok(None);
            }
            let neuron = &structure.neurons[index - structure.input];
            let squash_name = neuron.squash.as_deref().unwrap_or("IDENTITY");
            Ok(Some(Neuron {
                bias: neuron.bias,
                squash: parse_squash_name(squash_name)?,
                squash_name,
                heard,
            }))
        });
        let neurons: Vec<_> = neurons
            .collect::<Result<_, CreatureError>>()
            .map_err(GradientDepthError::Compile)?;

        let hidden = 0..wiring.first_output();
        let mut hidden: Vec<usize> = hidden.filter(|&i| !wiring.is_source_only(i)).collect();
        hidden.sort_unstable_by_key(|&index| Reverse((depths[index], index)));
        Ok(Self {
            connections,
            neurons,
            deeper,
            hidden,
        })
    }

    /// What stopped the gradient of the neuron at `index`, by connection.
    fn blame(&self, index: usize, routes: &[Route], gradients: &[f64]) -> Vec<Blame<'a>> {
        let blamed = self.deeper[index].iter().map(|&connection| {
            let to = self.connections[connection].to;
            match routes[connection] {
                Err(ZeroGradientCause::ZeroDerivative) => {
                    let squash = self.neurons[to].as_ref().map(|neuron| neuron.squash_name);
                    (ZeroGradientCause::ZeroDerivative, squash)
                }
                Err(cause) => (cause, None),
                Ok(_) if gradients[to] == 0.0 => (ZeroGradientCause::DownstreamZero, None),
                Ok(_) => (ZeroGradientCause::Cancellation, None),
            }
        });
        let blamed: Vec<_> = blamed.collect();
        match blamed.is_empty() {
            true => vec![(ZeroGradientCause::Unreached, None)],
            false => blamed,
        }
    }
}

impl Neuron<'_> {
    /// Set the route back along each connection this neuron hears, for the sample
    /// that left `activations`.
    fn route(&self, connections: &[Connection], activations: &[f32], routes: &mut [Route]) {
        let value =
            |connection: &Connection| f64::from(activations[connection.from]) * connection.weight;
        let heard = || self.heard.iter().map(|&index| (index, &connections[index]));
        let mut set = |share: &dyn Fn(usize, &Connection) -> Route| {
            for (index, connection) in heard() {
                routes[index] = match connection.weight == 0.0 {
                    true => Err(ZeroGradientCause::ZeroWeight),
                    false => share(index, connection).map(|share| share * connection.weight),
                };
            }
        };

        match self.squash {
            SquashType::Minimum | SquashType::Maximum => {
                let sign = if self.squash == SquashType::Minimum {
                    1.0
                } else {
                    -1.0
                };
                // The first of the least, whichever way round this looks.
                let ranked = heard().map(|(index, connection)| (index, sign * value(connection)));
                let winner = ranked.reduce(|best, next| if next.1 < best.1 { next } else { best });
                let Some((winner, least)) = winner else {
                    return;
                };
                set(&|index, connection| {
                    if index == winner {
                        return Ok(1.0);
                    }
                    let behind = sign * value(connection) - least;
                    let window = least.abs().max(RUNNER_UP_FLOOR) * RUNNER_UP_WINDOW;
                    if behind > window {
                        return Err(ZeroGradientCause::UnselectedMinMax);
                    }
                    Ok(RUNNER_UP_LEAK * (1.0 - behind / window))
                });
            }
            SquashType::If => {
                let condition = heard().filter(|(_, c)| c.role == SynapseType::Condition);
                let positive = condition.map(|(_, c)| value(c)).sum::<f64>() > 0.0;
                set(&|_, connection| match connection.role {
                    SynapseType::Condition => Err(ZeroGradientCause::IfCondition),
                    role if positive == (role != SynapseType::Negative) => Ok(1.0),
                    _ => Err(ZeroGradientCause::UntakenIfBranch),
                });
            }
            squash => {
                let sum = heard().fold(self.bias, |sum, (_, c)| sum + value(c));
                let slope = f64::from(apply_derivative(squash, sum as f32));
                set(&|_, _| match slope == 0.0 {
                    true => Err(ZeroGradientCause::ZeroDerivative),
                    false => Ok(slope),
                });
            }
        }
    }
}

#[derive(Clone, Default)]
struct Tally<'a> {
    observations: usize,
    zeros: usize,
    sum: f64,
    max: f64,
    compared: usize,
    flips: usize,
    /// Of the first of them only, up to the limit.
    sizes: Vec<f64>,
    causes: BTreeMap<ZeroGradientCause, usize>,
    squashes: BTreeMap<&'a str, usize>,
}

impl<'a> Tally<'a> {
    fn add(&mut self, gradient: f64, previous: f64, blamed: &[Blame<'a>], limit: NonZeroUsize) {
        let size = gradient.abs();
        self.observations += 1;
        self.zeros += usize::from(size == 0.0);
        self.sum += size;
        self.max = self.max.max(size);
        if self.sizes.len() < limit.get() {
            self.sizes.push(size);
        }
        if gradient != 0.0 && previous != 0.0 {
            self.compared += 1;
            self.flips += usize::from((gradient > 0.0) != (previous > 0.0));
        }
        for &(cause, squash) in blamed {
            *self.causes.entry(cause).or_default() += 1;
            if let Some(squash) = squash {
                *self.squashes.entry(squash).or_default() += 1;
            }
        }
    }

    /// Of at least one observation. Every neuron has one on every sample.
    fn finish(mut self, depth: usize, samples: usize) -> GradientDepthBucket {
        self.sizes.sort_unstable_by(f64::total_cmp);
        let quantile = |fraction: f64| {
            let rank = (fraction * self.sizes.len() as f64).ceil() as usize;
            self.sizes[rank - 1]
        };
        let share = |part: usize, whole: usize| part as f64 / whole.max(1) as f64;
        let causes = ZeroGradientCause::ALL.map(|cause| {
            let blamed = self.causes.get(&cause).copied();
            (cause, blamed.unwrap_or(0))
        });
        let squashes = self.squashes.into_iter();
        let squashes = squashes.map(|(squash, blamed)| (squash.to_owned(), blamed));
        let mut squashes: Vec<_> = squashes.collect();
        squashes.sort_by_key(|(_, blamed)| Reverse(*blamed));
        GradientDepthBucket {
            depth,
            neurons: self.observations / samples,
            observations: self.observations,
            zero_observations: self.zeros,
            zero_fraction: share(self.zeros, self.observations),
            mean_abs_gradient: self.sum / self.observations as f64,
            median_abs_gradient: quantile(0.5),
            p95_abs_gradient: quantile(0.95),
            max_abs_gradient: self.max,
            sign_flip_comparisons: self.compared,
            sign_flips: self.flips,
            sign_flip_rate: share(self.flips, self.compared),
            zero_causes: causes.into_iter().collect(),
            zero_derivative_squashes: squashes,
            quantiles_truncated: self.sizes.len() < self.observations,
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    Measured {
        ok: bool,
        profile: GradientDepthProfile,
    },
    Failed {
        ok: bool,
        failure: ValidationFailureJson,
    },
}

/// [`probe_gradient_depth`] of a creature's JSON, as the module says it. This
/// never panics.
#[must_use]
pub fn gradient_depth_json(
    creature: &str,
    samples: &[f32],
    quantile_sample_limit: Option<usize>,
) -> String {
    let limit = match quantile_sample_limit {
        None => Some(DEFAULT_QUANTILE_SAMPLE_LIMIT),
        Some(limit) => NonZeroUsize::new(limit),
    };
    let limit = limit.ok_or_else(|| assertion("the quantiles need a gradient to read".to_owned()));
    let measured = limit.and_then(|limit| {
        let creature = Creature::from_json(creature).map_err(failure)?;
        probe_gradient_depth(&creature, samples, limit)
            .map_err(|error| assertion(error.to_string()))
    });
    let response = match measured {
        Ok(profile) => Response::Measured { ok: true, profile },
        Err(failure) => Response::Failed { ok: false, failure },
    };
    serde_json::to_string(&response).expect("a response holds nothing JSON cannot")
}
