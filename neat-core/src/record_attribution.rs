//! Error attribution for one recorded sample (NEAT-AI#4417).
//!
//! Discovery records, for every neuron a sample's output error reaches, the
//! neuron's pre-squash value and the value-space error attributed to it. The
//! walk starts at the outputs and shares each neuron's error between the
//! parents that can plausibly absorb it:
//!
//! - a share grows with the link's weight², because the smallest change in
//!   *activations* that moves the sum by `Δv` puts `Δv · w² / Σw²` on each link;
//! - a saturated parent takes less ([`crate::safe_zone`]);
//! - no parent is asked for an activation its squash cannot produce: the share
//!   is clamped to that boundary and the rest goes to the other links.
//!
//! This is analysis of the raw creature, not a training step: no adjusted
//! weights or biases take part. Training is [`crate::topological_backprop`].
//!
//! A neuron keeps the error of the first path that reaches it and shares it on
//! once. An aggregate (`IF`, `MINIMUM`, `MAXIMUM`) also keeps its first error,
//! but passes every later request on to its selected branch, because a later
//! request can reach a parent the first one did not.

use std::fmt;

use crate::elastic_distribution::apply_distribute_elastic_error_checked;
use crate::error::apply_calculate_error;
use crate::safe_zone::{apply_safe_zone_adjustment, has_saturation_rule};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;
use crate::topological_backprop::{NEURON_TYPE_CONSTANT, NEURON_TYPE_INPUT};
use crate::unsquash::apply_unsquash;

/// An activation this close to its target carries no error.
const ACTIVATION_TOLERANCE: f64 = 1e-8;
/// Shares, gates and residues at or below this are zero.
const PLANK: f64 = 1e-12;
/// Slack on a range boundary, so a target sitting on it is not refused.
const TARGET_EPSILON: f64 = 1e-9;
/// Gate on a link whose implied target its parent should not be asked for.
const UNDESIRABLE_TARGET_GATE: f64 = 0.1;
/// Largest magnitude an unsquashed value may take.
const VALUE_LIMIT: f64 = 1e12;
/// `Number.MAX_SAFE_INTEGER`: a branch value at or past it is never selected.
const BRANCH_VALUE_LIMIT: f64 = 9_007_199_254_740_991.0;

/// A creature's topology, packed by neuron index.
///
/// The per-neuron slices share one length. `range_low` and `range_high` are the
/// activation range each neuron's targets are held to.
#[derive(Debug, Clone, Copy)]
pub struct RecordTopologyInput<'a> {
    /// Neuron category codes, `NEURON_TYPE_*` in [`crate::topological_backprop`].
    pub neuron_types: &'a [u8],
    /// [`SquashType`] codes; ignored for inputs and constants.
    pub squash_types: &'a [u8],
    /// Raw biases.
    pub biases: &'a [f64],
    /// Lowest activation each neuron can produce.
    pub range_low: &'a [f64],
    /// Highest activation each neuron can produce.
    pub range_high: &'a [f64],
    /// Number of inward synapses of each neuron.
    pub inward_counts: &'a [u32],
    /// Source neuron of each synapse, grouped by target neuron.
    pub from: &'a [u32],
    /// Raw weight of each synapse, in the order of `from`.
    pub weights: &'a [f64],
    /// [`SynapseType`] code of each synapse, in the order of `from`.
    pub roles: &'a [u8],
    /// The last `output_count` neurons are the outputs.
    pub output_count: usize,
}

/// Why a topology or a sample could not be recorded.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RecordError {
    /// A slice does not have the length the others imply.
    Length {
        /// The slice at fault.
        which: &'static str,
        /// The length it needs.
        expected: usize,
        /// The length it has.
        found: usize,
    },
    /// A synapse's source is not a neuron.
    SourceOutOfRange {
        /// The synapse index.
        synapse: usize,
        /// The source it names.
        from: u32,
    },
    /// An aggregate's error came back to it through other aggregates. Those
    /// pass every request on, so the walk would not end.
    Cycle {
        /// A neuron on the cycle.
        neuron: usize,
    },
    /// A neuron was asked for an activation that is not a number, or a
    /// two-level squash for an infinite one.
    InvalidTarget {
        /// The neuron index.
        neuron: usize,
        /// The requested activation.
        target: f64,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length {
                which,
                expected,
                found,
            } => write!(f, "{which} has {found} entries, expected {expected}"),
            Self::SourceOutOfRange { synapse, from } => {
                write!(f, "synapse {synapse} comes from unknown neuron {from}")
            }
            Self::Cycle { neuron } => {
                write!(
                    f,
                    "aggregate neuron {neuron} passes its error back to itself"
                )
            }
            Self::InvalidTarget { neuron, target } => {
                write!(f, "neuron {neuron} was asked for activation {target}")
            }
        }
    }
}

impl std::error::Error for RecordError {}

/// What one sample recorded for one neuron.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecordedNeuron {
    /// The neuron index.
    pub neuron: usize,
    /// Its value before the squash.
    pub value: f64,
    /// The value-space error attributed to it. `None` when it was only weighed
    /// as a parent and no share reached it.
    pub error: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Synapse {
    from: usize,
    weight: f64,
    role: SynapseType,
}

#[derive(Debug, Clone, Copy)]
struct Neuron {
    squash: SquashType,
    /// Inputs and constants carry no error: they cannot change.
    fixed: bool,
    bias: f64,
    low: f64,
    high: f64,
}

/// A creature's topology, checked once and reused for every sample.
#[derive(Debug, Clone)]
pub struct RecordTopology {
    neurons: Vec<Neuron>,
    /// `inward[starts[n]..starts[n + 1]]` feeds neuron `n`.
    starts: Vec<usize>,
    inward: Vec<Synapse>,
    output_count: usize,
}

fn check_length(which: &'static str, found: usize, expected: usize) -> Result<(), RecordError> {
    if found == expected {
        Ok(())
    } else {
        Err(RecordError::Length {
            which,
            expected,
            found,
        })
    }
}

impl RecordTopology {
    /// Check and pack a creature's topology.
    pub fn new(input: &RecordTopologyInput<'_>) -> Result<Self, RecordError> {
        let count = input.neuron_types.len();
        check_length("squash_types", input.squash_types.len(), count)?;
        check_length("biases", input.biases.len(), count)?;
        check_length("range_low", input.range_low.len(), count)?;
        check_length("range_high", input.range_high.len(), count)?;
        check_length("inward_counts", input.inward_counts.len(), count)?;
        if input.output_count > count {
            return Err(RecordError::Length {
                which: "neuron_types",
                expected: input.output_count,
                found: count,
            });
        }

        let mut starts = Vec::with_capacity(count + 1);
        let mut total = 0usize;
        starts.push(total);
        for &inward in input.inward_counts {
            total = total.saturating_add(inward as usize);
            starts.push(total);
        }
        check_length("from", input.from.len(), total)?;
        check_length("weights", input.weights.len(), total)?;
        check_length("roles", input.roles.len(), total)?;

        let mut inward = Vec::with_capacity(total);
        for (synapse, &from) in input.from.iter().enumerate() {
            if from as usize >= count {
                return Err(RecordError::SourceOutOfRange { synapse, from });
            }
            inward.push(Synapse {
                from: from as usize,
                weight: input.weights[synapse],
                role: SynapseType::from(input.roles[synapse]),
            });
        }

        let neurons = (0..count)
            .map(|n| Neuron {
                squash: SquashType::from(input.squash_types[n]),
                fixed: matches!(
                    input.neuron_types[n],
                    NEURON_TYPE_INPUT | NEURON_TYPE_CONSTANT
                ),
                bias: input.biases[n],
                low: input.range_low[n],
                high: input.range_high[n],
            })
            .collect();

        Ok(Self {
            neurons,
            starts,
            inward,
            output_count: input.output_count,
        })
    }

    fn inward(&self, neuron: usize) -> &[Synapse] {
        &self.inward[self.starts[neuron]..self.starts[neuron + 1]]
    }

    /// Attribute one sample's output errors, returning each neuron the walk
    /// recorded in the order it first met it.
    ///
    /// `activations` holds every neuron's forward-pass activation and
    /// `expected` the target of each output.
    pub fn record(
        &self,
        activations: &[f32],
        expected: &[f32],
    ) -> Result<Vec<RecordedNeuron>, RecordError> {
        check_length("activations", activations.len(), self.neurons.len())?;
        check_length("expected", expected.len(), self.output_count)?;

        let mut walk = Walk {
            topology: self,
            activations,
            recorded: Vec::new(),
            slots: vec![None; self.neurons.len()],
            following: vec![false; self.neurons.len()],
            settled: vec![false; self.neurons.len()],
            pending: Vec::new(),
        };
        let first_output = self.neurons.len() - self.output_count;
        for (output, &target) in expected.iter().enumerate().rev() {
            walk.request(first_output + output, f64::from(target));
            // An explicit stack, not recursion: a creature can be thousands of
            // neurons deep and the wasm stack is small.
            while let Some(step) = walk.pending.pop() {
                match step {
                    Step::Visit { neuron, target } => walk.visit(neuron, target)?,
                    Step::Leave { neuron } => walk.following[neuron] = false,
                }
            }
        }
        Ok(walk.recorded)
    }
}

/// A parent that can take a share of a neuron's error.
#[derive(Debug, Clone, Copy)]
struct Link {
    from: usize,
    weight: f64,
    /// `weight · activation`: what the parent contributes now.
    from_value: f64,
    safe_zone: f64,
    feasibility: f64,
    /// The least and the greatest share the parent can absorb.
    min_share: f64,
    max_share: f64,
}

#[derive(Debug, Clone, Copy)]
enum Step {
    /// Ask `neuron` for activation `target`.
    Visit { neuron: usize, target: f64 },
    /// Everything the aggregate `neuron` passed on has been followed.
    Leave { neuron: usize },
}

struct Walk<'a> {
    topology: &'a RecordTopology,
    activations: &'a [f32],
    recorded: Vec<RecordedNeuron>,
    /// Each neuron's position in `recorded`.
    slots: Vec<Option<usize>>,
    /// Aggregates whose branch is being followed.
    following: Vec<bool>,
    /// Neurons another request cannot change anything below.
    settled: Vec<bool>,
    /// Steps still to take, last first.
    pending: Vec<Step>,
}

impl Walk<'_> {
    fn activation(&self, neuron: usize) -> f64 {
        f64::from(self.activations[neuron])
    }

    fn request(&mut self, neuron: usize, target: f64) {
        self.pending.push(Step::Visit { neuron, target });
    }

    fn visit(&mut self, neuron: usize, requested: f64) -> Result<(), RecordError> {
        let squash = self.topology.neurons[neuron].squash;
        if !squash.is_aggregate() {
            return self.visit_standard(neuron, requested);
        }
        if self.settled[neuron] {
            return Ok(());
        }
        if std::mem::replace(&mut self.following[neuron], true) {
            return Err(RecordError::Cycle { neuron });
        }
        self.pending.push(Step::Leave { neuron });
        match squash {
            SquashType::If => self.visit_if(neuron, requested),
            SquashType::Minimum => self.visit_extreme(neuron, requested, |a, b| a < b),
            _ => self.visit_extreme(neuron, requested, |a, b| a > b),
        }
        Ok(())
    }

    /// Record the neuron's own error, once, creating its entry if needed.
    fn keep_first_error(&mut self, neuron: usize, value: f64, error: f64) {
        match self.slots[neuron] {
            Some(slot) => {
                self.recorded[slot].value = value;
                self.recorded[slot].error = Some(error);
            }
            None => self.push(RecordedNeuron {
                neuron,
                value,
                error: Some(error),
            }),
        }
    }

    fn push(&mut self, entry: RecordedNeuron) {
        self.slots[entry.neuron] = Some(self.recorded.len());
        self.recorded.push(entry);
    }

    fn recorded(&self, neuron: usize) -> Option<&RecordedNeuron> {
        self.slots[neuron].map(|slot| &self.recorded[slot])
    }

    fn has_error(&self, neuron: usize) -> bool {
        self.recorded(neuron).is_some_and(|r| r.error.is_some())
    }

    fn visit_standard(&mut self, neuron: usize, requested: f64) -> Result<(), RecordError> {
        let topology = self.topology;
        let unit = &topology.neurons[neuron];
        let target = limit_target(neuron, unit, requested)?;
        if self.has_error(neuron) {
            return Ok(());
        }

        let inward = topology.inward(neuron);
        let known = self.recorded(neuron).map(|r| r.value);
        let value = known.filter(|v| v.is_finite()).unwrap_or_else(|| {
            inward
                .iter()
                .fold(unit.bias, |sum, s| sum + s.weight * self.activation(s.from))
        });
        let activation = self.activation(neuron);
        let error = if (target - activation).abs() > ACTIVATION_TOLERANCE {
            f64::from(apply_calculate_error(
                unit.squash,
                activation as f32,
                target as f32,
                value as f32,
            ))
        } else {
            0.0
        };
        self.keep_first_error(neuron, value, error);
        self.settled[neuron] = true;
        self.share_error(neuron, error, inward.len(), |_| true);
        Ok(())
    }

    fn visit_if(&mut self, neuron: usize, requested: f64) {
        let inward = self.topology.inward(neuron);
        let condition = inward
            .iter()
            .rev() // the order the replaced recorder summed in
            .filter(|s| s.role == SynapseType::Condition)
            .fold(0.0, |sum, s| {
                limit_value(sum + s.weight * self.activation(s.from))
            });
        let error = self.aggregate_error(neuron, requested);

        let eligible = |s: &Synapse| match s.role {
            SynapseType::Condition => false,
            SynapseType::Positive => condition > 0.0,
            SynapseType::Negative => condition <= 0.0,
            SynapseType::Standard => true,
        };
        self.settle(neuron, eligible);
        let count = inward
            .iter()
            .filter(|s| s.from != neuron && eligible(s))
            .count();
        self.share_error(neuron, error, count, eligible);
    }

    /// `MINIMUM` and `MAXIMUM`: the whole error follows the selected parent.
    fn visit_extreme(&mut self, neuron: usize, requested: f64, beats: fn(f64, f64) -> bool) {
        let error = self.aggregate_error(neuron, requested);
        let topology = self.topology;

        let limit = if beats(0.0, 1.0) {
            BRANCH_VALUE_LIMIT
        } else {
            -BRANCH_VALUE_LIMIT
        };
        let mut best: Option<(usize, f64)> = None;
        let mut best_value = limit;
        let mut best_safe_zone = 0.0;
        for s in topology.inward(neuron) {
            if !self.can_absorb(neuron, s) {
                continue;
            }
            let from_value = s.weight * self.activation(s.from);
            let safe_zone = self.safe_zone(s, error);
            if beats(from_value, best_value)
                || (from_value == best_value && safe_zone > best_safe_zone)
            {
                best = Some((s.from, s.weight));
                best_value = from_value;
                best_safe_zone = safe_zone;
            }
        }
        let activations = self.activations;
        let selectable = |s: &Synapse| s.weight * f64::from(activations[s.from]) == best_value;
        self.settle(neuron, selectable);
        if let Some((from, weight)) = best
            && best_safe_zone > PLANK
        {
            self.request(from, (best_value + error) / weight);
        }
    }

    /// An aggregate's value-space error for this request; its entry keeps the
    /// first one.
    fn aggregate_error(&mut self, neuron: usize, requested: f64) -> f64 {
        let squash = self.topology.neurons[neuron].squash;
        let activation = self.activation(neuron);
        let value = unsquash(squash, activation);
        let error = if (requested - activation).abs() > ACTIVATION_TOLERANCE {
            unsquash(squash, requested) - value
        } else {
            0.0
        };
        if !self.has_error(neuron) {
            self.keep_first_error(neuron, value, error);
        }
        error
    }

    /// Note whether every parent an aggregate can pass a request to is settled.
    /// Without this, each path into a net of aggregates walks the whole net
    /// again, and the paths multiply with depth.
    fn settle(&mut self, neuron: usize, reachable: impl Fn(&Synapse) -> bool) {
        self.settled[neuron] = self
            .topology
            .inward(neuron)
            .iter()
            .filter(|s| self.can_absorb(neuron, s) && reachable(s))
            .all(|s| self.settled[s.from]);
    }

    /// True for a link whose parent's activation can change this neuron.
    fn can_absorb(&self, neuron: usize, s: &Synapse) -> bool {
        s.from != neuron
            && s.weight != 0.0
            && !s.weight.is_nan()
            && !self.topology.neurons[s.from].fixed
    }

    /// How far the parent of `s` is from saturation, 0 (stuck) to 1 (free).
    fn safe_zone(&mut self, s: &Synapse, error: f64) -> f64 {
        let squash = self.topology.neurons[s.from].squash;
        if !has_saturation_rule(squash) {
            return 1.0;
        }
        let raw_input = self.parent_value(s.from);
        f64::from(apply_safe_zone_adjustment(
            squash,
            raw_input as f32,
            error as f32,
            s.weight as f32,
        ))
    }

    /// The parent's pre-squash value, entered in the record on first use.
    fn parent_value(&mut self, neuron: usize) -> f64 {
        if let Some(entry) = self.recorded(neuron)
            && entry.value.is_finite()
        {
            return entry.value;
        }
        let bias = self.topology.neurons[neuron].bias;
        let inward = self.topology.inward(neuron);
        let value = inward
            .iter()
            .rev() // the order the replaced recorder summed in
            .filter(|s| s.from != neuron)
            .fold(bias, |sum, s| sum + s.weight * self.activation(s.from));
        match self.slots[neuron] {
            Some(slot) => self.recorded[slot].value = value,
            None => self.push(RecordedNeuron {
                neuron,
                value,
                error: None,
            }),
        }
        value
    }

    /// Share `error` between the eligible parents and queue a visit to each
    /// one that takes some. `divisor` splits it evenly to judge each link.
    fn share_error(
        &mut self,
        neuron: usize,
        error: f64,
        divisor: usize,
        eligible: impl Fn(&Synapse) -> bool,
    ) {
        if divisor == 0 {
            return;
        }
        let topology = self.topology;
        let provisional = error / divisor as f64;
        let mut links = Vec::new();
        for s in topology.inward(neuron) {
            if !eligible(s) || !self.can_absorb(neuron, s) {
                continue;
            }
            let from_value = s.weight * self.activation(s.from);
            let safe_zone = self.safe_zone(s, provisional);
            let parent = &topology.neurons[s.from];
            let feasibility = target_feasibility(parent, (from_value + provisional) / s.weight);
            let (min_share, max_share) =
                share_bounds(parent, s.weight, from_value, safe_zone * feasibility);
            links.push(Link {
                from: s.from,
                weight: s.weight,
                from_value,
                safe_zone,
                feasibility,
                min_share,
                max_share,
            });
        }

        let shares = share_within_bounds(error, &links);
        // Last link first, so that the first is popped, and followed, first.
        for (link, share) in links.iter().zip(shares).rev() {
            if share.is_finite() && share.abs() > PLANK {
                self.request(link.from, (link.from_value + share) / link.weight);
            }
        }
    }
}

/// The closest activation the neuron can produce.
fn limit_target(neuron: usize, unit: &Neuron, target: f64) -> Result<f64, RecordError> {
    let two_level = matches!(unit.squash, SquashType::Step | SquashType::Bipolar);
    if target.is_nan() || (two_level && target.is_infinite()) {
        return Err(RecordError::InvalidTarget { neuron, target });
    }
    if two_level {
        return Ok(if target > 0.0 { unit.high } else { unit.low });
    }
    Ok(target.min(unit.high).max(unit.low))
}

fn limit_value(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(-VALUE_LIMIT, VALUE_LIMIT)
    }
}

fn unsquash(squash: SquashType, activation: f64) -> f64 {
    limit_value(f64::from(apply_unsquash(
        squash,
        activation as f32,
        f32::NAN,
    )))
}

/// The activations worth asking `parent` for, or `None` when any will do.
///
/// `ABSOLUTE`, the ReLUs and `SQUARE` cannot leave their range. The smooth ReLU
/// variants can dip below zero, but pushing them there attributes large,
/// misleading errors, so they are held at or above it.
fn target_bounds(parent: &Neuron) -> Option<(f64, f64)> {
    match parent.squash {
        SquashType::Absolute | SquashType::Relu | SquashType::Relu6 | SquashType::Square => {
            Some((parent.low, parent.high))
        }
        SquashType::Swish
        | SquashType::Selu
        | SquashType::Gelu
        | SquashType::LeakyRelu
        | SquashType::Elu => Some((parent.low.max(0.0), parent.high)),
        _ => None,
    }
}

/// Prefer links whose implied target is one worth asking for. The others stay
/// usable, since a share is clamped to its boundary rather than refused.
fn target_feasibility(parent: &Neuron, target: f64) -> f64 {
    if !target.is_finite() {
        return 0.0;
    }
    match target_bounds(parent) {
        Some((low, high)) if target < low - TARGET_EPSILON || target > high + TARGET_EPSILON => {
            UNDESIRABLE_TARGET_GATE
        }
        _ => 1.0,
    }
}

/// The least and greatest share that keep `parent` inside its target bounds.
fn share_bounds(parent: &Neuron, weight: f64, from_value: f64, gate: f64) -> (f64, f64) {
    if !weight.is_finite() || gate <= PLANK {
        return (0.0, 0.0);
    }
    match target_bounds(parent) {
        None => (f64::NEG_INFINITY, f64::INFINITY),
        Some((low, high)) => {
            let a = weight * low - from_value;
            let b = weight * high - from_value;
            (a.min(b), a.max(b))
        }
    }
}

/// Share `error` in proportion to weight² and gate, clamp each share to what
/// its parent can absorb, and pass the residue to the links with room left.
fn share_within_bounds(error: f64, links: &[Link]) -> Vec<f64> {
    let mut shares = elastic_shares(error, links.iter());
    for _ in 0..links.len() + 2 {
        let mut sum = 0.0;
        for (share, link) in shares.iter_mut().zip(links) {
            let wanted = if share.is_finite() { *share } else { 0.0 };
            *share = wanted.max(link.min_share).min(link.max_share);
            sum += *share;
        }
        let residue = error - sum;
        if !residue.is_finite() || residue.abs() <= PLANK {
            break;
        }
        let open: Vec<usize> = (0..links.len())
            .filter(|&i| {
                if residue > 0.0 {
                    shares[i] < links[i].max_share - PLANK
                } else {
                    shares[i] > links[i].min_share + PLANK
                }
            })
            .collect();
        if open.is_empty() {
            break;
        }
        let extra = elastic_shares(residue, open.iter().map(|&i| &links[i]));
        for (&i, extra) in open.iter().zip(extra) {
            shares[i] += extra;
        }
    }
    shares
}

fn elastic_shares<'a>(error: f64, links: impl Iterator<Item = &'a Link>) -> Vec<f64> {
    let (weights, gates): (Vec<f32>, Vec<f32>) = links
        .map(|l| (l.weight.abs() as f32, (l.safe_zone * l.feasibility) as f32))
        .unzip();
    // With no fallback weights, links that are all blocked share equally.
    let no_fallback = vec![0.0; weights.len()];
    apply_distribute_elastic_error_checked(
        error as f32,
        &weights,
        &gates,
        &no_fallback,
        PLANK as f32,
    )
    .expect("the three slices share one length")
    .into_iter()
    .map(f64::from)
    .collect()
}
