//! Batch folding of explicitly supplied trace values (NEAT-AI-Examples #899).
//!
//! This is the frozen `pruneConstantNeurons` operation from Examples `1d8a462`,
//! not the safe structural constant detector. Values are observations supplied
//! by the caller, and may be approximate: the caller retains responsibility for
//! scoring and accepting the candidate. All folds use the original observations,
//! even when one removed neuron feeds another. Synapse order and f64 arithmetic
//! are preserved. No extra cleanup, reconnection or constant detection runs.
//!
//! The migrated analytical path supports IDENTITY, TANH and LOGISTIC on an
//! untyped forward graph. Other squashes, role edges and recurrent edges refuse
//! the entire operation; they must not acquire guessed compensation semantics.

use crate::frozen_topology::{check_frozen_topology, has_frozen};
use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::creature::{
    CreatureExport, canonical_input_index, compile_creature, validate_creature_width,
};
use crate::network::MAX_NODE_COUNT;

/// Frozen Examples revision whose batch fold this module preserves.
pub const TRACED_CONSTANT_SOURCE_REVISION: &str = "1d8a462b1685e0f54d5b40b01c29e8c17f4e4532";

/// An observed activation to fold for one hidden neuron.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TracedConstant {
    /// UUID of the hidden neuron selected by the caller.
    pub uuid: String,
    /// Finite observed activation; never recomputed or rounded to f32 here.
    pub constant_output: f64,
}

/// Original identities for the demo's fold report, ordered by original listing.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TracedConstantRecord {
    /// Removed neuron's original UUID.
    pub uuid: String,
    /// The observation actually folded.
    pub constant_output: f64,
    /// Unique original targets, including targets removed in the same batch.
    pub bias_fold_targets: Vec<String>,
}

/// Candidate and reporting lineage from a traced batch fold.
#[derive(Debug, Clone, PartialEq)]
pub struct TracedConstantFold {
    /// Candidate with only the nominated neurons and their edges removed.
    pub creature: CreatureExport,
    /// One report per distinct nominated neuron, in original listing order.
    pub records: Vec<TracedConstantRecord>,
}

/// Why a batch was refused. No partial candidate is returned on failure.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TracedConstantError {
    /// The input cannot be compiled as a creature.
    InvalidCreature(String),
    /// A nomination is not a hidden neuron or has a non-finite observation.
    InvalidConstant(String),
    /// The graph lies outside the migrated analytical operation's contract.
    UnsupportedGraph(String),
    /// A folded bias would not be finite.
    NonFiniteFold(String),
    /// The fold would break a frozen mark the input carries (Issue #964).
    FrozenTopology(crate::frozen_topology::FrozenTopologyError),
}

impl std::fmt::Display for TracedConstantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidCreature(detail) => write!(f, "invalid creature: {detail}"),
            Self::InvalidConstant(uuid) => write!(f, "invalid traced hidden neuron: {uuid}"),
            Self::UnsupportedGraph(detail) => write!(f, "unsupported traced fold: {detail}"),
            Self::NonFiniteFold(uuid) => write!(f, "non-finite folded bias: {uuid}"),
            Self::FrozenTopology(error) => write!(f, "frozen topology: {error}"),
        }
    }
}

impl std::error::Error for TracedConstantError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(error) => Some(error),
            _ => None,
        }
    }
}

/// Fold the supplied observations as one atomic batch, preserving legacy order.
///
/// Duplicate nominations use the last supplied value, as the legacy Map did.
/// Inputs/outputs cannot be nominated. An empty batch is a validated no-op.
/// This produces a speculative candidate; observations do not establish that a
/// neuron is constant on unseen samples. Callers must score before promotion.
///
/// # Errors
/// Refuses malformed creatures, unsupported graph semantics, invalid nominations
/// and non-finite folds without modifying the original creature, and
/// [`TracedConstantError::FrozenTopology`] when the fold would break a frozen
/// mark of `creature` (Issue #964).
pub fn fold_traced_constants(
    creature: &CreatureExport,
    constants: &[TracedConstant],
) -> Result<TracedConstantFold, TracedConstantError> {
    validate_creature_width(creature)
        .map_err(|error| TracedConstantError::InvalidCreature(error.to_string()))?;
    if constants.is_empty() {
        compile_creature(creature)
            .map_err(|error| TracedConstantError::InvalidCreature(error.to_string()))?;
        return Ok(TracedConstantFold {
            creature: creature.clone(),
            records: Vec::new(),
        });
    }
    let count = creature.input.saturating_add(creature.neurons.len());
    if count > MAX_NODE_COUNT || creature.output > creature.neurons.len() {
        return Err(TracedConstantError::InvalidCreature(
            "invalid neuron counts".into(),
        ));
    }
    let mut positions = HashMap::with_capacity(creature.neurons.len());
    let mut biases = vec![0.0; count];
    let mut squashes = vec![0; count];
    for (listed, neuron) in creature.neurons.iter().enumerate() {
        let index = creature.input + listed;
        if positions.insert(neuron.uuid.as_str(), index).is_some()
            || canonical_input_index(&neuron.uuid).is_some_and(|input| input < creature.input)
        {
            return Err(TracedConstantError::InvalidCreature(
                "duplicate neuron UUID".into(),
            ));
        }
        let expected_type = if index >= count - creature.output {
            "output"
        } else {
            "hidden"
        };
        if neuron.neuron_type != expected_type {
            return Err(TracedConstantError::UnsupportedGraph(neuron.uuid.clone()));
        }
        biases[index] = neuron.bias;
        squashes[index] = match neuron.squash.as_deref() {
            None | Some("IDENTITY") => 0,
            Some("LOGISTIC") => 6,
            Some("TANH") => 7,
            _ => return Err(TracedConstantError::UnsupportedGraph(neuron.uuid.clone())),
        };
    }
    let resolve = |uuid: &str| -> Result<u32, TracedConstantError> {
        positions
            .get(uuid)
            .copied()
            .or_else(|| canonical_input_index(uuid).filter(|index| *index < creature.input))
            .map(|index| index as u32)
            .ok_or_else(|| TracedConstantError::InvalidCreature(uuid.to_owned()))
    };
    let mut from = Vec::with_capacity(creature.synapses.len());
    let mut to = Vec::with_capacity(creature.synapses.len());
    let mut weights = Vec::with_capacity(creature.synapses.len());
    for edge in &creature.synapses {
        if edge.synapse_type.is_some() {
            return Err(TracedConstantError::UnsupportedGraph(
                "typed synapse".into(),
            ));
        }
        from.push(resolve(&edge.from_uuid)?);
        to.push(resolve(&edge.to_uuid)?);
        weights.push(edge.weight);
    }
    let indices = constants
        .iter()
        .map(|constant| resolve(&constant.uuid))
        .collect::<Result<Vec<_>, _>>()?;
    let values = constants
        .iter()
        .map(|constant| constant.constant_output)
        .collect::<Vec<_>>();
    let folded = fold_indexed(
        creature.input,
        creature.output,
        &biases,
        &squashes,
        &from,
        &to,
        &weights,
        &indices,
        &values,
    )?;
    let mut candidate = creature.clone();
    candidate.neurons = folded
        .kept_neurons
        .iter()
        .filter(|&&index| index >= creature.input)
        .map(|&index| {
            let mut neuron = creature.neurons[index - creature.input].clone();
            neuron.bias = folded.biases[index];
            neuron
        })
        .collect();
    candidate.synapses = folded
        .kept_edges
        .iter()
        .map(|&index| creature.synapses[index].clone())
        .collect();
    candidate.memetic = None;
    if has_frozen(creature) {
        check_frozen_topology(creature, &candidate).map_err(TracedConstantError::FrozenTopology)?;
    }
    let records = folded
        .records
        .into_iter()
        .map(|record| TracedConstantRecord {
            uuid: creature.neurons[record.index - creature.input].uuid.clone(),
            constant_output: record.value,
            bias_fold_targets: record
                .targets
                .into_iter()
                .map(|index| creature.neurons[index - creature.input].uuid.clone())
                .collect(),
        })
        .collect();
    Ok(TracedConstantFold {
        creature: candidate,
        records,
    })
}

struct IndexedRecord {
    index: usize,
    value: f64,
    targets: Vec<usize>,
}
struct IndexedFold {
    biases: Vec<f64>,
    kept_neurons: Vec<usize>,
    kept_edges: Vec<usize>,
    remap: Vec<u32>,
    records: Vec<IndexedRecord>,
}

/// Canonical numerical operation for both UUID JSON and the in-memory ABI.
#[allow(clippy::too_many_arguments)]
fn fold_indexed(
    input: usize,
    output: usize,
    biases: &[f64],
    squashes: &[u8],
    from: &[u32],
    to: &[u32],
    weights: &[f64],
    indices: &[u32],
    values: &[f64],
) -> Result<IndexedFold, TracedConstantError> {
    // Reuse the shared width contract without allocating a UUID graph.
    let width = CreatureExport {
        input,
        output,
        neurons: Vec::new(),
        synapses: Vec::new(),
        semantic_version: None,
        forward_only: true,
        memetic: None,
    };
    validate_creature_width(&width)
        .map_err(|error| TracedConstantError::InvalidCreature(error.to_string()))?;
    let count = biases.len();
    if count > MAX_NODE_COUNT
        || input.saturating_add(output) > count
        || squashes.len() != count
        || from.len() != to.len()
        || from.len() != weights.len()
        || indices.len() != values.len()
        || from.len() > u32::MAX as usize
    {
        return Err(TracedConstantError::InvalidCreature(
            "invalid packed shape".into(),
        ));
    }
    if biases.iter().chain(weights).any(|value| !value.is_finite()) {
        return Err(TracedConstantError::InvalidCreature(
            "non-finite parameter".into(),
        ));
    }
    if squashes.iter().any(|code| !matches!(code, 0 | 6 | 7)) {
        return Err(TracedConstantError::UnsupportedGraph(
            "unsupported scalar squash".into(),
        ));
    }
    for (&source, &target) in from.iter().zip(to) {
        if target as usize >= count || (target as usize) < input || source >= target {
            return Err(TracedConstantError::UnsupportedGraph(
                "non-forward or out-of-range edge".into(),
            ));
        }
    }
    let mut observations = vec![None; count];
    for (&index, &value) in indices.iter().zip(values) {
        let index = index as usize;
        if index < input || index >= count - output || !value.is_finite() {
            return Err(TracedConstantError::InvalidConstant(index.to_string()));
        }
        observations[index] = Some(value);
    }
    let mut next_biases = biases.to_vec();
    let mut targets: Vec<Vec<usize>> = (0..count).map(|_| Vec::new()).collect();
    let mut kept_edges = Vec::with_capacity(from.len());
    for (row, ((&source, &target), &weight)) in from.iter().zip(to).zip(weights).enumerate() {
        let source = source as usize;
        let target = target as usize;
        if let Some(value) = observations[source] {
            let bias = next_biases[target] + weight * value;
            if !bias.is_finite() {
                return Err(TracedConstantError::NonFiniteFold(target.to_string()));
            }
            next_biases[target] = bias;
            targets[source].push(target);
        } else if observations[target].is_none() {
            kept_edges.push(row);
        }
    }
    let mut remap = vec![0; count];
    let mut kept_neurons = Vec::with_capacity(count);
    let mut records = Vec::new();
    for (index, value) in observations.into_iter().enumerate() {
        if let Some(value) = value {
            let mut destinations = std::mem::take(&mut targets[index]);
            destinations.sort_unstable();
            destinations.dedup();
            records.push(IndexedRecord {
                index,
                value,
                targets: destinations,
            });
        } else {
            remap[index] = kept_neurons.len() as u32;
            kept_neurons.push(index);
        }
    }
    Ok(IndexedFold {
        biases: next_biases,
        kept_neurons,
        kept_edges,
        remap,
        records,
    })
}

/// In-memory f64 transport for analytical callers that already have indices.
///
/// Indices are transient buffer positions, never public creature identities.
/// All neuron arrays include inputs first and outputs last. Squashes use the
/// canonical codes 0 (IDENTITY), 6 (LOGISTIC), 7 (TANH); roles are untyped.
///
/// The returned packet starts with kept-neuron/kept-edge/record counts, then
/// `(original neuron index, bias)` pairs, then `(original edge index, new from,
/// new to)` triples, then records `(original index, value, target count, targets...)`.
/// Targets retain original indices. All integers are exactly representable f64s.
///
/// # Errors
/// Refuses malformed buffers, unsupported graph semantics, non-finite values and
/// invalid nominations atomically. Runs the same fold as [`fold_traced_constants`].
/// It carries no creature, so there are no frozen marks to honour here: the
/// caller that maps the packet back onto a creature owns that check.
#[allow(clippy::too_many_arguments)]
pub fn fold_traced_constants_indexed(
    input: u32,
    output: u32,
    biases: &[f64],
    squashes: &[u8],
    from: &[u32],
    to: &[u32],
    weights: &[f64],
    indices: &[u32],
    values: &[f64],
) -> Result<Vec<f64>, TracedConstantError> {
    let folded = fold_indexed(
        input as usize,
        output as usize,
        biases,
        squashes,
        from,
        to,
        weights,
        indices,
        values,
    )?;
    let report_len: usize = folded
        .records
        .iter()
        .map(|record| 3 + record.targets.len())
        .sum();
    let mut packet = Vec::with_capacity(
        3 + folded.kept_neurons.len() * 2 + folded.kept_edges.len() * 3 + report_len,
    );
    packet.extend([
        folded.kept_neurons.len() as f64,
        folded.kept_edges.len() as f64,
        folded.records.len() as f64,
    ]);
    for &index in &folded.kept_neurons {
        packet.extend([index as f64, folded.biases[index]]);
    }
    for &row in &folded.kept_edges {
        packet.extend([
            row as f64,
            folded.remap[from[row] as usize] as f64,
            folded.remap[to[row] as usize] as f64,
        ]);
    }
    for record in folded.records {
        packet.extend([
            record.index as f64,
            record.value,
            record.targets.len() as f64,
        ]);
        packet.extend(record.targets.into_iter().map(|index| index as f64));
    }
    Ok(packet)
}
