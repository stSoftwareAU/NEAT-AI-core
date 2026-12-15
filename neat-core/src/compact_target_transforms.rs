//! Target-only candidate rewrites formerly owned by Ockham and Rebase.
//!
//! These preserve the producer/replay arithmetic and encounter order. They do
//! not run pruning, reconnection, sorting, cleanup, statistics or acceptance.
//! In particular, a supplied mean or affine relation remains an approximation
//! selected by the caller; no activation equivalence is inferred here.
use crate::creature::{CreatureExport, SynapseExport, parse_squash_name};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology, has_frozen};
use std::fmt;

/// A target rewrite could not satisfy its existing admission contract.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TargetTransformError {
    /// The request failed one of the transform's admission rules.
    Refused(String),
    /// The rewrite would break a frozen mark the input carries (Issue #964).
    FrozenTopology(FrozenTopologyError),
}
impl fmt::Display for TargetTransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(message) => f.write_str(message),
            Self::FrozenTopology(error) => write!(f, "frozen topology: {error}"),
        }
    }
}
impl std::error::Error for TargetTransformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused(_) => None,
            Self::FrozenTopology(error) => Some(error),
        }
    }
}
fn refusal(message: impl Into<String>) -> TargetTransformError {
    TargetTransformError::Refused(message.into())
}
/// Refuse `after` when it breaks a frozen mark `before` carries.
fn frozen_guard(
    before: &CreatureExport,
    after: &CreatureExport,
) -> Result<(), TargetTransformError> {
    if has_frozen(before) {
        check_frozen_topology(before, after).map_err(TargetTransformError::FrozenTopology)?;
    }
    Ok(())
}

/// One survivor edge written or merged, in removed-edge encounter order.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineAbsorption {
    /// Original destination.
    pub to_uuid: String,
    /// Original weight of the removed source's edge.
    pub removed_weight: f64,
    /// Original weight multiplied by the supplied scale, in that order.
    pub added_weight: f64,
    /// Survivor edge weight after this addition.
    pub weight_after: f64,
    /// Whether the first ordinary parallel edge absorbed the contribution.
    pub merged: bool,
}

/// Target-only affine merge, before caller cleanup and scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineTargetMerge {
    /// Candidate graph; the supplied graph is never modified.
    pub creature: CreatureExport,
    /// Destination, previous bias, new bias in application order.
    pub bias_updates: Vec<(String, f64, f64)>,
    /// Survivor-edge changes in application order.
    pub absorbed: Vec<AffineAbsorption>,
}

/// Replace `removed` by the supplied relation `scale * survivor + offset`.
///
/// Each removed outward edge contributes `offset * weight` to its target bias
/// only when offset is nonzero (including the legacy negative-zero skip), then
/// `weight * scale` to the first ordinary survivor edge or a newly appended
/// edge. Source squashes and inward roles are not admission criteria. Unrelated
/// structure and survivor order remain intact; memetic is cleared.
///
/// # Errors
/// Refuses non-finite relations, identical/missing/non-hidden
/// partners, no outgoing rows, typed outward/parallel rows, aggregate consumers,
/// and a survivor that would not precede the destination. No partial edit escapes.
pub fn merge_affine_target(
    creature: &CreatureExport,
    survivor: &str,
    removed: &str,
    scale: f64,
    offset: f64,
) -> Result<AffineTargetMerge, TargetTransformError> {
    if !scale.is_finite() || !offset.is_finite() {
        return Err(refusal("non-finite affine relation"));
    }
    if survivor == removed {
        return Err(refusal(format!("same merge partner {survivor}")));
    }
    let survivor_index = hidden_index(creature, survivor)?;
    hidden_index(creature, removed)?;
    let outgoing: Vec<_> = creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == removed)
        .collect();
    if outgoing.is_empty() {
        return Err(refusal(format!("{removed} has no outgoing edges")));
    }
    for edge in &outgoing {
        ordinary(edge)?;
        if edge.to_uuid == survivor {
            return Err(refusal(format!("merge would self-connect {survivor}")));
        }
        let target_index = creature
            .neurons
            .iter()
            .position(|n| n.uuid == edge.to_uuid)
            .ok_or_else(|| refusal(format!("unknown target {}", edge.to_uuid)))?;
        let target = &creature.neurons[target_index];
        // Ockham's existing guard rejects known aggregates, not an unknown
        // squash that its later cleanup/validation may repair or refuse.
        if parse_squash_name(target.squash.as_deref().unwrap_or("IDENTITY"))
            .is_ok_and(|s| s.is_aggregate())
        {
            return Err(refusal(format!("aggregate target {}", target.uuid)));
        }
        if survivor_index >= target_index {
            return Err(refusal(format!(
                "{survivor} does not precede {}",
                edge.to_uuid
            )));
        }
        // Unlike IDENTITY collapse, affine merge rejects ANY typed parallel
        // row, even if an ordinary row also exists for that same pair.
        if let Some(typed) = creature.synapses.iter().find(|s| {
            s.from_uuid == survivor && s.to_uuid == edge.to_uuid && s.synapse_type.is_some()
        }) {
            ordinary(typed)?;
        }
    }
    let mut working = candidate(creature);
    let mut bias_updates = Vec::new();
    let mut absorbed = Vec::new();
    for edge in outgoing {
        if offset != 0.0 {
            let (before, after) = fold_bias(&mut working, &edge.to_uuid, offset, edge.weight)?;
            bias_updates.push((edge.to_uuid.clone(), before, after));
        }
        let added = edge.weight * scale;
        let existing = working.synapses.iter_mut().find(|s| {
            s.from_uuid == survivor && s.to_uuid == edge.to_uuid && s.synapse_type.is_none()
        });
        let (weight_after, merged) = if let Some(existing) = existing {
            existing.weight += added;
            (existing.weight, true)
        } else {
            working.synapses.push(SynapseExport {
                from_uuid: survivor.into(),
                to_uuid: edge.to_uuid.clone(),
                weight: added,
                synapse_type: None,
                frozen: None,
            });
            (added, false)
        };
        absorbed.push(AffineAbsorption {
            to_uuid: edge.to_uuid.clone(),
            removed_weight: edge.weight,
            added_weight: added,
            weight_after,
            merged,
        });
    }
    remove_target(&mut working, removed);
    frozen_guard(creature, &working)?;
    Ok(AffineTargetMerge {
        creature: working,
        bias_updates,
        absorbed,
    })
}

/// Replace one hidden source by a constant emitting the supplied finite value.
///
/// Preserves its UUID/id and outgoing rows (including roles), removes inward
/// rows and its squash, and inserts it after the existing leading constants.
/// Other neuron/edge order and metadata stay intact; memetic is cleared.
/// The source may have any squash, including one the replacement retires.
///
/// # Errors
/// Refuses a non-finite value, a missing/non-hidden target, or
/// a source with no outgoing rows, or a result that breaks a frozen mark of
/// `creature` ([`TargetTransformError::FrozenTopology`], Issue #964). No cleanup
/// or whole-graph validation runs.
pub fn substitute_constant_target(
    creature: &CreatureExport,
    uuid: &str,
    value: f64,
) -> Result<CreatureExport, TargetTransformError> {
    if !value.is_finite() {
        return Err(refusal("non-finite constant value"));
    }
    let index = hidden_index(creature, uuid)?;
    if !creature.synapses.iter().any(|s| s.from_uuid == uuid) {
        return Err(refusal(format!("{uuid} has no outgoing edges")));
    }
    let mut working = candidate(creature);
    let mut constant = working.neurons.remove(index);
    constant.neuron_type = "constant".into();
    constant.squash = None;
    constant.bias = value;
    working.synapses.retain(|s| s.to_uuid != uuid);
    let slot = working
        .neurons
        .iter()
        .position(|n| n.neuron_type != "constant")
        .unwrap_or(working.neurons.len());
    working.neurons.insert(slot, constant);
    frozen_guard(creature, &working)?;
    Ok(working)
}

/// Remove a hidden source after folding each original outward `mean * weight`.
///
/// Bias additions follow edge encounter order, including repeated destinations
/// and zero-valued terms. Ordinary self-loops and empty outward sets retain the
/// replay's existing admission. Only the selected neuron/incident rows go;
/// unrelated structure and metadata survive, while memetic is cleared.
///
/// # Errors
/// Refuses a non-finite mean, a missing/non-hidden/aggregate
/// source, typed incident edges, missing/unknown/aggregate consumers, and a
/// result that breaks a frozen mark of `creature`
/// ([`TargetTransformError::FrozenTopology`], Issue #964).
pub fn ablate_mean_target(
    creature: &CreatureExport,
    uuid: &str,
    mean: f64,
) -> Result<CreatureExport, TargetTransformError> {
    if !mean.is_finite() {
        return Err(refusal("non-finite mean"));
    }
    let index = hidden_index(creature, uuid)?;
    non_aggregate(&creature.neurons[index])?;
    let outgoing: Vec<_> = creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid)
        .collect();
    for edge in &outgoing {
        ordinary(edge)?;
        let downstream = creature
            .neurons
            .iter()
            .find(|n| n.uuid == edge.to_uuid)
            .ok_or_else(|| refusal(format!("unknown target {}", edge.to_uuid)))?;
        non_aggregate(downstream)?;
    }
    for edge in creature.synapses.iter().filter(|s| s.to_uuid == uuid) {
        ordinary(edge)?;
    }
    let mut working = candidate(creature);
    for edge in outgoing {
        fold_bias(&mut working, &edge.to_uuid, mean, edge.weight)?;
    }
    remove_target(&mut working, uuid);
    frozen_guard(creature, &working)?;
    Ok(working)
}

fn candidate(creature: &CreatureExport) -> CreatureExport {
    let mut result = creature.clone();
    result.memetic = None;
    result
}
fn hidden_index(creature: &CreatureExport, uuid: &str) -> Result<usize, TargetTransformError> {
    let index = creature
        .neurons
        .iter()
        .position(|n| n.uuid == uuid)
        .ok_or_else(|| refusal(format!("unknown neuron {uuid}")))?;
    if creature.neurons[index].neuron_type != "hidden" {
        return Err(refusal(format!("{uuid} is not hidden")));
    }
    Ok(index)
}
fn ordinary(edge: &SynapseExport) -> Result<(), TargetTransformError> {
    if let Some(role) = &edge.synapse_type {
        return Err(refusal(format!(
            "typed edge {} -> {} ({role})",
            edge.from_uuid, edge.to_uuid
        )));
    }
    Ok(())
}
fn non_aggregate(neuron: &crate::creature::NeuronExport) -> Result<(), TargetTransformError> {
    let squash = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
        .map_err(|e| refusal(e.to_string()))?;
    if squash.is_aggregate() {
        return Err(refusal(format!("aggregate neuron {}", neuron.uuid)));
    }
    Ok(())
}
fn fold_bias(
    creature: &mut CreatureExport,
    target: &str,
    value: f64,
    weight: f64,
) -> Result<(f64, f64), TargetTransformError> {
    let neuron = creature
        .neurons
        .iter_mut()
        .find(|n| n.uuid == target)
        .ok_or_else(|| refusal(format!("unknown target {target}")))?;
    let before = neuron.bias;
    neuron.bias += value * weight;
    Ok((before, neuron.bias))
}
fn remove_target(creature: &mut CreatureExport, uuid: &str) {
    creature.neurons.retain(|n| n.uuid != uuid);
    creature
        .synapses
        .retain(|s| s.from_uuid != uuid && s.to_uuid != uuid);
}
