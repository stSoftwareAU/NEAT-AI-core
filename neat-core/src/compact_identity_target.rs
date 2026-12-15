//! Targeted ordinary IDENTITY collapse shared by pruning and enhancement replay.
//!
//! This is the existing Ockham/Rebase candidate transform, not Safe compaction.
//! It preserves outgoing-then-incoming encounter order, sequential bias additions,
//! and merging into the first ordinary parallel edge. It neither sorts nor runs
//! cleanup. Unlike cleanup's splice planner, it does not impose a growth cap,
//! same-tick admission, f32 representability, or aggregate-role reconstruction.
//! Those differences are intentional: callers select, validate and score the
//! candidate, and retain their own cleanup and replay policies.

use crate::SquashType;
use crate::creature::{CreatureExport, SynapseExport, parse_squash_name, validate_creature_width};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use std::fmt;

/// One bypass produced by an incoming/outgoing pair, in encounter order.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityBypass {
    /// Original incoming source.
    pub from_uuid: String,
    /// Original outgoing destination.
    pub to_uuid: String,
    /// Product contributed by this pair.
    pub added_weight: f64,
    /// Weight after adding this pair to any existing edge.
    pub weight_after: f64,
    /// Whether an existing ordinary edge absorbed this pair.
    pub merged: bool,
}

/// Target-only result, before caller cleanup and acceptance.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityTargetCollapse {
    /// Candidate with the selected neuron removed; the supplied graph is unchanged.
    pub creature: CreatureExport,
    /// Destination UUID, bias before, bias after, for each outgoing edge.
    pub bias_updates: Vec<(String, f64, f64)>,
    /// One record per incoming/outgoing pair.
    pub bypasses: Vec<IdentityBypass>,
}

/// A target transform could not safely describe an ordinary affine bypass.
#[derive(Debug, Clone, PartialEq)]
pub enum IdentityTargetError {
    /// A graph/target precondition was not met.
    Invalid(String),
    /// A typed parallel edge cannot absorb an ordinary bypass.
    TypedParallel {
        /// Source of the existing edge.
        from_uuid: String,
        /// Destination of the existing edge.
        to_uuid: String,
        /// Existing edge role.
        role: String,
    },
    /// The collapse would break the frozen-topology rule against the input
    /// (Issue #964): it removes a frozen neuron, or removes or rewires a synapse
    /// touching one, or a frozen synapse.
    FrozenTopology(FrozenTopologyError),
}
impl fmt::Display for IdentityTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::TypedParallel {
                from_uuid,
                to_uuid,
                role,
            } => write!(f, "typed parallel edge {from_uuid} -> {to_uuid} ({role})"),
            Self::FrozenTopology(error) => {
                write!(f, "collapse would break the frozen topology: {error}")
            }
        }
    }
}
impl std::error::Error for IdentityTargetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(error) => Some(error),
            _ => None,
        }
    }
}

/// Remove one hidden IDENTITY target, folding its bias and bypassing its edges.
///
/// Existing output rows stay in order; new edges append in outgoing-then-incoming
/// order. Only this target and its incident edges are removed. Empty inward or
/// outward sets are permitted, as in the original producer/replay operations.
/// Memetic state is invalidated. No unrelated cleanup or score policy runs.
/// Callers must validate and score the returned candidate before accepting it;
/// this operation does not claim bit-exact floating-point activation equivalence.
///
/// # Errors
/// Refuses invalid widths, non-hidden/non-IDENTITY targets, typed incident edges,
/// aggregate or missing consumers, bypass self-loops, and typed parallel edges.
/// Also refuses, as [`IdentityTargetError::Invalid`], a bypass whose product is
/// exactly zero (including `-0.0` or underflow) and a merge that would cancel an
/// existing parallel edge to exactly zero (Issue #909, the #908 invariant).
/// Returns [`IdentityTargetError::FrozenTopology`] when the collapse would
/// remove a frozen neuron, or remove or rewire a synapse touching one, or a
/// frozen synapse (Issue #964); a frozen target is therefore always refused.
/// Refusal never mutates the supplied graph.
pub fn collapse_identity_target(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<IdentityTargetCollapse, IdentityTargetError> {
    use IdentityTargetError::Invalid;
    validate_creature_width(creature).map_err(|e| Invalid(e.to_string()))?;
    let neuron = creature
        .neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .ok_or_else(|| Invalid(format!("unknown neuron {uuid}")))?;
    if neuron.neuron_type != "hidden"
        || parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY")).ok()
            != Some(SquashType::Identity)
    {
        return Err(Invalid(format!("{uuid} is not a hidden IDENTITY neuron")));
    }
    let bias = neuron.bias;
    let incoming: Vec<_> = creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == uuid)
        .collect();
    let outgoing: Vec<_> = creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == uuid)
        .collect();
    if incoming
        .iter()
        .chain(&outgoing)
        .any(|s| s.synapse_type.is_some())
    {
        return Err(Invalid(format!("{uuid} has typed incident edges")));
    }
    for out in &outgoing {
        let target = creature
            .neurons
            .iter()
            .find(|n| n.uuid == out.to_uuid)
            .ok_or_else(|| Invalid(format!("unknown destination {}", out.to_uuid)))?;
        let squash = parse_squash_name(target.squash.as_deref().unwrap_or("IDENTITY"))
            .map_err(|e| Invalid(e.to_string()))?;
        if squash.is_aggregate() {
            return Err(Invalid(format!(
                "{} is an aggregate destination",
                out.to_uuid
            )));
        }
        if incoming.iter().any(|src| src.from_uuid == out.to_uuid) {
            return Err(Invalid(format!(
                "bypass would create a self-loop at {}",
                out.to_uuid
            )));
        }
    }
    let mut working = creature.clone();
    working.memetic = None;
    let mut bias_updates = Vec::new();
    let mut bypasses = Vec::new();
    for out in outgoing {
        let target = working
            .neurons
            .iter_mut()
            .find(|n| n.uuid == out.to_uuid)
            .expect("destination checked above");
        let before = target.bias;
        target.bias += bias * out.weight;
        bias_updates.push((out.to_uuid.clone(), before, target.bias));
        for src in &incoming {
            let added = src.weight * out.weight;
            // Issue #909: the #908 no-new-exact-zero invariant; refuse rather than write a 0 edge.
            if added == 0.0 {
                return Err(Invalid(format!(
                    "bypass would create an exact-zero edge {} -> {}",
                    src.from_uuid, out.to_uuid
                )));
            }
            let existing = working.synapses.iter_mut().find(|s| {
                s.from_uuid == src.from_uuid && s.to_uuid == out.to_uuid && s.synapse_type.is_none()
            });
            let (weight_after, merged) = if let Some(existing) = existing {
                if existing.weight + added == 0.0 {
                    return Err(Invalid(format!(
                        "bypass would cancel {} -> {} to an exact-zero weight",
                        src.from_uuid, out.to_uuid
                    )));
                }
                existing.weight += added;
                (existing.weight, true)
            } else {
                if let Some(typed) = working.synapses.iter().find(|s| {
                    s.from_uuid == src.from_uuid
                        && s.to_uuid == out.to_uuid
                        && s.synapse_type.is_some()
                }) {
                    return Err(IdentityTargetError::TypedParallel {
                        from_uuid: src.from_uuid.clone(),
                        to_uuid: out.to_uuid.clone(),
                        role: typed.synapse_type.clone().expect("typed edge"),
                    });
                }
                working.synapses.push(SynapseExport {
                    from_uuid: src.from_uuid.clone(),
                    to_uuid: out.to_uuid.clone(),
                    weight: added,
                    synapse_type: None,
                    frozen: None,
                });
                (added, false)
            };
            bypasses.push(IdentityBypass {
                from_uuid: src.from_uuid.clone(),
                to_uuid: out.to_uuid.clone(),
                added_weight: added,
                weight_after,
                merged,
            });
        }
    }
    working.neurons.retain(|n| n.uuid != uuid);
    working
        .synapses
        .retain(|s| s.from_uuid != uuid && s.to_uuid != uuid);
    check_frozen_topology(creature, &working).map_err(IdentityTargetError::FrozenTopology)?;
    Ok(IdentityTargetCollapse {
        creature: working,
        bias_updates,
        bypasses,
    })
}
