//! Structural rewrites for already-accepted Discovery proposals, preserving its
//! historical `f32` storage and arithmetic contract.
//!
//! These are the mutations previously owned by NEAT-AI-Discovery's constant
//! bias-fold and dominated MAX/MIN branch collapse. Recording, proposal
//! selection and evaluate-before-accept gates remain with Discovery. The caller
//! must have accepted the proposal before invoking either mutation.
//!
//! This contract deliberately differs from the `f64` compaction primitives:
//! every constant-fold row rounds its updated bias to `f32`; aggregate products
//! and additions are each `f32`; branch deletion is one level only; and an
//! aggregate bypass merges into the first endpoint-matching edge irrespective
//! of its role, retaining that role. Newly appended edges have no role. No
//! squash/type validation, recursive cleanup, sorting or metadata invalidation
//! is added. Existing vector order and all untouched metadata are preserved.
//!
//! This crate has no dependencies, including no JSON parser. Caller-owned
//! records implement the narrow field traits below, so sharing these mutations
//! cannot unify parser features or change the consumer's input rounding.

pub mod derivative;
pub mod squash;

/// A caller-owned neuron record. Implementations expose the historical f32
/// storage boundary while preserving every other field in place.
pub trait Neuron {
    /// Stable identity; duplicate identities retain their original behaviour.
    fn uuid(&self) -> &str;
    /// Bias at the historical storage precision.
    fn bias(&self) -> f32;
    /// Store a rounded bias without changing other fields.
    fn set_bias(&mut self, value: f32);
}

/// A caller-owned synapse record. Existing metadata is never replaced.
pub trait Synapse: Sized {
    /// Source neuron identity.
    fn source_uuid(&self) -> &str;
    /// Target neuron identity.
    fn target_uuid(&self) -> &str;
    /// Weight at the historical storage precision.
    fn weight(&self) -> f32;
    /// Store a rounded weight, preserving the existing role and metadata.
    fn set_weight(&mut self, value: f32);
    /// Construct a new edge with no role or other optional metadata.
    fn plain(source_uuid: String, target_uuid: String, weight: f32) -> Self;
}

/// Narrow at the historical storage/arithmetic boundary, including its original
/// overflow and signed-zero behaviour.
#[allow(clippy::cast_possible_truncation)]
fn as_f32(value: f64) -> f32 {
    value as f32
}

/// Apply an accepted recorded constant, then remove its neuron and incident edges.
///
/// Outgoing rows are processed in their original order. Each row computes
/// `f64(weight_f32) * constant`, updates every neuron with the target UUID, and
/// rounds each updated bias to `f32` immediately. Duplicate rows/UUIDs retain
/// their historical behaviour; missing target UUIDs receive no update.
/// Selection and acceptance of the constant are caller policy.
pub fn fold_recorded_constant_f32<N: Neuron, S: Synapse>(
    neurons: &mut Vec<N>,
    synapses: &mut Vec<S>,
    neuron_uuid: &str,
    constant: f64,
) {
    for synapse in synapses.iter().filter(|s| s.source_uuid() == neuron_uuid) {
        let delta = f64::from(synapse.weight()) * constant;
        for neuron in neurons
            .iter_mut()
            .filter(|n| n.uuid() == synapse.target_uuid())
        {
            neuron.set_bias(as_f32(f64::from(neuron.bias()) + delta));
        }
    }
    remove_incident(neurons, synapses, neuron_uuid);
}

/// Apply an accepted dominated-branch proposal, optionally bypassing its aggregate.
///
/// Branch UUIDs are processed in the supplied order. A branch loses all edges to
/// the aggregate and is deleted only if no other outgoing edge remains; its
/// feeders are never recursively removed. If `fold_to_passthrough` is true, the
/// first surviving incoming edge supplies the bypass, as in Discovery's original
/// rewrite. The caller owns aggregate classification and acceptance checks.
pub fn collapse_recorded_branches_f32<N: Neuron, S: Synapse>(
    neurons: &mut Vec<N>,
    synapses: &mut Vec<S>,
    aggregate_uuid: &str,
    branch_uuids: &[String],
    fold_to_passthrough: bool,
) {
    for branch_uuid in branch_uuids {
        synapses.retain(|s| !(s.source_uuid() == branch_uuid && s.target_uuid() == aggregate_uuid));
        let still_consumed = synapses.iter().any(|s| s.source_uuid() == branch_uuid);
        if !still_consumed {
            neurons.retain(|n| n.uuid() != branch_uuid);
            synapses.retain(|s| s.target_uuid() != branch_uuid);
        }
    }
    if fold_to_passthrough {
        fold_passthrough(neurons, synapses, aggregate_uuid);
    }
}

fn fold_passthrough<N: Neuron, S: Synapse>(
    neurons: &mut Vec<N>,
    synapses: &mut Vec<S>,
    aggregate_uuid: &str,
) {
    let Some((survivor_uuid, weight_in)) = synapses
        .iter()
        .find(|s| s.target_uuid() == aggregate_uuid)
        .map(|s| (s.source_uuid().to_owned(), s.weight()))
    else {
        return;
    };
    let bias_agg = neurons
        .iter()
        .find(|n| n.uuid() == aggregate_uuid)
        .map_or(0.0_f32, |n| n.bias());
    let outgoing: Vec<(String, f32)> = synapses
        .iter()
        .filter(|s| s.source_uuid() == aggregate_uuid)
        .map(|s| (s.target_uuid().to_owned(), s.weight()))
        .collect();
    for (target_uuid, weight_out) in outgoing {
        if bias_agg != 0.0 {
            for neuron in neurons.iter_mut().filter(|n| n.uuid() == target_uuid) {
                neuron.set_bias(neuron.bias() + bias_agg * weight_out);
            }
        }
        let folded_weight = weight_in * weight_out;
        if let Some(existing) = synapses
            .iter_mut()
            .find(|s| s.source_uuid() == survivor_uuid && s.target_uuid() == target_uuid)
        {
            existing.set_weight(existing.weight() + folded_weight);
        } else {
            synapses.push(S::plain(survivor_uuid.clone(), target_uuid, folded_weight));
        }
    }
    remove_incident(neurons, synapses, aggregate_uuid);
}

fn remove_incident<N: Neuron, S: Synapse>(
    neurons: &mut Vec<N>,
    synapses: &mut Vec<S>,
    neuron_uuid: &str,
) {
    neurons.retain(|n| n.uuid() != neuron_uuid);
    synapses.retain(|s| s.source_uuid() != neuron_uuid && s.target_uuid() != neuron_uuid);
}
