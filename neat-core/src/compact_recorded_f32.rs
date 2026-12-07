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
//! [`CreatureExport`] is the shared carrier. Callers supply biases and weights
//! originating in `f32`; changed values are widened exactly back to its `f64`
//! fields. The recorded constant itself remains `f64` until each bias write.

use crate::creature::{CreatureExport, SynapseExport};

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
pub fn fold_recorded_constant_f32(creature: &mut CreatureExport, neuron_uuid: &str, constant: f64) {
    for synapse in creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == neuron_uuid)
    {
        let delta = f64::from(as_f32(synapse.weight)) * constant;
        for neuron in creature
            .neurons
            .iter_mut()
            .filter(|n| n.uuid == synapse.to_uuid)
        {
            neuron.bias = f64::from(as_f32(f64::from(as_f32(neuron.bias)) + delta));
        }
    }
    remove_incident(creature, neuron_uuid);
}

/// Apply an accepted dominated-branch proposal, optionally bypassing its aggregate.
///
/// Branch UUIDs are processed in the supplied order. A branch loses all edges to
/// the aggregate and is deleted only if no other outgoing edge remains; its
/// feeders are never recursively removed. If `fold_to_passthrough` is true, the
/// first surviving incoming edge supplies the bypass, as in Discovery's original
/// rewrite. The caller owns aggregate classification and acceptance checks.
pub fn collapse_recorded_branches_f32(
    creature: &mut CreatureExport,
    aggregate_uuid: &str,
    branch_uuids: &[String],
    fold_to_passthrough: bool,
) {
    for branch_uuid in branch_uuids {
        creature
            .synapses
            .retain(|s| !(s.from_uuid == *branch_uuid && s.to_uuid == aggregate_uuid));
        let still_consumed = creature
            .synapses
            .iter()
            .any(|s| s.from_uuid == *branch_uuid);
        if !still_consumed {
            creature.neurons.retain(|n| n.uuid != *branch_uuid);
            creature.synapses.retain(|s| s.to_uuid != *branch_uuid);
        }
    }
    if fold_to_passthrough {
        fold_passthrough(creature, aggregate_uuid);
    }
}

fn fold_passthrough(creature: &mut CreatureExport, aggregate_uuid: &str) {
    let Some((survivor_uuid, weight_in)) = creature
        .synapses
        .iter()
        .find(|s| s.to_uuid == aggregate_uuid)
        .map(|s| (s.from_uuid.clone(), as_f32(s.weight)))
    else {
        return;
    };
    let bias_agg = creature
        .neurons
        .iter()
        .find(|n| n.uuid == aggregate_uuid)
        .map_or(0.0_f32, |n| as_f32(n.bias));
    let outgoing: Vec<(String, f32)> = creature
        .synapses
        .iter()
        .filter(|s| s.from_uuid == aggregate_uuid)
        .map(|s| (s.to_uuid.clone(), as_f32(s.weight)))
        .collect();
    for (target_uuid, weight_out) in outgoing {
        if bias_agg != 0.0 {
            for neuron in creature
                .neurons
                .iter_mut()
                .filter(|n| n.uuid == target_uuid)
            {
                neuron.bias = f64::from(as_f32(neuron.bias) + bias_agg * weight_out);
            }
        }
        let folded_weight = weight_in * weight_out;
        if let Some(existing) = creature
            .synapses
            .iter_mut()
            .find(|s| s.from_uuid == survivor_uuid && s.to_uuid == target_uuid)
        {
            existing.weight = f64::from(as_f32(existing.weight) + folded_weight);
        } else {
            creature.synapses.push(SynapseExport {
                from_uuid: survivor_uuid.clone(),
                to_uuid: target_uuid,
                weight: f64::from(folded_weight),
                synapse_type: None,
            });
        }
    }
    remove_incident(creature, aggregate_uuid);
}

fn remove_incident(creature: &mut CreatureExport, neuron_uuid: &str) {
    creature.neurons.retain(|n| n.uuid != neuron_uuid);
    creature
        .synapses
        .retain(|s| s.from_uuid != neuron_uuid && s.to_uuid != neuron_uuid);
}
