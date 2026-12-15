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

use crate::creature::{CreatureExport, NeuronExport, SynapseExport};
use crate::frozen_topology::{check_frozen_topology, has_frozen};
use neat_compact_f32::{Neuron, Synapse};

impl Neuron for NeuronExport {
    fn uuid(&self) -> &str {
        &self.uuid
    }
    #[allow(clippy::cast_possible_truncation)]
    fn bias(&self) -> f32 {
        self.bias as f32
    }
    fn set_bias(&mut self, value: f32) {
        self.bias = f64::from(value);
    }
}
impl Synapse for SynapseExport {
    fn source_uuid(&self) -> &str {
        &self.from_uuid
    }
    fn target_uuid(&self) -> &str {
        &self.to_uuid
    }
    #[allow(clippy::cast_possible_truncation)]
    fn weight(&self) -> f32 {
        self.weight as f32
    }
    fn set_weight(&mut self, value: f32) {
        self.weight = f64::from(value);
    }
    fn plain(from_uuid: String, to_uuid: String, weight: f32) -> Self {
        Self {
            from_uuid,
            to_uuid,
            weight: f64::from(weight),
            synapse_type: None,
            frozen: None,
        }
    }
}

/// Apply an accepted recorded constant with the legacy ordered f32 bias writes.
/// See [`neat_compact_f32::fold_recorded_constant_f32`] for the exact contract.
///
/// Honours the frozen-topology rule (Issue #964): a replay that would break
/// [`check_frozen_topology`] leaves `creature` as it was.
pub fn fold_recorded_constant_f32(creature: &mut CreatureExport, neuron_uuid: &str, constant: f64) {
    frozen_replay(creature, |creature| {
        neat_compact_f32::fold_recorded_constant_f32(
            &mut creature.neurons,
            &mut creature.synapses,
            neuron_uuid,
            constant,
        );
    });
}

/// Apply an accepted branch collapse with the legacy one-level f32 rewrite.
/// See [`neat_compact_f32::collapse_recorded_branches_f32`] for the exact contract.
///
/// Honours the frozen-topology rule (Issue #964): a replay that would break
/// [`check_frozen_topology`] leaves `creature` as it was.
pub fn collapse_recorded_branches_f32(
    creature: &mut CreatureExport,
    aggregate_uuid: &str,
    branch_uuids: &[String],
    fold_to_passthrough: bool,
) {
    frozen_replay(creature, |creature| {
        neat_compact_f32::collapse_recorded_branches_f32(
            &mut creature.neurons,
            &mut creature.synapses,
            aggregate_uuid,
            branch_uuids,
            fold_to_passthrough,
        );
    });
}

/// Apply `replay` in place, keeping it only when the frozen-topology rule still
/// holds (Issue #964). The replays answer `()`, so a refusal is the creature
/// left as it was; a creature with nothing frozen pays no clone.
fn frozen_replay(creature: &mut CreatureExport, replay: impl FnOnce(&mut CreatureExport)) {
    if !has_frozen(creature) {
        replay(creature);
        return;
    }
    let before = creature.clone();
    replay(creature);
    if check_frozen_topology(&before, creature).is_err() {
        *creature = before;
    }
}
