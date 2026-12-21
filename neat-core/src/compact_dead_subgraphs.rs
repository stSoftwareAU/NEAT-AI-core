//! Frozen TypeScript `pruneDeadSubgraphs` parity: remove only neurons with no
//! directed path to an output, including disconnected recurrent islands.
//!
//! Reachability owns the traversal. This pass only maps wire UUIDs to its
//! indices and removes the proven-dead rows. Bias-driven live neurons and all
//! declared outputs survive. It does not change the narrower public cleanup
//! contract, which removes neurons with no outward edges.

use std::collections::{HashMap, HashSet};

use crate::creature::{CreatureExport, canonical_input_index};
use crate::creature_validate::{ValidateOptions, creature_validate};
use crate::if_graft::validate_creature_topology;
use crate::prune_cleanup::{CleanupError, admit_frozen};
use crate::reachability::{ReachabilityClass, reachability_diagnostics};

/// Remove hidden/constant neurons which cannot influence any output.
///
/// # Errors
/// Refuses a malformed topology before allocating the indexed graph. The
/// returned creature preserves neuron ordering, synapse ordering and live
/// parameters; only dead rows and their stale memetic references are removed.
///
/// Refuses with [`CleanupError::FrozenTopology`] when the removal would break
/// the frozen-topology rule (Issue #964): a frozen neuron, a frozen synapse or
/// a synapse touching a frozen neuron in a dead subgraph. Compaction calls
/// the crate-private validated form instead, and narrows rather than refuses.
pub fn prune_dead_subgraphs(creature: &CreatureExport) -> Result<CreatureExport, CleanupError> {
    validate_creature_topology(creature).map_err(CleanupError::MalformedResult)?;
    creature_validate(creature, &ValidateOptions::default()).map_err(CleanupError::Invalid)?;
    let pruned = prune_dead_subgraphs_validated(creature);
    admit_frozen(creature, None, &pruned)?;
    Ok(pruned)
}

/// Called only after both topology and creature validation have succeeded.
/// The cleanup pipeline already establishes those invariants; avoid repeating
/// its full validation and duplicate-edge sort at each compaction boundary.
pub(crate) fn prune_dead_subgraphs_validated(creature: &CreatureExport) -> CreatureExport {
    prune_dead_subgraphs_validated_owned(creature.clone())
}

/// The cleanup engine already owns its result; consume it without copying its record.
pub(crate) fn prune_dead_subgraphs_validated_owned(mut creature: CreatureExport) -> CreatureExport {
    let positions: HashMap<&str, u32> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(index, neuron)| (neuron.uuid.as_str(), (creature.input + index) as u32))
        .collect();
    let index_of = |uuid: &str| -> u32 {
        canonical_input_index(uuid)
            .map(|i| i as u32)
            .unwrap_or_else(|| positions[uuid])
    };
    let from: Vec<_> = creature
        .synapses
        .iter()
        .map(|s| index_of(&s.from_uuid))
        .collect();
    let to: Vec<_> = creature
        .synapses
        .iter()
        .map(|s| index_of(&s.to_uuid))
        .collect();
    // The topology gate established all widths, endpoint bounds and output
    // ordering. Both arrays above are built from exactly the same edge list.
    let reachability = reachability_diagnostics(
        &from,
        &to,
        creature.input + creature.neurons.len(),
        creature.input,
        creature.output,
    )
    .expect("validated creature has valid reachability indices");
    let dead: HashSet<&str> = creature
        .neurons
        .iter()
        .enumerate()
        .filter(|(index, neuron)| {
            matches!(neuron.neuron_type.as_str(), "hidden" | "constant")
                && matches!(
                    reachability.class_of(creature.input + index),
                    Some(ReachabilityClass::DeadEnd | ReachabilityClass::Isolated)
                )
        })
        .map(|(_, neuron)| neuron.uuid.as_str())
        .collect();
    if !dead.is_empty() {
        let dead: HashSet<String> = dead.into_iter().map(str::to_owned).collect();
        creature.neurons.retain(|n| !dead.contains(n.uuid.as_str()));
        creature
            .synapses
            .retain(|s| !dead.contains(s.from_uuid.as_str()) && !dead.contains(s.to_uuid.as_str()));
        creature.prune_memetic();
    }
    creature
}
