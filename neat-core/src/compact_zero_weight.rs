//! Exact zero-weight synapse pruning (Issue #777).
//!
//! Ports NEAT-AI `pruneZeroWeightSynapses`
//! (`src/compact/SynapsePruning.ts`) into this crate. A synapse whose weight
//! is exactly `0` (including `-0`) does not change a summed forward pass, so
//! dropping it is an algebraic no-op there. It does change an aggregate that
//! counts its terms: `MINIMUM` and `MAXIMUM` take the extreme over a zero term,
//! `MEAN` divides by the inward edge count, and `HYPOTv2` adds the bias into
//! every term. A zero synapse into one of those is kept (Issue #823). The other
//! guards below are the existing TypeScript ones; this pass does not invent a
//! threshold or a new removal.
//!
//! Dead neurons that removal strands are **not** deleted here.
//! [`crate::prune_cleanup::cleanup_creature`] already removes every non-output
//! neuron with no outward edge, to a fixed point, and is the only rewrite
//! owner for that cascade. Callers that want the compact pipeline's next step
//! hand this function's creature to cleanup. A second dead-subgraph walk would
//! duplicate that algorithm.
//!
//! What this pass does not own:
//!
//! - synapse **tags** — [`crate::creature::CreatureExport`] does not carry
//!   them, so tag merging stays on the TypeScript adapter;
//! - wholesale memetic deletion — a removed edge's memetic row is pruned with
//!   [`CreatureExport::prune_memetic`], and the record itself stays, matching
//!   the rest of this crate rather than TypeScript's `delete memetic`.

use std::collections::{HashMap, HashSet};

use crate::compact_constant_fold::{is_forward_edge, listing_positions};
use crate::creature::{CreatureExport, parse_squash_name};
use crate::squash::SquashType;

/// Result of [`prune_zero_weight_synapses`].
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroWeightPrune {
    /// The creature after the pass. Equal to the input when nothing was removed.
    pub creature: CreatureExport,
    /// Untyped exact-zero synapses removed.
    ///
    /// Does not count a zero edge that a guard kept, and does not count
    /// non-finite weights.
    pub removed_zero_synapses: usize,
    /// Non-finite weights dropped.
    ///
    /// This is the repair branch already inside TypeScript
    /// `pruneZeroWeightSynapses` (`Number.isFinite` fails, the row goes),
    /// including typed rows and the last inbound edge of an output. It is not
    /// an algebraic rewrite: a non-finite weight was never a defined forward
    /// pass.
    pub repaired_non_finite: usize,
}

impl ZeroWeightPrune {
    /// `true` when either the exact-zero rule or the non-finite repair removed
    /// a synapse.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.removed_zero_synapses > 0 || self.repaired_non_finite > 0
    }
}

/// Drop exact-zero synapses, keeping the TypeScript guards.
///
/// A synapse is removed only when its weight is finite and exactly zero, it
/// has no role (`type`), and its target is not an `IF` neuron or an aggregate
/// whose result depends on a zero term (`MINIMUM`, `MAXIMUM`, `MEAN`,
/// `HYPOTv2`; Issue #823). Further guards keep a row that would otherwise
/// qualify:
///
/// - a zero edge into one of those aggregates stays, because the forward pass
///   counts the term. `HYPOT` and every point-wise squash still drop it;
/// - any role (`condition`, `positive`, `negative`, or any other non-empty
///   `type`) stays, because dropping it changes an `IF` or strips a role the
///   load-side repair would reinvent;
/// - the first exact-zero untyped inbound of an output stays when that output
///   would otherwise have no inbound left. Outputs are part of the declared
///   width and must keep a structural inbound, matching `Creature.fix()`;
/// - the same holds for a neuron read through a back edge, an outward edge into
///   a target listed at or before it (Issue #815). Cleanup refuses to fold such
///   a neuron into a constant, so it needs an inbound edge to stay valid, and
///   dropping its last one would only have cleanup add it back. This departs
///   from the frozen TypeScript, which ignores listing order.
///
/// Non-finite weights are removed unconditionally, before those guards. An
/// empty `type` is untyped, matching JavaScript's falsy check.
///
/// The pass is idempotent. It does not reorder surviving synapses, rewrite
/// weights, or remove neurons. On a no-op the returned creature compares equal
/// to the input, memetic record included.
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, prune_zero_weight_synapses};
///
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![NeuronExport {
///         id: None,
///         neuron_type: "output".to_string(),
///         uuid: "output-0".to_string(),
///         bias: 0.0,
///         squash: Some("IDENTITY".to_string()),
///     }],
///     synapses: vec![
///         SynapseExport {
///             from_uuid: "input-0".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 1.0,
///             synapse_type: None,
///         },
///         SynapseExport {
///             from_uuid: "input-0".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 0.0,
///             synapse_type: None,
///         },
///     ],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let pruned = prune_zero_weight_synapses(&creature);
/// assert_eq!(pruned.removed_zero_synapses, 1);
/// assert_eq!(pruned.creature.synapses.len(), 1);
/// assert_eq!(pruned.creature.synapses[0].weight, 1.0);
/// ```
#[must_use]
pub fn prune_zero_weight_synapses(creature: &CreatureExport) -> ZeroWeightPrune {
    let zero_term_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| {
            parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY"))
                .is_ok_and(a_zero_term_counts)
        })
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    // Neurons that keep a structural inbound: outputs, and any neuron read through a
    // back edge (Issue #815), which cleanup would otherwise have to feed again.
    let position = listing_positions(creature);
    // Index the same late-read predicate once instead of rescanning every edge
    // for each neuron. Unknown destinations remain late reads, as before.
    let read_late: HashSet<&str> = creature
        .synapses
        .iter()
        .filter(|synapse| !is_forward_edge(&position, synapse))
        .map(|synapse| synapse.from_uuid.as_str())
        .collect();
    let keeps_inbound: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "output" || read_late.contains(neuron.uuid.as_str()))
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    let mut kept_inbound: HashMap<&str, usize> = HashMap::new();
    for synapse in &creature.synapses {
        if !synapse.weight.is_finite() {
            continue;
        }
        if always_keep(synapse, &zero_term_targets) {
            *kept_inbound.entry(synapse.to_uuid.as_str()).or_insert(0) += 1;
        }
    }

    let mut preserved_output_zero: HashSet<&str> = HashSet::new();
    let mut kept = Vec::with_capacity(creature.synapses.len());
    let mut removed_zero_synapses = 0usize;
    let mut repaired_non_finite = 0usize;

    for synapse in &creature.synapses {
        if !synapse.weight.is_finite() {
            repaired_non_finite += 1;
            continue;
        }
        if always_keep(synapse, &zero_term_targets) {
            kept.push(synapse.clone());
            continue;
        }
        // Finite, exactly zero, untyped, and not aimed at a neuron where a zero term counts.
        if keeps_inbound.contains(synapse.to_uuid.as_str()) {
            let inbound = kept_inbound
                .get(synapse.to_uuid.as_str())
                .copied()
                .unwrap_or(0);
            if inbound == 0 && preserved_output_zero.insert(synapse.to_uuid.as_str()) {
                kept.push(synapse.clone());
                continue;
            }
        }
        removed_zero_synapses += 1;
    }

    if removed_zero_synapses == 0 && repaired_non_finite == 0 {
        return ZeroWeightPrune {
            creature: creature.clone(),
            removed_zero_synapses,
            repaired_non_finite,
        };
    }

    let mut pruned = creature.clone();
    pruned.synapses = kept;
    pruned.prune_memetic();
    ZeroWeightPrune {
        creature: pruned,
        removed_zero_synapses,
        repaired_non_finite,
    }
}

/// TypeScript `shouldAlwaysKeep`: non-zero, typed, or targeting an `IF`, plus
/// targeting a `MINIMUM`, `MAXIMUM`, `MEAN` or `HYPOTv2` neuron.
///
/// The aggregates are a departure from TypeScript, which only guards `IF`
/// (Issue #823).
///
/// The caller has already excluded non-finite weights. `-0` compares equal to
/// `0`, so it is not kept here.
fn always_keep(
    synapse: &crate::creature::SynapseExport,
    zero_term_targets: &HashSet<&str>,
) -> bool {
    if synapse.weight != 0.0 {
        return true;
    }
    if is_typed(synapse) {
        return true;
    }
    zero_term_targets.contains(synapse.to_uuid.as_str())
}

/// JavaScript treats `""` as untyped (`if (s.type)` is false). Any other
/// `type` string is a role and must stay.
fn is_typed(synapse: &crate::creature::SynapseExport) -> bool {
    matches!(synapse.synapse_type.as_deref(), Some(role) if !role.is_empty())
}

/// Whether a zero-weight term changes this squash's result, so its synapse stays.
///
/// - `If` reads the edge's role, so the row is structural.
/// - `Minimum` and `Maximum` take the extreme over every term, and a `0` term
///   can be that extreme.
/// - `Mean` divides by the inward edge count, so a zero term moves the mean
///   towards zero.
/// - `HypotenuseV2` is `sqrt(sum((bias + w * a)^2))`, so each synapse adds
///   `bias^2` even at weight zero.
///
/// `Hypotenuse` is `sqrt(sum((w * a)^2)) + bias`, where a zero term adds nothing,
/// and point-wise squashes see only the weighted sum, so neither is listed.
#[allow(deprecated)] // #832: the zero-term rule names the deprecated HypotenuseV2 variant
fn a_zero_term_counts(squash: SquashType) -> bool {
    matches!(
        squash,
        SquashType::If
            | SquashType::Minimum
            | SquashType::Maximum
            | SquashType::Mean
            | SquashType::HypotenuseV2
    )
}
