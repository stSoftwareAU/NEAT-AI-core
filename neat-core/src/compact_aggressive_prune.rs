//! Aggressive, speculative low-weight synapse pruning (Issue #778).
//!
//! Ports NEAT-AI `aggressivePrune` (`src/compact/AggressivePrune.ts`) into this
//! crate. Unlike [`crate::compact_zero_weight`], this pass is **approximate**:
//! removing a small but non-zero weight changes the forward pass, and it does so
//! even into aggregate consumers (`MAXIMUM`, `MINIMUM`) that
//! the exact pass must never touch. The result is a *candidate*, not a
//! behaviour-preserving rewrite.
//!
//! The judgement is structural and dataset-free: a synapse is a candidate when
//! `|weight| < threshold`. No error is measured here. Whether the candidate is
//! kept, by scoring it against the safe variant, stays with the caller; this
//! pass does no scoring.
//!
//! A synapse is never a candidate when it is frozen, its weight is not finite,
//! or its weight is exactly zero (either sign). Exact zeros belong to the exact
//! passes (Issues #893 and #908), so this speculative pass never duplicates
//! them; a zero edge is a real inbound that stays, so it counts towards the
//! output and `IF`-role guards below. It is also pinned when it carries a role (`type`, including an empty
//! string, which TypeScript tests with `!== undefined`) into a target that is
//! not an `IF` neuron, or when it is untyped or carries an unrecognised role
//! into an `IF` neuron. Since Issue #895 a synapse into an `IF` neuron whose
//! role is `condition`, `positive` or `negative` **is** a candidate under the
//! same `|weight| < threshold` rule, but each `IF` neuron keeps at least one
//! inbound synapse of each such role: when every inbound edge of a role would
//! otherwise go, the first tiny one in order survives. The `IF` activation sums
//! each role's inputs, so dropping one of several same-role edges is
//! approximate, whereas dropping the last would break the role contract.
//! Every output likewise keeps at least one inbound synapse: when an output
//! would otherwise have none, the first tiny inbound edge in order survives.
//!
//! Neurons are never removed. Hidden neurons stranded by the pruning are left to
//! [`crate::prune_cleanup::cleanup_creature`], the only rewrite owner for that
//! cascade. Weights are never rewritten.
//!
//! What this pass does not own, or does differently:
//!
//! - **frozen** flags — [`crate::creature::SynapseExport`] has no such field, so
//!   the caller names the frozen synapses by index into `creature.synapses`;
//! - synapse **tags** — [`crate::creature::CreatureExport`] does not carry them,
//!   so tag merging stays on the TypeScript adapter;
//! - wholesale memetic deletion — a removed edge's memetic row is pruned with
//!   [`CreatureExport::prune_memetic`], and the record itself stays, matching
//!   the rest of this crate rather than TypeScript's `delete memetic`;
//! - a `NaN` threshold — TypeScript would then fail every `abs(w) >= NaN` test
//!   and prune every finite unpinned edge, so it is refused here with
//!   [`AggressivePruneError::NanThreshold`];
//! - role-typed `IF` edges — TypeScript pins every typed edge and every edge
//!   into an `IF`; here `condition` / `positive` / `negative` edges into an
//!   `IF` are candidates, each role keeping one inbound edge (Issue #895);
//! - exact zeros — TypeScript removes a `±0.0` weight as `abs(w) < threshold`;
//!   here it is pinned, because the exact passes own it (Issues #893, #908).

use std::collections::{HashMap, HashSet};

use crate::creature::{CreatureExport, SynapseExport, parse_synapse_type};
use crate::synapse_type::SynapseType;

/// Default structural threshold below which a weight is judged low-impact.
///
/// Matches TypeScript `AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD`.
pub const AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD: f64 = 1e-3;

/// Result of [`aggressive_prune`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggressivePrune {
    /// The creature after the pass. Equal to the input when nothing was removed.
    pub creature: CreatureExport,
    /// Number of synapses removed.
    pub removed_synapses: usize,
}

impl AggressivePrune {
    /// `true` when at least one synapse was removed.
    #[must_use]
    pub fn changed(&self) -> bool {
        self.removed_synapses > 0
    }
}

/// Why [`aggressive_prune`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AggressivePruneError {
    /// The weight threshold was `NaN`, which would prune every finite unpinned
    /// synapse rather than the low-impact ones.
    NanThreshold,
    /// A frozen index named a synapse the creature does not have.
    FrozenIndexOutOfRange {
        /// The offending index.
        index: usize,
        /// How many synapses the creature has.
        synapses: usize,
    },
}

impl std::fmt::Display for AggressivePruneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AggressivePruneError::NanThreshold => {
                write!(f, "Aggressive prune weight threshold is NaN")
            }
            AggressivePruneError::FrozenIndexOutOfRange { index, synapses } => write!(
                f,
                "Frozen synapse index {index} is out of range for {synapses} synapses"
            ),
        }
    }
}

impl std::error::Error for AggressivePruneError {}

/// Speculatively drop low-impact synapses, keeping the TypeScript guards.
///
/// `frozen_synapses` holds indices into `creature.synapses` of synapses the
/// caller knows are frozen; duplicates are fine. An index at or past the
/// synapse count is [`AggressivePruneError::FrozenIndexOutOfRange`].
///
/// A synapse is pinned (never removed) when it is frozen, when its weight is
/// exactly `0.0` or `-0.0` (the exact passes own those; a pinned zero counts as
/// a kept inbound), or when it carries a role into a non-`IF` target, or when it is untyped (or has an unrecognised
/// or empty role) into an `IF` target. A synapse into an `IF` neuron with role
/// `condition`, `positive` or `negative` is a candidate (Issue #895). Of the
/// candidates, a finite weight with `|weight| < weight_threshold` is removed,
/// except that the first such edge stays when it would otherwise leave an `IF`
/// neuron with no inbound edge of that role, or an output with no inbound
/// edge at all.
/// Thresholds other than `NaN` (negative, zero, infinite) follow the plain
/// comparisons.
///
/// The surviving synapses keep their order. On a no-op the returned creature
/// compares equal to the input, memetic record included. The input is never
/// modified.
///
/// # Errors
///
/// [`AggressivePruneError::NanThreshold`] for a `NaN` threshold and
/// [`AggressivePruneError::FrozenIndexOutOfRange`] for a bad frozen index.
///
/// # Examples
///
/// ```
/// use neat_core::{
///     AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, CreatureExport, NeuronExport, SynapseExport,
///     aggressive_prune,
/// };
///
/// let creature = CreatureExport {
///     input: 2,
///     output: 1,
///     neurons: vec![NeuronExport {
///         id: None,
///         neuron_type: "output".to_string(),
///         uuid: "output-0".to_string(),
///         bias: 0.0,
///         squash: Some("IDENTITY".to_string()),
///         tags: None,
///         frozen: None,
///     }],
///     synapses: vec![
///         SynapseExport {
///             from_uuid: "input-0".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 1.0,
///             synapse_type: None,
///             frozen: None,
///         },
///         SynapseExport {
///             from_uuid: "input-1".to_string(),
///             to_uuid: "output-0".to_string(),
///             weight: 1e-6,
///             synapse_type: None,
///             frozen: None,
///         },
///     ],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let pruned = aggressive_prune(&creature, AGGRESSIVE_PRUNE_WEIGHT_THRESHOLD, &[]).unwrap();
/// assert_eq!(pruned.removed_synapses, 1);
/// assert_eq!(pruned.creature.synapses.len(), 1);
/// assert_eq!(pruned.creature.synapses[0].weight, 1.0);
/// ```
///
/// Called directly, this honours the frozen-topology rule (Issue #964): a
/// synapse marked `frozen`, or touching a `frozen` neuron, is pinned as if its
/// index were in `frozen_synapses`.
pub fn aggressive_prune(
    creature: &CreatureExport,
    weight_threshold: f64,
    frozen_synapses: &[usize],
) -> Result<AggressivePrune, AggressivePruneError> {
    if weight_threshold.is_nan() {
        return Err(AggressivePruneError::NanThreshold);
    }
    let synapse_count = creature.synapses.len();
    if let Some(&index) = frozen_synapses.iter().find(|&&i| i >= synapse_count) {
        return Err(AggressivePruneError::FrozenIndexOutOfRange {
            index,
            synapses: synapse_count,
        });
    }
    // Frozen structure is pinned as well as the caller's indices (Issue #964):
    // a synapse with its own `frozen` mark, or touching a frozen neuron, stays,
    // through the one predicate compaction and `score_verified_prune` share.
    let no_tags = crate::compact_tags::CompactionTags::default();
    let frozen_neurons = crate::compact_creature::frozen_neuron_set(creature, &no_tags);
    let frozen: HashSet<usize> = frozen_synapses
        .iter()
        .copied()
        .chain(
            creature
                .synapses
                .iter()
                .enumerate()
                .filter(|(_, synapse)| {
                    crate::compact_creature::pinned_by_frozen(&no_tags, &frozen_neurons, synapse)
                })
                .map(|(index, _)| index),
        )
        .collect();

    let if_targets: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.squash.as_deref() == Some("IF"))
        .map(|neuron| neuron.uuid.as_str())
        .collect();
    let outputs: HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|neuron| neuron.neuron_type == "output")
        .map(|neuron| neuron.uuid.as_str())
        .collect();

    // The IF role of an eligible edge, or `None` when the edge is not an
    // eligible role-typed edge into an IF neuron (Issue #895).
    let if_role = |synapse: &SynapseExport| -> Option<SynapseType> {
        if !if_targets.contains(synapse.to_uuid.as_str()) {
            return None;
        }
        let role = synapse.synapse_type.as_deref()?;
        match parse_synapse_type(Some(role)) {
            SynapseType::Standard => None,
            other => Some(other),
        }
    };

    let pinned = |index: usize, synapse: &SynapseExport| {
        frozen.contains(&index)
            || synapse.weight == 0.0
            || (if_role(synapse).is_none()
                && (synapse.synapse_type.is_some()
                    || if_targets.contains(synapse.to_uuid.as_str())))
    };
    let would_stay = |index: usize, synapse: &SynapseExport| {
        pinned(index, synapse)
            || !synapse.weight.is_finite()
            || synapse.weight.abs() >= weight_threshold
    };

    let mut kept_inbound: HashMap<&str, usize> = HashMap::new();
    let mut kept_role: HashMap<(&str, SynapseType), usize> = HashMap::new();
    for (index, synapse) in creature.synapses.iter().enumerate() {
        // A NaN weight is kept, but it does not stand in for a required edge.
        if !(pinned(index, synapse) || synapse.weight.abs() >= weight_threshold) {
            continue;
        }
        if outputs.contains(synapse.to_uuid.as_str()) {
            *kept_inbound.entry(synapse.to_uuid.as_str()).or_insert(0) += 1;
        }
        if let Some(role) = if_role(synapse) {
            *kept_role
                .entry((synapse.to_uuid.as_str(), role))
                .or_insert(0) += 1;
        }
    }

    let mut kept = Vec::with_capacity(synapse_count);
    let mut removed_synapses = 0usize;
    for (index, synapse) in creature.synapses.iter().enumerate() {
        let keep = if would_stay(index, synapse) {
            true
        } else {
            // A tiny edge is removed unless a guard rescues it; both guards
            // are evaluated so each claims its own first survivor.
            let role_rescue = if_role(synapse).is_some_and(|role| {
                let count = kept_role
                    .entry((synapse.to_uuid.as_str(), role))
                    .or_insert(0);
                if *count == 0 {
                    *count = 1;
                    true
                } else {
                    false
                }
            });
            let output_rescue = outputs.contains(synapse.to_uuid.as_str()) && {
                let count = kept_inbound.entry(synapse.to_uuid.as_str()).or_insert(0);
                if *count == 0 {
                    *count = 1;
                    true
                } else {
                    false
                }
            };
            role_rescue || output_rescue
        };
        if keep {
            kept.push(synapse.clone());
        } else {
            removed_synapses += 1;
        }
    }

    if removed_synapses == 0 {
        return Ok(AggressivePrune {
            creature: creature.clone(),
            removed_synapses,
        });
    }

    let mut pruned = creature.clone();
    pruned.synapses = kept;
    pruned.prune_memetic();
    Ok(AggressivePrune {
        creature: pruned,
        removed_synapses,
    })
}
