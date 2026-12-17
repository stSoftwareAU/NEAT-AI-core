//! One edit-then-finalise for Ockham's two removals (Issue #1000).
//!
//! NEAT-AI-Ockham (producer) and NEAT-AI-Rebase (replayer) both remove a hidden
//! neuron by mean ablation or by IDENTITY collapse, then finish the edit the
//! same way. This module owns that pair, so a producer and a replayer reach the
//! same creature: the raw edit ([`ablate_mean_target`] or
//! [`collapse_identity_target`]), core's exact zero-weight prune, and, only when
//! the edited creature has dead or orphaned structure (anywhere, not only what
//! the edit left), [`CompactMode::PostPrune`] cleanup.
//!
//! Callers keep candidate selection, replay refusals, idempotence by UUID and
//! support-UUID bookkeeping. Nothing here sorts synapses, validates the result
//! or renames UUIDs.
use crate::compact_creature::{CompactError, CompactMode, CompactOptions, compact_creature};
use crate::compact_identity_target::{
    IdentityTargetCollapse, IdentityTargetError, collapse_identity_target,
};
use crate::compact_target_transforms::{TargetTransformError, ablate_mean_target};
use crate::compact_zero_weight::prune_zero_weight_synapses;
use crate::creature::{CreatureError, CreatureExport, validate_creature_width};
use std::fmt;

/// A finished target removal: the edit, then core's finalisation.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetRemoval {
    /// The final creature, after zero-weight pruning and any cleanup.
    pub creature: CreatureExport,
    /// The creature after the edit and the zero-weight prune, before cleanup.
    pub edited: CreatureExport,
    /// The target first, then every neuron the cleanup removed, in order, no
    /// duplicates. This can include structure that was already dead or orphaned
    /// before the edit.
    pub removed_neurons: Vec<String>,
    /// Exact-zero synapses `prune_zero_weight_synapses` removed after the edit.
    pub removed_zero_synapses: usize,
    /// Whether the edited creature had dead or orphaned structure (anywhere, not
    /// only what the edit left), so PostPrune cleanup ran.
    pub cleaned: bool,
}

/// An IDENTITY collapse plus the same finalisation.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityRemoval {
    /// The raw collapse records (bias updates, bypasses) from `collapse_identity_target`.
    pub collapse: IdentityTargetCollapse,
    /// The finalised removal.
    pub removal: TargetRemoval,
}

/// A target removal was refused. No creature is produced.
///
/// [`CompactError`] derives only `Debug`, so this does too.
#[derive(Debug)]
#[non_exhaustive]
pub enum TargetRemovalError {
    /// The mean ablation refused the request.
    Ablation(TargetTransformError),
    /// The IDENTITY collapse refused the request.
    Collapse(IdentityTargetError),
    /// The creature's declared width is not valid (`input` outside
    /// `1..=MAX_NODE_COUNT`, or `output` below 1). Refused before any walk of the
    /// declared width.
    InvalidWidth(CreatureError),
    /// The edited creature carries this many non-finite synapse weights
    /// (including any already in the input); never silently dropped.
    NonFiniteWeight(usize),
    /// PostPrune cleanup refused the edited creature.
    Cleanup(CompactError),
}

impl fmt::Display for TargetRemovalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ablation(e) => write!(f, "mean ablation refused: {e}"),
            Self::Collapse(e) => write!(f, "identity collapse refused: {e}"),
            Self::InvalidWidth(e) => write!(f, "invalid creature width: {e}"),
            Self::NonFiniteWeight(n) => {
                write!(
                    f,
                    "the edited creature carries {n} non-finite synapse weight(s)"
                )
            }
            Self::Cleanup(e) => write!(f, "cleanup refused the edited creature: {e}"),
        }
    }
}

impl std::error::Error for TargetRemovalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ablation(e) => Some(e),
            Self::Collapse(e) => Some(e),
            Self::InvalidWidth(e) => Some(e),
            Self::NonFiniteWeight(_) => None,
            Self::Cleanup(e) => Some(e),
        }
    }
}

/// Mean-activation ablation of `uuid` (`bias_j += mean * w_ij`), finalised.
///
/// # Errors
///
/// [`TargetRemovalError::InvalidWidth`] when the declared width is invalid (checked
/// first, so an oversized declaration costs nothing), `Ablation` when the edit
/// refuses, `NonFiniteWeight` when it leaves a non-finite weight, `Cleanup` when core refuses the cleanup.
pub fn remove_by_mean_ablation(
    creature: &CreatureExport,
    uuid: &str,
    mean: f64,
) -> Result<TargetRemoval, TargetRemovalError> {
    // The zero-weight prune walks the declared input width, so bound it first.
    // `remove_by_identity_collapse` gets the same check from the collapse itself.
    validate_creature_width(creature).map_err(TargetRemovalError::InvalidWidth)?;
    let edited = ablate_mean_target(creature, uuid, mean).map_err(TargetRemovalError::Ablation)?;
    finalise(edited, uuid)
}

/// Exact IDENTITY collapse of `uuid` (`x -> y -> z` becomes `x -> z`), finalised.
///
/// # Errors
///
/// [`TargetRemovalError::Collapse`] when the edit refuses, `NonFiniteWeight`
/// when it leaves a non-finite weight, `Cleanup` when core refuses the cleanup.
pub fn remove_by_identity_collapse(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<IdentityRemoval, TargetRemovalError> {
    let collapse =
        collapse_identity_target(creature, uuid).map_err(TargetRemovalError::Collapse)?;
    let removal = finalise(collapse.creature.clone(), uuid)?;
    Ok(IdentityRemoval { collapse, removal })
}

/// Refuse a non-finite weight, run the zero-weight prune, then PostPrune
/// cleanup when the edited creature has dead or orphaned structure anywhere
/// (not only what the edit left). With nothing to clean the creature is
/// returned as the prune left it, constants untouched.
fn finalise(edited: CreatureExport, target: &str) -> Result<TargetRemoval, TargetRemovalError> {
    // Counted on the edited creature itself: the pruner declines its whole result
    // (and its repair counter with it) when it would have to remove frozen structure.
    let non_finite = edited
        .synapses
        .iter()
        .filter(|s| !s.weight.is_finite())
        .count();
    if non_finite > 0 {
        return Err(TargetRemovalError::NonFiniteWeight(non_finite));
    }
    let pruned = prune_zero_weight_synapses(&edited);
    let removed_zero_synapses = pruned.removed_zero_synapses;
    let edited = if removed_zero_synapses > 0 {
        pruned.creature
    } else {
        edited
    };
    let mut removed_neurons = vec![target.to_string()];

    let has_work = edited.neurons.iter().any(|n| {
        let dead =
            n.neuron_type != "output" && !edited.synapses.iter().any(|s| s.from_uuid == n.uuid);
        let orphan =
            n.neuron_type == "hidden" && !edited.synapses.iter().any(|s| s.to_uuid == n.uuid);
        dead || orphan
    });
    if !has_work {
        return Ok(TargetRemoval {
            creature: edited.clone(),
            edited,
            removed_neurons,
            removed_zero_synapses,
            cleaned: false,
        });
    }

    let options = CompactOptions {
        mode: CompactMode::PostPrune,
        feedback_loop: false,
    };
    let report = compact_creature(&edited, &options).map_err(TargetRemovalError::Cleanup)?;
    for step in &report.steps {
        for uuid in &step.removed_neurons {
            if !removed_neurons.contains(uuid) {
                removed_neurons.push(uuid.clone());
            }
        }
    }
    Ok(TargetRemoval {
        creature: report.creature,
        edited,
        removed_neurons,
        removed_zero_synapses,
        cleaned: true,
    })
}
