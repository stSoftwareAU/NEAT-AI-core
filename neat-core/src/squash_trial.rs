//! Intelligent Design squash substitution trial (Issue #918).
//!
//! Native owner of the UUID-targeted squash substitution and of the
//! paired-error verdict on an already-scored trial. Ported from NEAT-AI
//! `makeModifiedCreatureWithPrevious`, `squashSubstitutionBlockedReason`
//! (Issue #3827) and `clearStaleSynapseRoles` (Issue #4185). Core owns the
//! topology operation only: no scoring, scanning, candidate choice or fitness
//! policy.

use crate::compact_duplicate_synapses::repair_inward_synapses_unchecked;
use crate::compact_tags::CompactionTags;
use crate::creature::{
    CreatureError, CreatureExport, parse_squash_name, parse_synapse_type, validate_creature_width,
};
use crate::creature_type::Creature;
use crate::prune_cleanup::CleanupError;
use crate::squash::SquashType;
use crate::topology_invariants::{IfFault, IfRoles, if_neuron_fault};

/// A legal squash substitution and its lineage.
#[derive(Debug, Clone, PartialEq)]
pub struct SquashTrial {
    /// The trial creature; the input is never mutated.
    pub creature: CreatureExport,
    /// The neuron whose squash changed.
    pub uuid: String,
    /// Squash before the trial (`IDENTITY` when the neuron carried none).
    pub previous_squash: String,
    /// Squash after the trial.
    pub next_squash: String,
    /// Original synapse indices whose role was cleared.
    pub cleared_rows: Vec<usize>,
    /// Original synapse rows contributing to each retained row.
    pub source_rows: Vec<Vec<usize>>,
}

/// Why a squash substitution was refused.
#[derive(Debug)]
pub enum SquashTrialError {
    /// The declared creature width is invalid.
    Creature(CreatureError),
    /// No neuron carries the UUID.
    UnknownNeuron {
        /// The requested UUID.
        uuid: String,
    },
    /// Only hidden and output neurons may change squash.
    NotSubstitutable {
        /// The requested UUID.
        uuid: String,
        /// The neuron's type.
        neuron_type: String,
    },
    /// The neuron is frozen.
    Frozen {
        /// The requested UUID.
        uuid: String,
    },
    /// The squash name is not recognised.
    UnknownSquash {
        /// The requested name.
        name: String,
    },
    /// The neuron already uses this `SquashType` (aliases included), so there
    /// is nothing to trial.
    NoOp {
        /// The requested UUID.
        uuid: String,
        /// The squash name.
        squash: String,
    },
    /// Entering `IF` without a complete decision.
    IfRoles {
        /// The requested UUID.
        uuid: String,
        /// The first fault.
        fault: IfFault,
    },
    /// A frozen inward synapse would be rewritten by role clearing or merging.
    FrozenSynapse {
        /// Source of the frozen synapse.
        from_uuid: String,
        /// Target of the frozen synapse.
        to_uuid: String,
    },
    /// The inward-synapse repair failed.
    Repair(CleanupError),
}

impl std::fmt::Display for SquashTrialError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Creature(e) => write!(f, "invalid creature width: {e}"),
            Self::UnknownNeuron { uuid } => write!(f, "no neuron {uuid}"),
            Self::NotSubstitutable { uuid, neuron_type } => {
                write!(
                    f,
                    "neuron {uuid} is {neuron_type}; only hidden and output neurons may change squash"
                )
            }
            Self::Frozen { uuid } => write!(f, "neuron {uuid} is frozen"),
            Self::UnknownSquash { name } => write!(f, "unknown squash {name}"),
            Self::NoOp { uuid, squash } => {
                write!(f, "neuron {uuid} already uses {squash}; not a trial")
            }
            Self::IfRoles { uuid, fault } => {
                write!(f, "neuron {uuid} cannot become IF: {fault:?}")
            }
            Self::FrozenSynapse { from_uuid, to_uuid } => write!(
                f,
                "synapse {from_uuid} -> {to_uuid} is frozen; clearing its role or merging it would rewrite it"
            ),
            Self::Repair(e) => write!(f, "inward synapse repair failed: {e}"),
        }
    }
}

impl std::error::Error for SquashTrialError {}

/// Substitute `next_squash` on the neuron `uuid`, returning a new creature.
///
/// Refusals, in order: invalid declared width; unknown neuron; a neuron that
/// is not `hidden` or `output` (constants never change squash); a frozen
/// neuron (marked `frozen: true` on the creature or named in `tags`, Issue
/// #964); an unknown squash name; a no-op (the neuron already uses that
/// [`SquashType`], so it is not a trial — an alias rename such as `RELU` to
/// `ReLU`, `CLIPPED` to `HARD_TANH` or `SOFTMAX` to `LOGISTIC` compiles to the
/// same network and is refused too; a `SOFTMAX` loss-intent change is the
/// caller's output metadata, not a squash trial); entering `IF` without condition,
/// positive and negative inward roles; and, last before success, a frozen
/// inward synapse that the role clearing or same-source merge would rewrite.
/// Changing an output neuron's squash is
/// legal. When the neuron is not `IF` afterwards, stale synapse roles on its
/// inward rows are cleared and same-source rows are coalesced.
///
/// `NeuronExport` carries no tags, so the caller tags provenance from
/// [`SquashTrial::previous_squash`].
///
/// # Errors
/// See [`SquashTrialError`].
pub fn squash_trial(
    creature: &CreatureExport,
    uuid: &str,
    next_squash: &str,
    tags: &CompactionTags,
) -> Result<SquashTrial, SquashTrialError> {
    validate_creature_width(creature).map_err(SquashTrialError::Creature)?;
    let index = creature
        .neurons
        .iter()
        .position(|n| n.uuid == uuid)
        .ok_or_else(|| SquashTrialError::UnknownNeuron {
            uuid: uuid.to_string(),
        })?;
    let neuron = &creature.neurons[index];
    if neuron.neuron_type != "hidden" && neuron.neuron_type != "output" {
        return Err(SquashTrialError::NotSubstitutable {
            uuid: uuid.to_string(),
            neuron_type: neuron.neuron_type.clone(),
        });
    }
    if neuron.is_frozen() || tags.frozen_neurons.contains(uuid) {
        return Err(SquashTrialError::Frozen {
            uuid: uuid.to_string(),
        });
    }
    let next_type =
        parse_squash_name(next_squash).map_err(|_| SquashTrialError::UnknownSquash {
            name: next_squash.to_string(),
        })?;
    let previous_squash = neuron
        .squash
        .clone()
        .unwrap_or_else(|| "IDENTITY".to_string());
    // The no-op is decided on the parsed `SquashType`, so an alias rename
    // (`RELU` -> `ReLU`, `SOFTMAX` -> `LOGISTIC`, ...) compiles to the same
    // network and is refused. A previous name that does not parse falls back
    // to the name comparison.
    let same_squash = match parse_squash_name(&previous_squash) {
        Ok(previous_type) => previous_type == next_type,
        Err(_) => previous_squash == next_squash,
    };
    if same_squash {
        return Err(SquashTrialError::NoOp {
            uuid: uuid.to_string(),
            squash: next_squash.to_string(),
        });
    }
    let entering_if = next_type == SquashType::If;
    if entering_if {
        let types: Vec<_> = creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == uuid)
            .map(|s| parse_synapse_type(s.synapse_type.as_deref()))
            .collect();
        if let Some(fault) = if_neuron_fault(types.len(), IfRoles::tally(types)) {
            return Err(SquashTrialError::IfRoles {
                uuid: uuid.to_string(),
                fault,
            });
        }
    }
    let mut candidate = creature.clone();
    candidate.neurons[index].squash = Some(next_squash.to_string());
    let (candidate, cleared_rows, source_rows) = if entering_if {
        let rows = (0..candidate.synapses.len()).map(|i| vec![i]).collect();
        (candidate, Vec::new(), rows)
    } else {
        let repair = repair_inward_synapses_unchecked(&candidate, uuid, true)
            .map_err(SquashTrialError::Repair)?;
        let rewritten = repair
            .cleared_rows
            .iter()
            .copied()
            .chain(
                repair
                    .rows
                    .source_rows
                    .iter()
                    .filter(|rows| rows.len() > 1)
                    .flatten()
                    .copied(),
            )
            .filter(|&i| {
                creature.synapses[i].is_frozen() || tags.synapse_frozen(&creature.synapses[i])
            })
            .min();
        if let Some(i) = rewritten {
            let edge = &creature.synapses[i];
            return Err(SquashTrialError::FrozenSynapse {
                from_uuid: edge.from_uuid.clone(),
                to_uuid: edge.to_uuid.clone(),
            });
        }
        (
            repair.rows.creature,
            repair.cleared_rows,
            repair.rows.source_rows,
        )
    };
    Ok(SquashTrial {
        creature: candidate,
        uuid: uuid.to_string(),
        previous_squash,
        next_squash: next_squash.to_string(),
        cleared_rows,
        source_rows,
    })
}

impl Creature {
    /// Give the neuron called `uuid` another squash, by the rules of
    /// [`squash_trial`], and answer with the one it had.
    ///
    /// Everything else the creature holds stays. Where synapses of the same source
    /// become one, that one keeps the tags of them all.
    ///
    /// # Errors
    /// See [`SquashTrialError`]. The creature is then as it was.
    pub fn substitute_squash(
        &mut self,
        uuid: &str,
        next_squash: &str,
    ) -> Result<String, SquashTrialError> {
        // The frozen marks are on the neurons and the synapses themselves.
        let trial = squash_trial(
            self.structure(),
            uuid,
            next_squash,
            &CompactionTags::default(),
        )?;
        self.replace_synapse_rows(trial.creature.synapses, &trial.source_rows);
        let place = self.structure().neurons.iter().position(|n| n.uuid == uuid);
        self.set_squash(place.expect("the trial found it"), next_squash);
        Ok(trial.previous_squash)
    }
}

/// Everything that must match for two scored errors to be comparable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreContext {
    /// Sample identity.
    pub sample: String,
    /// Cost function identity.
    pub cost: String,
    /// Scorer identity.
    pub scorer: String,
    /// Parent creature identity.
    pub parent: String,
}

/// A raw error and the context it was scored in.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredError {
    /// Scoring context.
    pub context: ScoreContext,
    /// Raw error; lower is better.
    pub raw_error: f64,
}

/// What the caller has for a trial.
#[derive(Debug, Clone, PartialEq)]
pub enum TrialEvidence {
    /// The trial was scored.
    Scored(ScoredError),
    /// The trial was never scored.
    Unscored,
    /// The trial was refused before scoring.
    Refused,
}

/// Why a verdict cannot be given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotComparable {
    /// The tolerance is not a finite, non-negative number.
    InvalidTolerance,
    /// No trial score exists.
    Unscored,
    /// The trial was refused.
    Refused,
    /// An error is NaN or infinite.
    NonFiniteError {
        /// `"parent"` or `"trial"`.
        side: &'static str,
    },
    /// The contexts differ in the named field.
    ContextMismatch {
        /// `"sample"`, `"cost"`, `"scorer"` or `"parent"`.
        field: &'static str,
    },
}

/// Verdict of a trial against its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialVerdict {
    /// The trial error is lower by more than the tolerance.
    Improved,
    /// The difference is within the tolerance.
    Neutral,
    /// The trial error is higher by more than the tolerance.
    Worse,
    /// No honest comparison exists.
    NotComparable(NotComparable),
}

/// Compare an already-scored trial with its parent under `tolerance`.
///
/// The tolerance is the caller's established epsilon; there is deliberately
/// no default. Unscored, refused and mismatched-context trials are never
/// reported as neutral.
#[must_use]
pub fn classify_trial(parent: &ScoredError, trial: &TrialEvidence, tolerance: f64) -> TrialVerdict {
    use NotComparable as N;
    if !tolerance.is_finite() || tolerance < 0.0 {
        return TrialVerdict::NotComparable(N::InvalidTolerance);
    }
    let trial = match trial {
        TrialEvidence::Unscored => return TrialVerdict::NotComparable(N::Unscored),
        TrialEvidence::Refused => return TrialVerdict::NotComparable(N::Refused),
        TrialEvidence::Scored(trial) => trial,
    };
    if !parent.raw_error.is_finite() {
        return TrialVerdict::NotComparable(N::NonFiniteError { side: "parent" });
    }
    if !trial.raw_error.is_finite() {
        return TrialVerdict::NotComparable(N::NonFiniteError { side: "trial" });
    }
    let (a, b) = (&parent.context, &trial.context);
    let mismatch = if a.sample != b.sample {
        Some("sample")
    } else if a.cost != b.cost {
        Some("cost")
    } else if a.scorer != b.scorer {
        Some("scorer")
    } else if a.parent != b.parent {
        Some("parent")
    } else {
        None
    };
    if let Some(field) = mismatch {
        return TrialVerdict::NotComparable(N::ContextMismatch { field });
    }
    let delta = trial.raw_error - parent.raw_error;
    if delta.abs() <= tolerance {
        TrialVerdict::Neutral
    } else if delta < 0.0 {
        TrialVerdict::Improved
    } else {
        TrialVerdict::Worse
    }
}
