//! Flatten an `IF` whose condition the **corpus** decides (Issue #898).
//!
//! The cleanup in [`crate::prune_cleanup`] flattens an `IF` only when the
//! creature alone proves which branch is taken, and an observation `input-N`
//! counts as varying there on purpose: a value constant on one corpus is not
//! constant on another. A worker that holds the corpus *can* prove more — that
//! the condition sum keeps one sign on every record it will score — and this
//! module is how it hands that proof back so evolution stops spending time on
//! a branch the condition never takes.
//!
//! The rewrite itself is not restated here. Each decided `IF` goes through
//! `flatten_static_if`, the one home of which edges survive, and the result is
//! settled by [`cleanup_creature_with`], so the dead-structure cascade, the
//! fold, the canonical order and the validation are the ones every prune
//! operation already uses.

use crate::creature::{CreatureError, CreatureExport, validate_creature_width};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::prune_cleanup::{
    CleanupError, CleanupOptions, CleanupOutcome, IfRepair, StaticIfRewrite, check_references,
    cleanup_creature_with, flatten_static_if, squash_of, static_condition_branch,
};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;
use std::collections::HashSet;

/// Why no creature came back from [`flatten_corpus_decided_ifs`].
///
/// Every variant means **nothing was returned**: all entries are checked before
/// any rewrite is made.
#[derive(Debug)]
pub enum CorpusIfError {
    /// An entry named no listed neuron, or a neuron whose squash is not `IF`.
    NotAnIf {
        /// The UUID the caller named.
        uuid: String,
    },
    /// An entry's branch was neither [`SynapseType::Positive`] nor
    /// [`SynapseType::Negative`].
    NotABranch {
        /// The `IF` the entry named.
        uuid: String,
        /// The role the caller gave instead of a branch.
        branch: SynapseType,
    },
    /// The same `IF` appeared in more than one entry.
    RepeatedIf {
        /// The repeated UUID.
        uuid: String,
    },
    /// The creature itself proves the caller wrong: its condition sources are
    /// all structurally fixed and they take the other branch.
    ContradictsCreature {
        /// The `IF` the entry named.
        uuid: String,
        /// The branch the caller claimed.
        claimed: SynapseType,
        /// The branch the creature alone decides.
        decided: SynapseType,
    },
    /// The creature broke a rule the shared cleanup enforces, or the cleanup
    /// of the flattened creature failed.
    Cleanup(CleanupError),
    /// The flatten, or the cleanup after it, would break the frozen-topology
    /// contract (Issue #964): a frozen `IF` would be retyped, or frozen
    /// structure would lose a synapse or neuron. Nothing was returned.
    FrozenTopology(FrozenTopologyError),
}

impl std::fmt::Display for CorpusIfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CorpusIfError::NotAnIf { uuid } => write!(f, "{uuid} is not an IF neuron"),
            CorpusIfError::NotABranch { uuid, branch } => write!(
                f,
                "Branch {branch:?} for {uuid} is neither positive nor negative"
            ),
            CorpusIfError::RepeatedIf { uuid } => {
                write!(f, "IF {uuid} was decided more than once")
            }
            CorpusIfError::ContradictsCreature {
                uuid,
                claimed,
                decided,
            } => write!(
                f,
                "IF {uuid} was claimed {claimed:?} but its creature alone decides {decided:?}"
            ),
            CorpusIfError::Cleanup(e) => write!(f, "Cleanup error: {e}"),
            CorpusIfError::FrozenTopology(e) => {
                write!(f, "Flatten would break the frozen topology: {e}")
            }
        }
    }
}

impl std::error::Error for CorpusIfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CorpusIfError::Cleanup(e) => Some(e),
            CorpusIfError::FrozenTopology(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CleanupError> for CorpusIfError {
    fn from(e: CleanupError) -> Self {
        CorpusIfError::Cleanup(e)
    }
}

impl From<CreatureError> for CorpusIfError {
    fn from(e: CreatureError) -> Self {
        CorpusIfError::Cleanup(CleanupError::Creature(e))
    }
}

/// Flatten every `IF` in `decided` to the `IDENTITY` sum of its decided branch,
/// then run the canonical cleanup over what is left.
///
/// # The caller's proof
///
/// Each entry asserts that the `IF`'s `f32` condition selector is `> 0` on
/// **every record it will ever be scored on** ([`SynapseType::Positive`]), or
/// `<= 0` on every record ([`SynapseType::Negative`]; exactly zero takes the
/// negative arm, as the forward pass does). The proof must cover the forward
/// pass as the scorer runs it, back-edge reads on a reset tick included.
///
/// This function **cannot check the corpus**. It trusts the proof and refuses
/// only what the creature itself contradicts: a flatten on a false claim
/// computes a different number on the records that would have taken the other
/// branch.
///
/// It reuses `flatten_static_if` for the rewrite and [`cleanup_creature_with`]
/// ([`IfRepair::Rewrite`]) for everything after it, so a feeder only the
/// untaken branch used is removed by the ordinary cascade. Set
/// `splice_identity` to splice out the `IDENTITY` the flatten leaves behind.
///
/// The returned [`CleanupOutcome`] records the whole call:
/// [`CleanupOutcome::static_if_neurons`] lists the caller's entries in the
/// order given, then any `IF` the cleanup flattened itself;
/// [`CleanupOutcome::removed_synapses`] lists the flatten's edges first; and
/// [`CleanupOutcome::changed`] compares against the creature supplied.
///
/// # Errors
///
/// - [`CorpusIfError::NotAnIf`] — an entry names no listed neuron or a non-`IF`.
/// - [`CorpusIfError::NotABranch`] — the branch is not positive or negative.
/// - [`CorpusIfError::RepeatedIf`] — an `IF` appears twice.
/// - [`CorpusIfError::ContradictsCreature`] — the creature alone decides the
///   other branch.
/// - [`CorpusIfError::FrozenTopology`] — the flatten, or the cascade after it,
///   would retype a frozen `IF` or remove a frozen neuron or synapse, or a
///   synapse touching a frozen neuron (Issue #964).
/// - [`CorpusIfError::Cleanup`] — the creature failed the shared width or
///   cleanup rules, including an unknown squash name. The cleanup's reference
///   rules (known endpoints, finite weights and biases, …) are applied to the
///   creature **as supplied**, before any flatten, so a defect on an edge the
///   flatten would drop is still refused.
///
/// # Examples
///
/// ```
/// use neat_core::{
///     StaticIfRewrite, SynapseType, flatten_corpus_decided_ifs, parse_creature_json,
/// };
///
/// // The condition is `input-0 - 0.5`. The caller has proved `input-0` is 2.0
/// // on every record, so the selector is 1.5 > 0 and only the positive arm runs.
/// let creature = parse_creature_json(r#"{
///   "input":2,"output":1,"forwardOnly":true,
///   "neurons":[
///     {"type":"constant","uuid":"c","bias":1.0},
///     {"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"},
///     {"type":"hidden","uuid":"h-b","bias":0.0,"squash":"LOGISTIC"},
///     {"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"},
///     {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
///   ],
///   "synapses":[
///     {"weight":1.0,"fromUUID":"input-1","toUUID":"h-a"},
///     {"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},
///     {"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"},
///     {"weight":-0.5,"fromUUID":"c","toUUID":"if-1","type":"condition"},
///     {"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"},
///     {"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"},
///     {"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}
///   ]
/// }"#).unwrap();
///
/// let decided = [StaticIfRewrite { uuid: "if-1".into(), branch: SynapseType::Positive }];
/// let outcome = flatten_corpus_decided_ifs(&creature, &decided, false).unwrap();
///
/// // The negative arm's feeder has no consumer left, so the cascade removes it.
/// assert!(outcome.removed_neurons.contains(&"h-b".to_string()));
/// assert!(outcome.creature.neurons.iter().all(|n| n.uuid != "h-b"));
/// assert_eq!(outcome.static_if_neurons, decided.to_vec());
/// ```
pub fn flatten_corpus_decided_ifs(
    creature: &CreatureExport,
    decided: &[StaticIfRewrite],
    splice_identity: bool,
) -> Result<CleanupOutcome, CorpusIfError> {
    validate_creature_width(creature)?;
    // The cleanup's reference rules, on the creature as supplied: the flatten
    // drops condition and dead-branch edges, so a dangling endpoint or a
    // non-finite weight on one of them must be refused here, not erased.
    check_references(creature)?;

    let mut seen = HashSet::new();
    for entry in decided {
        let neuron = creature.neurons.iter().find(|n| n.uuid == entry.uuid);
        let is_if = match neuron {
            None => false,
            Some(n) => squash_of(n)? == SquashType::If,
        };
        if !is_if {
            return Err(CorpusIfError::NotAnIf {
                uuid: entry.uuid.clone(),
            });
        }
        if !matches!(entry.branch, SynapseType::Positive | SynapseType::Negative) {
            return Err(CorpusIfError::NotABranch {
                uuid: entry.uuid.clone(),
                branch: entry.branch,
            });
        }
        if !seen.insert(entry.uuid.as_str()) {
            return Err(CorpusIfError::RepeatedIf {
                uuid: entry.uuid.clone(),
            });
        }
        if let Some(proved) = static_condition_branch(creature, &entry.uuid)?
            && proved != entry.branch
        {
            return Err(CorpusIfError::ContradictsCreature {
                uuid: entry.uuid.clone(),
                claimed: entry.branch,
                decided: proved,
            });
        }
    }

    let mut flattened = creature.clone();
    let mut removed = Vec::new();
    for entry in decided {
        removed.extend(flatten_static_if(&mut flattened, &entry.uuid, entry.branch));
    }

    // The flatten retypes an `IF` and drops condition and dead-branch edges
    // before cleanup runs, so it is checked on its own as well.
    check_frozen_topology(creature, &flattened).map_err(CorpusIfError::FrozenTopology)?;

    let options = CleanupOptions {
        if_repair: IfRepair::Rewrite,
        splice_identity,
    };
    // The cleanup refuses a cascade that would remove frozen structure; the
    // caller gets the one frozen answer, not a wrapped cleanup error.
    let mut outcome = cleanup_creature_with(&flattened, options).map_err(|e| match e {
        CleanupError::FrozenTopology(e) => CorpusIfError::FrozenTopology(e),
        other => CorpusIfError::Cleanup(other),
    })?;

    let mut static_ifs = decided.to_vec();
    static_ifs.append(&mut outcome.static_if_neurons);
    outcome.static_if_neurons = static_ifs;
    removed.append(&mut outcome.removed_synapses);
    outcome.removed_synapses = removed;
    outcome.changed = outcome.creature != *creature;
    Ok(outcome)
}
